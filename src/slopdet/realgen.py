"""M4: real AI-written code from several model families, labeled by the judge plus rules.

1. describe: the teacher turns a human function or file into a task request (no code).
2. generate: each request goes to one generator model (families fixed in docs/protocol.md).
3. judge: the judge labels generated files (and human train files, for consistent silver labels).
"""

from __future__ import annotations

import gzip
import random
import re
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import orjson

from slopdet.canon import format_sources
from slopdet.corpus import content_drop_reason
from slopdet.inject.pipeline import iter_jsonl
from slopdet.inject.targets import find_targets
from slopdet.judge import build_messages as judge_messages
from slopdet.judge import parse_spans
from slopdet.schema import Sample, read_jsonl, write_jsonl

TRAIN_MODELS = (
    "Qwen/Qwen2.5-Coder-7B-Instruct",
    "Qwen/Qwen2.5-Coder-14B-Instruct",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8",
    "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct",
    "ibm-granite/granite-3.3-8b-instruct",
    "allenai/OLMo-2-1124-13B-Instruct",
)
TEST_ONLY_MODELS = (
    "mistralai/Devstral-Small-2507",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    "microsoft/phi-4",
    "zai-org/GLM-4-9B-0414",
)
FAMILY = {
    "Qwen": "qwen",
    "deepseek-ai": "deepseek",
    "ibm-granite": "granite",
    "allenai": "olmo",
    "mistralai": "mistral",
    "microsoft": "microsoft",
    "zai-org": "zai",
}
TASKS = {"train": 12_000, "val": 1_500, "test": 1_500}
GENS_PER_TRAIN_TASK = 2
FILE_TASK_SHARE = 0.3

DESCRIBE_SYSTEM = (
    "You write the requests developers send to AI coding assistants. Given code, you write the "
    "request that would have produced it. You never include code."
)
PROMPT_TEMPLATES = (
    "{task}",
    "{task}\n\nPlease write the Python code.",
    "Can you help me write this in Python? {task}",
    "{task} Make it production-ready, with error handling and logging.",
    "{task} Please include a few pytest tests as well.",
    "I'm working on a project and need this: {task}",
)


def family(model: str) -> str:
    return FAMILY[model.split("/")[0]]


def _signature(code: str, start: int) -> str:
    lines = code.splitlines()[start - 1 :]
    sig = []
    for ln in lines:
        sig.append(ln.strip())
        if ln.rstrip().endswith(":"):
            break
    return " ".join(sig)


def build_describe_requests(corpus: Path, out: Path, seed: int = 0) -> Counter[str]:
    counts: Counter[str] = Counter()
    rng = random.Random(seed)
    with gzip.open(out, "wb") as f:
        for split, n in TASKS.items():
            files = list(read_jsonl(corpus / f"human_{split}.jsonl"))
            rng.shuffle(files)
            made = 0
            for s in files:
                if made >= n:
                    break
                if rng.random() < FILE_TASK_SHARE and 30 <= s.n_lines() <= 200:
                    kind, code, name = "file", s.code, ""
                    ask = (
                        "Write the request a developer might have typed to get a Python module "
                        "like this, in 3 to 5 plain sentences: what it should do, its main "
                        "functions or classes and their behavior."
                    )
                else:
                    targets = [
                        t
                        for t in find_targets(s.code, s.meta.get("path", ""))
                        if t.kind != "test" and t.lines() >= 6
                    ]
                    if not targets:
                        continue
                    t = rng.choice(targets)
                    kind, name = "function", t.name
                    code = "\n".join(s.code.splitlines()[t.start - 1 : t.end])
                    ask = (
                        "Write the request a developer might have typed to get a Python function "
                        "like this, in 2 to 4 plain sentences: what it should do, its inputs and "
                        f"output, and important behavior. The request must ask for a function "
                        f"with this signature: `{_signature(s.code, t.start)}`"
                    )
                msgs = [
                    {"role": "system", "content": DESCRIBE_SYSTEM},
                    {
                        "role": "user",
                        "content": f"{ask}\nStart directly with the request.\n\n```python\n{code}\n```",
                    },
                ]
                row = {
                    "id": f"task:{s.id}",
                    "source_id": s.id,
                    "split": split,
                    "kind": kind,
                    "name": name,
                    "messages": msgs,
                    "max_tokens": 300,
                }
                f.write(orjson.dumps(row) + b"\n")
                made += 1
                counts[f"{split}:{kind}"] += 1
    return counts


def assign_models(split: str, rng: random.Random) -> list[str]:
    if split == "train":
        return rng.sample(TRAIN_MODELS, GENS_PER_TRAIN_TASK)
    if split == "val":
        return [rng.choice(TRAIN_MODELS)]
    # test tasks: half to training families (T-ai-seen), half to test-only (T-ai-unseen)
    return [rng.choice(TRAIN_MODELS if rng.random() < 0.5 else TEST_ONLY_MODELS)]


def build_generation_requests(
    describe_req: Path, describe_resp: Path, out_dir: Path, seed: int = 0
) -> Counter[str]:
    """One request file per generator model (each model is its own GPU job)."""
    resp = {r["id"]: r for r in iter_jsonl(describe_resp)}
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    counts: Counter[str] = Counter()
    with ExitStack() as stack:
        for req in iter_jsonl(describe_req):
            r = resp.get(req["id"])
            if r is None or r.get("finish_reason") == "length":
                counts["no_description"] += 1
                continue
            task = r["text"].strip().strip("`").strip()
            if len(task) < 40 or "```" in task:
                counts["bad_description"] += 1
                continue
            rng = random.Random(f"{seed}:{req['id']}")
            for model in assign_models(req["split"], rng):
                tmpl = rng.choice(PROMPT_TEMPLATES)
                row = {
                    "id": f"{req['id']}@{model}",
                    "task_id": req["id"],
                    "source_id": req["source_id"],
                    "split": req["split"],
                    "kind": req["kind"],
                    "model": model,
                    "template": PROMPT_TEMPLATES.index(tmpl),
                    "messages": [{"role": "user", "content": tmpl.format(task=task)}],
                    "max_tokens": 3072,
                }
                key = model.replace("/", "__")
                if key not in files:
                    files[key] = stack.enter_context(gzip.open(out_dir / f"{key}.jsonl.gz", "wb"))
                files[key].write(orjson.dumps(row) + b"\n")
                counts[f"{req['split']}:{family(model)}"] += 1
    return counts


_BLOCK = re.compile(r"```(?:python|py)[ \t]*\n(.*?)```", re.DOTALL)


def extract_module(text: str) -> str | None:
    """Join the response's Python blocks into one module (tests often come in a second block)."""
    blocks = [b.strip("\n") for b in _BLOCK.findall(text) if b.strip()]
    if not blocks:
        return None
    return "\n\n\n".join(blocks) + "\n"


def build_generated(gen_req_dir: Path, gen_resp_dir: Path, out_dir: Path) -> dict[str, Any]:
    stats: Counter[str] = Counter()
    by_split: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}
    for req_file in sorted(gen_req_dir.glob("*.jsonl.gz")):
        resp_file = gen_resp_dir / req_file.name.replace(".jsonl.gz", ".jsonl")
        if not resp_file.exists():
            stats[f"missing:{req_file.name}"] += 1
            continue
        resp = {r["id"]: r for r in iter_jsonl(resp_file)}
        rows, raws = [], []
        for req in iter_jsonl(req_file):
            r = resp.get(req["id"])
            if r is None or r.get("finish_reason") == "length":
                stats["reject:truncated_or_missing"] += 1
                continue
            mod = extract_module(r["text"])
            if mod is None:
                stats["reject:no_code"] += 1
                continue
            rows.append(req)
            raws.append(mod)
        for req, code in zip(rows, format_sources(raws), strict=True):
            if code is None:
                stats["reject:unparseable"] += 1
                continue
            reason = content_drop_reason(code)
            if reason:
                stats[f"reject:{reason}"] += 1
                continue
            test_only = req["model"] in TEST_ONLY_MODELS
            by_split[req["split"]].append(
                Sample(
                    id=req["id"],
                    code=code,
                    split=req["split"],
                    origin="generated",
                    meta={
                        "model": req["model"],
                        "family": family(req["model"]),
                        "test_only_family": test_only,
                        "task_id": req["task_id"],
                        "source_id": req["source_id"],
                        "kind": req["kind"],
                        "template": req["template"],
                    },
                )
            )
            stats["accepted"] += 1
    report: dict[str, Any] = {"stats": dict(sorted(stats.items())), "splits": {}}
    for split, samples in by_split.items():
        write_jsonl(out_dir / f"generated_{split}.jsonl", samples)
        report["splits"][split] = dict(Counter(s.meta["family"] for s in samples))
    return report


def build_judge_requests(samples: list[Sample], out: Path) -> int:
    with gzip.open(out, "wb") as f:
        for s in samples:
            row = {"id": s.id, "messages": judge_messages(s.code), "max_tokens": 4096}
            f.write(orjson.dumps(row) + b"\n")
    return len(samples)


def apply_judge(
    samples: list[Sample], responses: Path, source: str = "judge", min_confidence: int = 1
) -> tuple[list[Sample], Counter[str]]:
    """Attach judge spans; spans below `min_confidence` (1-3) are dropped."""
    resp = {r["id"]: r for r in iter_jsonl(responses)}
    stats: Counter[str] = Counter()
    out = []
    for s in samples:
        r = resp.get(s.id)
        if r is None:
            stats["missing"] += 1
            continue
        spans = parse_spans(r["text"], s.n_lines(), source=source)
        if spans is None:
            stats["unparseable"] += 1
            continue
        stats["labeled"] += 1
        kept = [sp for sp in spans if sp.score >= min_confidence / 3 - 1e-6]
        stats["spans_dropped_low_confidence"] += len(spans) - len(kept)
        out.append(Sample(s.id, s.code, kept, s.split, s.origin, s.meta))
    return out, stats
