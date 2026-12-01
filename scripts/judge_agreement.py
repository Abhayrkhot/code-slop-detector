"""Agreement between the main judge (gpt-oss-120b) and the second judge (Qwen3-Coder).

Treats the main judge as reference and the second judge as prediction, on the files both labeled,
and reports span-overlap macro F1 at two confidence cut-offs, split by origin.

    uv run python scripts/judge_agreement.py data/real/judge_all_responses.jsonl \
        data/real/judge_second_1000_responses.jsonl results/real/judge_agreement.json
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import orjson

from slopdet.judge import parse_spans
from slopdet.labels import JUDGMENT, MODEL_TARGETS
from slopdet.metrics import evaluate
from slopdet.schema import Sample

SOURCES = [
    *(Path(f"data/corpus/human_{s}.jsonl") for s in ("train", "val", "test")),
    *(Path(f"data/real/generated_{s}.jsonl") for s in ("train", "val", "test")),
]


def responses(path: Path, keep: set[str] | None = None) -> dict[str, str]:
    out = {}
    with path.open("rb") as f:
        for line in f:
            r = orjson.loads(line)
            if keep is None or r["id"] in keep:
                out[r["id"]] = r["text"]
    return out


def samples(ids: set[str]) -> dict[str, Sample]:
    out: dict[str, Sample] = {}
    for path in SOURCES:
        with path.open("rb") as f:
            for line in f:
                if len(out) == len(ids):
                    return out
                d = orjson.loads(line)
                if d["id"] in ids:
                    out[d["id"]] = Sample.from_json(d)
    return out


def labeled(s: Sample, text: str, min_conf: int) -> Sample | None:
    spans = parse_spans(text, s.n_lines())
    if spans is None:
        return None
    kept = [sp for sp in spans if sp.score >= min_conf / 3 - 1e-6]
    return Sample(s.id, s.code, kept, s.split, s.origin, {})


def main(main_path: str, second_path: str, out_path: str) -> None:
    second = responses(Path(second_path))
    first = responses(Path(main_path), set(second))
    ids = set(second) & set(first)
    by_id = samples(ids)
    report: dict[str, Any] = {"files_both_judged": len(ids), "files_found": len(by_id)}
    for min_conf in (3, 2):
        pairs = []
        for i in sorted(by_id):
            a = labeled(by_id[i], first[i], min_conf)
            b = labeled(by_id[i], second[i], min_conf)
            if a is not None and b is not None:
                pairs.append((a, b))
        block: dict[str, Any] = {"files_parsed_by_both": len(pairs)}
        for origin in ("all", "human", "generated"):
            sel = [(a, b) for a, b in pairs if origin == "all" or a.origin == origin]
            if not sel:
                continue
            gold, pred = [a for a, _ in sel], [b for _, b in sel]
            ev = evaluate(gold, pred, labels=MODEL_TARGETS, n_boot=200)
            evj = evaluate(gold, pred, labels=JUDGMENT, n_boot=200)
            flag_a = [bool(a.spans) for a in gold]
            flag_b = [bool(b.spans) for b in pred]
            block[origin] = {
                "files": len(sel),
                "span_macro_f1_all_labels": ev["span_macro_f1"],
                "span_macro_f1_judgment": evj["span_macro_f1"],
                "span_macro_f1_judgment_ci95": evj["span_macro_f1_ci95"],
                "line_macro_f1_all_labels": ev["line_macro_f1"],
                "per_label_span_f1": {k: v["f1"] for k, v in ev["span"].items()},
                "main_flags_files": round(sum(flag_a) / len(sel), 4),
                "second_flags_files": round(sum(flag_b) / len(sel), 4),
                "file_flag_agreement": round(
                    sum(x == y for x, y in zip(flag_a, flag_b, strict=True)) / len(sel), 4
                ),
            }
        report[f"min_confidence_{min_conf}"] = block
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    text = orjson.dumps(report, option=orjson.OPT_INDENT_2 | orjson.OPT_SERIALIZE_NUMPY)
    Path(out_path).write_bytes(text + b"\n")
    print(text.decode())


if __name__ == "__main__":
    main(*sys.argv[1:4])
