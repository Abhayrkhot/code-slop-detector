"""Build teacher requests from the human corpus, and injected samples from teacher responses."""

from __future__ import annotations

import gzip
import random
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import orjson

from slopdet.canon import format_sources
from slopdet.inject.prompts import VARIANTS, build_messages
from slopdet.inject.splice import (
    Injection,
    Reject,
    changed_lines,
    clean_block,
    extract,
    extract_code,
    new_line_of,
    parse_pair,
    splice,
)
from slopdet.inject.targets import Target, eligible_labels, find_targets
from slopdet.rules.ruff_rules import ruff_spans_many
from slopdet.schema import Sample, Span, read_jsonl, write_jsonl

PER_FILE = {"train": 8, "val": 4, "test": 4}
LABEL_WEIGHT = defaultdict(lambda: 1.0, {"hollow-test": 4.0})
SPLITS = ("train", "val", "test")


def _open(path: Path | str, mode: str = "rb") -> Any:
    return gzip.open(path, mode) if str(path).endswith(".gz") else open(path, mode)


def iter_jsonl(path: Path | str) -> Iterator[dict[str, Any]]:
    with _open(path) as f:
        for line in f:
            if line.strip():
                yield orjson.loads(line)


# --------------------------------------------------------------------------------- requests


def _choose(
    rng: random.Random, pairs: list[tuple[Target, str]], n: int
) -> list[tuple[Target, str]]:
    """Weighted sample without replacement (Efraimidis-Spirakis), distinct targets first."""
    keyed = sorted(pairs, key=lambda p: rng.random() ** (1.0 / LABEL_WEIGHT[p[1]]), reverse=True)
    chosen: list[tuple[Target, str]] = []
    used: set[int] = set()
    for t, lab in keyed:
        if len(chosen) < n and t.start not in used:
            chosen.append((t, lab))
            used.add(t.start)
    for p in keyed:
        if len(chosen) >= n:
            break
        if p not in chosen:
            chosen.append(p)
    return chosen


def build_requests(
    corpus: Path,
    out: Path,
    seed: int = 0,
    splits: tuple[str, ...] = SPLITS,
    skip_sample_ids: frozenset[str] = frozenset(),
    per_file: int = 0,
) -> Counter[str]:
    """Teacher requests. Requests for a file depend only on the file and the seed, so a file's
    requests are identical across runs; `skip_sample_ids` and `per_file` build an add-on set."""
    counts: Counter[str] = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wb") as f:
        for split in splits:
            for s in read_jsonl(corpus / f"human_{split}.jsonl"):
                if s.id in skip_sample_ids:
                    continue
                path = s.meta.get("path", "")
                targets = find_targets(s.code, path)
                if not targets:
                    counts["files_without_targets"] += 1
                    continue
                rng = random.Random(f"{seed}:{s.id}")
                lines = s.code.splitlines()
                imports = [ln for ln in lines if ln.startswith(("import ", "from "))]
                pairs = [(t, lab) for t in targets for lab in eligible_labels(t)]
                n = per_file or PER_FILE[split]
                for k, (t, lab) in enumerate(_choose(rng, pairs, n)):
                    call = None
                    if lab == "reinvented-stdlib":
                        variant = "replace-call" if t.calls and rng.random() < 0.7 else "helper"
                        call = rng.choice(t.calls) if variant == "replace-call" else None
                    else:
                        variant = rng.choice(VARIANTS[lab])[0]
                    func = "\n".join(lines[t.start - 1 : t.end])
                    req = {
                        "id": f"{s.id}#{k}",
                        "sample_id": s.id,
                        "split": split,
                        "label": lab,
                        "variant": variant,
                        "call": call,
                        "target": asdict(t),
                        "messages": build_messages(lab, variant, func, path, t.cls, imports, call),
                        "max_tokens": int(min(3072, len(func) / 3.2 * 2.5 + 400)),
                    }
                    f.write(orjson.dumps(req) + b"\n")
                    counts[f"{split}:{lab}"] += 1
                    counts["requests"] += 1
    return counts


# ------------------------------------------------------------------------------------ build


@dataclass
class Accepted:
    req: dict[str, Any]
    block: str
    inj: Injection


def _target(req: dict[str, Any]) -> Target:
    t = dict(req["target"])
    t["calls"] = tuple(t["calls"])
    return Target(**t)


def _dead_spans(codes: list[str | None], need: list[bool]) -> list[list[Span]]:
    idx = [i for i, (c, n) in enumerate(zip(codes, need, strict=True)) if n and c is not None]
    found = ruff_spans_many([codes[i] or "" for i in idx]) if idx else []
    out: list[list[Span]] = [[] for _ in codes]
    for i, spans in zip(idx, found, strict=True):
        out[i] = [s for s in spans if s.label == "dead-code"]
    return out


def _compose(
    original: str, a: Accepted, b: Accepted, formatted: str | None, dead: list[Span]
) -> list[Span]:
    """Spans for a file with two injected regions: a (upper) and b (lower)."""
    ta, tb = _target(a.req), _target(b.req)
    tree, original_tree = parse_pair(original, formatted)
    assert formatted is not None
    changed = changed_lines(original, formatted)
    # The first surviving original line between the two regions splits their changed lines.
    lines = original.splitlines()
    boundary = None
    for ln in range(ta.end + 1, tb.start):
        if lines[ln - 1].strip():
            boundary = new_line_of(original, formatted, ln)
            if boundary is not None:
                break
    if boundary is None:
        raise Reject("no_boundary")
    spans: list[Span] = []
    for acc, t, part in (
        (a, ta, {ln for ln in changed if ln < boundary}),
        (b, tb, {ln for ln in changed if ln > boundary}),
    ):
        inj = extract(
            acc.req["label"], formatted, tree, original_tree, part, t.name, t.lines(), dead
        )
        spans += inj.spans
    return spans


def build_injected(
    corpus: Path,
    requests: list[Path],
    responses: list[Path],
    out_dir: Path,
    teacher: str,
    seed: int = 0,
    compose_rate: float = 0.3,
    batch: int = 500,
) -> dict[str, Any]:
    originals = {s.id: s for split in SPLITS for s in read_jsonl(corpus / f"human_{split}.jsonl")}
    resp = {r["id"]: r for p in responses for r in iter_jsonl(p)}
    stats: dict[str, Counter[str]] = defaultdict(Counter)
    accepted: dict[str, list[Accepted]] = defaultdict(list)

    def flush(items: list[tuple[dict[str, Any], str, str]]) -> None:
        formatted = format_sources([raw for _r, _b, raw in items])
        dead = _dead_spans(formatted, [r["label"] == "dead-code" for r, _b, _raw in items])
        for (req, block, _raw), new, d in zip(items, formatted, dead, strict=True):
            t = _target(req)
            orig = originals[req["sample_id"]].code
            try:
                tree, original_tree = parse_pair(orig, new)
                assert new is not None
                inj = extract(
                    req["label"],
                    new,
                    tree,
                    original_tree,
                    changed_lines(orig, new),
                    t.name,
                    t.lines(),
                    d,
                )
            except Reject as e:
                stats[req["label"]][f"reject:{e.reason}"] += 1
                continue
            stats[req["label"]]["accepted"] += 1
            stats[req["label"]]["labeled_lines"] += sum(s.end - s.start + 1 for s in inj.spans)
            stats[req["label"]]["changed_lines"] += inj.changed
            stats[req["label"]]["unlabeled_lines"] += inj.unlabeled
            accepted[req["sample_id"]].append(Accepted(req, block, inj))

    pending: list[tuple[dict[str, Any], str, str]] = []
    for req in (r for p in requests for r in iter_jsonl(p)):
        lab = req["label"]
        stats[lab]["requests"] += 1
        r = resp.get(req["id"])
        if r is None:
            stats[lab]["missing_response"] += 1
            continue
        if r.get("finish_reason") == "length":
            stats[lab]["reject:truncated"] += 1
            continue
        t = _target(req)
        try:
            block = clean_block(extract_code(r["text"]), lab)
        except Reject as e:
            stats[lab][f"reject:{e.reason}"] += 1
            continue
        orig = originals[req["sample_id"]].code
        pending.append((req, block, splice(orig, t.start, t.end, t.indent, block)))
        if len(pending) >= batch:
            flush(pending)
            pending = []
    if pending:
        flush(pending)

    # Compose a second injection into some files: apply the lower region first so the upper
    # region's line numbers stay valid, then format once and re-extract both regions.
    rng = random.Random(seed)
    composites: dict[str, Sample] = {}
    plans: list[tuple[str, Accepted, Accepted, str]] = []
    for sid, accs in accepted.items():
        if len(accs) < 2 or rng.random() >= compose_rate:
            continue
        accs = sorted(accs, key=lambda a: a.req["target"]["start"])
        pairs = [
            (x, y)
            for i, x in enumerate(accs)
            for y in accs[i + 1 :]
            if x.req["target"]["end"] < y.req["target"]["start"]
            and x.req["label"] != y.req["label"]
        ]
        if not pairs:
            continue
        a, b = rng.choice(pairs)
        orig = originals[sid].code
        ta, tb = _target(a.req), _target(b.req)
        raw = splice(
            splice(orig, tb.start, tb.end, tb.indent, b.block), ta.start, ta.end, ta.indent, a.block
        )
        plans.append((sid, a, b, raw))
    for i in range(0, len(plans), batch):
        chunk = plans[i : i + batch]
        formatted = format_sources([raw for *_x, raw in chunk])
        dead = _dead_spans(
            formatted,
            [
                a.req["label"] == "dead-code" or b.req["label"] == "dead-code"
                for _s, a, b, _r in chunk
            ],
        )
        for (sid, a, b, _raw), new, d in zip(chunk, formatted, dead, strict=True):
            try:
                spans = _compose(originals[sid].code, a, b, new, d)
            except Reject as e:
                stats["_composite"][f"reject:{e.reason}"] += 1
                continue
            assert new is not None
            src = originals[sid]
            composites[sid] = Sample(
                id=f"{sid}#mix",
                code=new,
                spans=spans,
                split=src.split,
                origin="injected",
                meta=_meta(src, [a, b], teacher),
            )
            stats["_composite"]["accepted"] += 1

    by_split: dict[str, list[Sample]] = {s: [] for s in SPLITS}
    for sid, accs in sorted(accepted.items()):
        src = originals[sid]
        singles = [
            Sample(
                id=a.req["id"],
                code=a.inj.code,
                spans=a.inj.spans,
                split=src.split,
                origin="injected",
                meta=_meta(src, [a], teacher),
            )
            for a in accs
        ]
        if src.split == "train":
            by_split["train"] += singles + ([composites[sid]] if sid in composites else [])
        else:  # one sample per source file keeps held-out samples independent
            by_split[src.split].append(composites.get(sid) or random.Random(sid).choice(singles))
    report: dict[str, Any] = {"teacher": teacher, "labels": {}, "splits": {}}
    for split, samples in by_split.items():
        write_jsonl(out_dir / f"injected_{split}.jsonl", samples)
        report["splits"][split] = {
            "samples": len(samples),
            "source_files": len({s.meta["source_id"] for s in samples}),
            "composites": sum(s.id.endswith("#mix") for s in samples),
            "spans": dict(Counter(sp.label for s in samples for sp in s.spans)),
        }
    for lab, c in sorted(stats.items()):
        acc = c.get("accepted", 0)
        row: dict[str, Any] = dict(sorted(c.items()))
        if lab != "_composite" and c.get("requests"):
            row["accept_rate"] = round(acc / c["requests"], 4)
            if acc:
                row["mean_labeled_lines"] = round(c["labeled_lines"] / acc, 2)
                row["unlabeled_share"] = round(c["unlabeled_lines"] / max(c["changed_lines"], 1), 4)
        report["labels"][lab] = row
    return report


def _meta(src: Sample, accs: list[Accepted], teacher: str) -> dict[str, Any]:
    return {
        "source_id": src.id,
        "repo": src.meta.get("repo"),
        "path": src.meta.get("path"),
        "license": src.meta.get("license"),
        "teacher": teacher,
        "injections": [
            {
                "label": a.req["label"],
                "variant": a.req["variant"],
                "target": a.req["target"]["name"],
            }
            for a in accs
        ],
    }
