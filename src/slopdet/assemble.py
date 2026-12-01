"""Assemble M6 training data from the three label sources.

- injected samples: exact spans for the injected pattern; on lines the teacher did not touch, the
  judge's labels for the original human file are carried over (human code has slop too, and
  leaving it unlabeled would teach the model that it is fine)
- generated and human samples: judge spans
- every sample: rule spans for the mechanical labels (dead-code, placeholder), which rules find
  more reliably than the judge
"""

from __future__ import annotations

import difflib
from collections import Counter
from collections.abc import Iterable
from typing import Any

from slopdet.inject.splice import changed_lines
from slopdet.labels import MECHANICAL
from slopdet.rules import merge_spans, run_rules_parallel
from slopdet.schema import Sample, Span

RULE_LABELS = frozenset(MECHANICAL) - {"hallucinated-import"}


def line_mapping(old: str, new: str) -> dict[int, int]:
    """1-based old line -> new line, for lines inside unchanged blocks."""
    a = [ln.strip() for ln in old.splitlines()]
    b = [ln.strip() for ln in new.splitlines()]
    out: dict[int, int] = {}
    for blk in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            out[blk.a + k + 1] = blk.b + k + 1
    return out


def carry_over(original: str, new: str, spans: Iterable[Span]) -> list[Span]:
    """Move spans from `original` onto `new`; spans touching changed lines are dropped."""
    m = line_mapping(original, new)
    changed = changed_lines(original, new)
    out = []
    for s in spans:
        lines = [m.get(ln) for ln in s.lines()]
        if any(x is None for x in lines):
            continue
        mapped = [x for x in lines if x is not None]
        start, end = min(mapped), max(mapped)
        if end - start != s.end - s.start or any(start <= c <= end for c in changed):
            continue
        out.append(Span(start, end, s.label, s.score, s.source))
    return out


def assemble(
    injected: list[Sample],
    human_judged: dict[str, Sample],
    others: list[Sample],
) -> tuple[list[Sample], dict[str, Any]]:
    """Training samples with merged labels, plus counts of where labels came from."""
    stats: Counter[str] = Counter()
    rows: list[Sample] = []
    for s in injected:
        src = human_judged.get(s.meta.get("source_id", ""))
        spans = list(s.spans)
        if src is not None:
            carried = [
                sp for sp in carry_over(src.code, s.code, src.spans) if sp.label not in RULE_LABELS
            ]
            spans += carried
            stats["injected_with_silver"] += 1
            stats["carried_spans"] += len(carried)
        else:
            stats["injected_without_silver"] += 1
        rows.append(Sample(s.id, s.code, spans, s.split, s.origin, s.meta))
    for s in others:
        spans = [sp for sp in s.spans if sp.label not in RULE_LABELS]
        rows.append(Sample(s.id, s.code, spans, s.split, s.origin, s.meta))
        stats[f"{s.origin}_samples"] += 1
    rule_spans = run_rules_parallel([r.code for r in rows])
    out = []
    for r, found in zip(rows, rule_spans, strict=True):
        mech = [sp for sp in found if sp.label in RULE_LABELS]
        stats["rule_spans"] += len(mech)
        out.append(Sample(r.id, r.code, merge_spans(r.spans + mech), r.split, r.origin, r.meta))
    stats["samples"] = len(out)
    return out, dict(stats)
