"""Baseline B0: ruff diagnostics mapped to labels plus this package's AST and comment heuristics."""

from __future__ import annotations

import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from slopdet.rules.ast_rules import ast_spans
from slopdet.rules.comments import comment_spans
from slopdet.rules.ruff_rules import ruff_spans_many
from slopdet.schema import Span


def merge_spans(spans: list[Span]) -> list[Span]:
    """Union overlapping spans of the same label; sources are joined, the highest score is kept."""
    by_label: dict[str, list[Span]] = defaultdict(list)
    for s in spans:
        by_label[s.label].append(s)
    out: list[Span] = []
    for label, group in by_label.items():
        group.sort(key=lambda s: (s.start, s.end))
        cur_s, cur_e, srcs = group[0].start, group[0].end, {group[0].source}
        score = group[0].score
        for s in group[1:]:
            if s.start <= cur_e:
                cur_e = max(cur_e, s.end)
                srcs.add(s.source)
                score = max(score, s.score)
            else:
                out.append(Span(cur_s, cur_e, label, score, "+".join(sorted(srcs))))
                cur_s, cur_e, srcs, score = s.start, s.end, {s.source}, s.score
        out.append(Span(cur_s, cur_e, label, score, "+".join(sorted(srcs))))
    return sorted(out)


def run_rules_many(codes: list[str], batch: int = 500) -> list[list[Span]]:
    results: list[list[Span]] = []
    for i in range(0, len(codes), batch):
        chunk = codes[i : i + batch]
        ruff = ruff_spans_many(chunk)
        for code, r in zip(chunk, ruff, strict=True):
            results.append(merge_spans([*r, *ast_spans(code), *comment_spans(code)]))
    return results


def run_rules(code: str) -> list[Span]:
    return run_rules_many([code])[0]


def run_rules_parallel(codes: list[str], workers: int = 0, batch: int = 500) -> list[list[Span]]:
    """`run_rules_many` across processes; workers defaults to $SLOP_WORKERS or the CPU count."""
    workers = workers or int(os.environ.get("SLOP_WORKERS", os.cpu_count() or 1))
    if workers <= 1 or len(codes) <= batch:
        return run_rules_many(codes, batch)
    chunks = [codes[i : i + batch] for i in range(0, len(codes), batch)]
    results: list[list[Span]] = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(run_rules_many, chunks):
            results.extend(r)
    return results
