"""Evaluation metrics from docs/protocol.md.

- span-overlap P/R/F1 per label (a prediction matches at most one overlapping gold span of the
  same label; predictions are matched in descending score order)
- line-level P/R/F1 per label
- file-level AUROC for "contains any judgment label", using the max predicted score
- clean-file flag rate: share of files without gold judgment spans that get any judgment flag
- bootstrap confidence intervals that resample files
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from slopdet.labels import JUDGMENT
from slopdet.schema import Sample, Span


def match_counts(gold: list[Span], pred: list[Span], label: str) -> tuple[int, int, int]:
    g = [s for s in gold if s.label == label]
    p = sorted((s for s in pred if s.label == label), key=lambda s: -s.score)
    used: set[int] = set()
    tp = fp = 0
    for ps in p:
        best, best_ov = -1, 0
        for j, gs in enumerate(g):
            if j in used or not ps.overlaps(gs):
                continue
            ov = min(ps.end, gs.end) - max(ps.start, gs.start) + 1
            if ov > best_ov:
                best, best_ov = j, ov
        if best < 0:
            fp += 1
        else:
            used.add(best)
            tp += 1
    return tp, fp, len(g) - len(used)


def line_counts(gold: list[Span], pred: list[Span], label: str) -> tuple[int, int, int]:
    g = {ln for s in gold if s.label == label for ln in s.lines()}
    p = {ln for s in pred if s.label == label for ln in s.lines()}
    return len(g & p), len(p - g), len(g - p)


def prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def macro_f1(counts: np.ndarray, active: np.ndarray) -> float:
    """counts: (labels, 3) summed tp/fp/fn. Macro over labels marked active."""
    f1s = [prf(*counts[i])[2] for i in range(counts.shape[0]) if active[i]]
    return float(np.mean(f1s)) if f1s else 0.0


def auroc(scores: np.ndarray, positive: np.ndarray) -> float | None:
    pos, neg = scores[positive], scores[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):  # average ranks over ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i : j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    rank_pos = r[: len(pos)].sum()
    return float((rank_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def evaluate(
    gold: Sequence[Sample],
    pred: Sequence[Sample],
    labels: Sequence[str] = JUDGMENT,
    threshold: float = 0.0,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    by_id = {p.id: p for p in pred}
    missing = [g.id for g in gold if g.id not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} gold samples have no prediction, e.g. {missing[:3]}")
    labels = list(labels)
    nf, nl = len(gold), len(labels)
    span_c = np.zeros((nf, nl, 3))
    line_c = np.zeros((nf, nl, 3))
    file_score = np.zeros(nf)
    file_pos = np.zeros(nf, dtype=bool)
    flagged = np.zeros(nf, dtype=bool)
    judg = set(JUDGMENT)
    for i, g in enumerate(gold):
        p = [s for s in by_id[g.id].spans if s.score >= threshold]
        for j, lab in enumerate(labels):
            span_c[i, j] = match_counts(g.spans, p, lab)
            line_c[i, j] = line_counts(g.spans, p, lab)
        pj = [s.score for s in p if s.label in judg]
        # Models report a file score of their own; rule baselines fall back to the max span score.
        file_score[i] = float(by_id[g.id].meta.get("file_score", max(pj, default=0.0)))
        flagged[i] = bool(pj)
        file_pos[i] = any(s.label in judg for s in g.spans)

    support = span_c[:, :, 0].sum(0) + span_c[:, :, 2].sum(0)  # gold spans per label
    predicted = span_c[:, :, 0].sum(0) + span_c[:, :, 1].sum(0)
    # A label counts toward the macro average if it has gold spans, or if it was predicted with
    # none (its F1 is then 0), so false positives on absent labels are not free.
    active = (support > 0) | (predicted > 0)
    out: dict[str, Any] = {"n_files": nf, "threshold": threshold, "labels": labels}
    for name, c in (("span", span_c), ("line", line_c)):
        tot = c.sum(0)
        out[name] = {
            lab: dict(
                zip(
                    ("precision", "recall", "f1"), (round(x, 4) for x in prf(*tot[j])), strict=True
                ),
                tp=int(tot[j, 0]),
                fp=int(tot[j, 1]),
                fn=int(tot[j, 2]),
            )
            for j, lab in enumerate(labels)
        }
        out[f"{name}_macro_f1"] = round(macro_f1(tot, active), 4)
    rng = np.random.default_rng(seed)
    if n_boot and nf:
        boots = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, nf, nf)
            boots[b] = macro_f1(span_c[idx].sum(0), active)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out["span_macro_f1_ci95"] = [round(float(lo), 4), round(float(hi), 4)]
    out["labels_without_gold"] = [lab for j, lab in enumerate(labels) if support[j] == 0]
    a = auroc(file_score, file_pos)
    out["file_auroc"] = None if a is None else round(a, 4)
    clean = ~file_pos
    out["n_clean_files"] = int(clean.sum())
    out["clean_flag_rate"] = round(float(flagged[clean].mean()), 4) if clean.any() else None
    return out


def flag_rates(samples: Sequence[Sample], labels: Sequence[str]) -> dict[str, Any]:
    """Flag statistics for predictions on unlabeled code (e.g. B0 on the human corpus)."""
    n_lines = sum(max(s.n_lines(), 1) for s in samples)
    judg = set(JUDGMENT)
    per_label: dict[str, Any] = {}
    for lab in labels:
        spans = [sp for s in samples for sp in s.spans if sp.label == lab]
        files = sum(any(sp.label == lab for sp in s.spans) for s in samples)
        per_label[lab] = {
            "spans": len(spans),
            "per_1k_lines": round(1000 * len(spans) / n_lines, 3),
            "file_rate": round(files / len(samples), 4) if samples else 0.0,
        }
    any_j = sum(any(sp.label in judg for sp in s.spans) for s in samples)
    return {
        "files": len(samples),
        "lines": n_lines,
        "any_judgment_file_rate": round(any_j / len(samples), 4) if samples else 0.0,
        "labels": per_label,
    }
