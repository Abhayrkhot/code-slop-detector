"""Turn samples into line-aligned token windows for the line tagger.

A window never splits a line: lines are packed greedily until the token budget is full, and a
single line longer than the budget is truncated. Each token carries the window-local index of the
line it starts in, so the model can mean-pool tokens into one vector per line.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Any

from slopdet.labels import MODEL_TARGETS
from slopdet.schema import Sample

LABELS: tuple[str, ...] = MODEL_TARGETS
LABEL_INDEX = {lab: i for i, lab in enumerate(LABELS)}


@dataclass
class Window:
    sample_id: str
    input_ids: list[int]
    line_ids: list[int]  # -1 for special tokens, else window-local line index
    lines: list[int]  # global 1-based line number of each window-local line
    labels: list[list[float]] = field(default_factory=list)  # [line][label]
    weights: list[list[float]] = field(default_factory=list)  # loss weight per [line][label]


CERTAIN = 1.0 - 1e-6  # spans scored below this (judge confidence 1-2) are left out of the loss


def line_labels(sample: Sample, n_lines: int) -> tuple[list[list[float]], list[list[float]]]:
    """Per-line targets and loss weights. Certain spans are positives; lines covered only by
    uncertain spans get weight 0 for that label, so they count as neither slop nor clean."""
    labels = [[0.0] * len(LABELS) for _ in range(n_lines)]
    weights = [[1.0] * len(LABELS) for _ in range(n_lines)]
    for sp in sorted(sample.spans, key=lambda s: -s.score):
        j = LABEL_INDEX.get(sp.label)
        if j is None:
            continue
        for ln in range(sp.start, min(sp.end, n_lines) + 1):
            if sp.score >= CERTAIN:
                labels[ln - 1][j] = 1.0
            elif labels[ln - 1][j] == 0.0:
                weights[ln - 1][j] = 0.0
    return labels, weights


def encode(
    sample: Sample,
    tokenizer: Any,
    max_len: int = 1024,
    weights: list[list[float]] | None = None,
) -> list[Window]:
    """Windows for one sample. `weights` (per line, per label) defaults to all ones."""
    code = sample.code
    starts = [0]
    for i, ch in enumerate(code):
        if ch == "\n":
            starts.append(i + 1)
    n_lines = len(code.splitlines())
    enc = tokenizer(code, add_special_tokens=False, return_offsets_mapping=True)
    per_line: list[list[int]] = [[] for _ in range(n_lines)]
    for tok, (a, _b) in zip(enc["input_ids"], enc["offset_mapping"], strict=True):
        ln = bisect.bisect_right(starts, a) - 1
        if 0 <= ln < n_lines:
            per_line[ln].append(tok)
    labels, uncertain = line_labels(sample, n_lines)
    w = weights or uncertain
    budget = max_len - 2
    windows: list[Window] = []
    cur_ids: list[int] = []
    cur_lines: list[int] = []
    cur_line_ids: list[int] = []

    def flush() -> None:
        if not cur_lines:
            return
        windows.append(
            Window(
                sample.id,
                [tokenizer.cls_token_id, *cur_ids, tokenizer.sep_token_id],
                [-1, *cur_line_ids, -1],
                list(cur_lines),
                [labels[ln - 1] for ln in cur_lines],
                [w[ln - 1] for ln in cur_lines],
            )
        )
        cur_ids.clear()
        cur_lines.clear()
        cur_line_ids.clear()

    for ln in range(1, n_lines + 1):
        toks = per_line[ln - 1][:budget]
        if not toks:
            continue  # blank line: no tokens, never labeled or predicted
        if len(cur_ids) + len(toks) > budget:
            flush()
        local = len(cur_lines)
        cur_lines.append(ln)
        cur_ids.extend(toks)
        cur_line_ids.extend([local] * len(toks))
    flush()
    return windows


def collate(windows: list[Window], pad_id: int) -> dict[str, Any]:
    import torch

    t = max(len(w.input_ids) for w in windows)
    n = max(len(w.lines) for w in windows)
    c = len(LABELS)
    ids = torch.full((len(windows), t), pad_id, dtype=torch.long)
    mask = torch.zeros((len(windows), t), dtype=torch.long)
    line_ids = torch.full((len(windows), t), -1, dtype=torch.long)
    labels = torch.zeros((len(windows), n, c))
    weights = torch.zeros((len(windows), n, c))
    n_lines = torch.zeros(len(windows), dtype=torch.long)
    for i, w in enumerate(windows):
        k = len(w.input_ids)
        ids[i, :k] = torch.tensor(w.input_ids)
        mask[i, :k] = 1
        line_ids[i, :k] = torch.tensor(w.line_ids)
        if w.lines:
            labels[i, : len(w.lines)] = torch.tensor(w.labels)
            weights[i, : len(w.lines)] = torch.tensor(w.weights)
        n_lines[i] = len(w.lines)
    return {
        "input_ids": ids,
        "attention_mask": mask,
        "line_ids": line_ids,
        "labels": labels,
        "weights": weights,
        "n_lines": n_lines,
    }
