"""Turn samples into line-aligned token windows for the line tagger.

A window never splits a line: lines are packed greedily until the token budget is full, and a
single line longer than the budget is truncated. Each token carries the window-local index of the
line it starts in, so the model can mean-pool tokens into one vector per line.

Windows hold compact numpy arrays (int32 tokens, uint8 targets), so a training set of hundreds of
millions of tokens fits in memory, and `encode_many` tokenizes in batches.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from slopdet.labels import MODEL_TARGETS
from slopdet.schema import Sample

LABELS: tuple[str, ...] = MODEL_TARGETS
LABEL_INDEX = {lab: i for i, lab in enumerate(LABELS)}


@dataclass
class Window:
    sample_id: str
    input_ids: np.ndarray  # int32 [tokens], CLS and SEP included
    line_ids: np.ndarray  # int16 [tokens]: -1 for special tokens, else window-local line index
    lines: np.ndarray  # int32 [lines]: global 1-based line number of each window-local line
    labels: np.ndarray  # uint8 [lines, labels]
    weights: np.ndarray  # uint8 [lines, labels]: 0 leaves that target out of the loss


CERTAIN = 1.0 - 1e-6  # spans scored below this (judge confidence 1-2) are left out of the loss


def line_labels(sample: Sample, n_lines: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-line targets and loss weights, both uint8 [n_lines, labels]. Certain spans are
    positives; lines covered only by uncertain spans get weight 0 for that label, so they count
    as neither slop nor clean."""
    labels = np.zeros((n_lines, len(LABELS)), dtype=np.uint8)
    weights = np.ones((n_lines, len(LABELS)), dtype=np.uint8)
    for sp in sorted(sample.spans, key=lambda s: -s.score):
        j = LABEL_INDEX.get(sp.label)
        if j is None or sp.start > n_lines:
            continue
        a, b = sp.start - 1, min(sp.end, n_lines)
        if sp.score >= CERTAIN:
            labels[a:b, j] = 1
        else:
            w = weights[a:b, j]
            w[labels[a:b, j] == 0] = 0
    return labels, weights


def injected_lines(sample: Sample) -> set[int] | None:
    """Lines of an injected sample's injected spans; None for other samples. The rest of an
    injected file repeats the human file it came from, which is in the training set already."""
    if sample.origin != "injected":
        return None
    return {ln for sp in sample.spans if "inject" in sp.source for ln in sp.lines()}


def _line_starts(code: str) -> np.ndarray:
    chars = np.frombuffer(code.encode("utf-32-le", "surrogatepass"), dtype=np.uint32)
    return np.concatenate([[0], np.flatnonzero(chars == 10) + 1])


def _windows(
    sample: Sample,
    ids: Sequence[int],
    offsets: Sequence[tuple[int, int]],
    tokenizer: Any,
    max_len: int,
    keep: set[int] | None,
) -> list[Window]:
    code = sample.code
    n_lines = len(code.splitlines())
    if n_lines == 0 or not ids:
        return []
    tok = np.asarray(ids, dtype=np.int32)
    tok_line = np.searchsorted(_line_starts(code), np.asarray(offsets)[:, 0], side="right") - 1
    ok = (tok_line >= 0) & (tok_line < n_lines)
    tok, tok_line = tok[ok], tok_line[ok]
    counts = np.bincount(tok_line, minlength=n_lines)
    first = np.cumsum(counts) - counts
    labels, weights = line_labels(sample, n_lines)
    budget = max_len - 2
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
    out: list[Window] = []
    cur: list[tuple[int, int]] = []  # (0-based line, tokens taken)
    used = 0

    def flush() -> None:
        if not cur:
            return
        lines0 = np.array([ln for ln, _ in cur], dtype=np.int32)
        if keep is None or any(int(ln) + 1 in keep for ln in lines0):
            sizes = [c for _, c in cur]
            body = np.concatenate([tok[first[ln] : first[ln] + c] for ln, c in cur])
            out.append(
                Window(
                    sample.id,
                    np.concatenate([[cls], body, [sep]]).astype(np.int32),
                    np.concatenate([[-1], np.repeat(np.arange(len(cur)), sizes), [-1]]).astype(
                        np.int16
                    ),
                    lines0 + 1,
                    labels[lines0],
                    weights[lines0],
                )
            )
        cur.clear()

    for ln in np.flatnonzero(counts).tolist():  # blank lines have no tokens and are skipped
        c = min(int(counts[ln]), budget)
        if used + c > budget:
            flush()
            used = 0
        cur.append((ln, c))
        used += c
    flush()
    return out


def encode(sample: Sample, tokenizer: Any, max_len: int = 1024) -> list[Window]:
    """Windows for one sample."""
    enc = tokenizer(sample.code, add_special_tokens=False, return_offsets_mapping=True)
    return _windows(sample, enc["input_ids"], enc["offset_mapping"], tokenizer, max_len, None)


def encode_many(
    samples: Iterable[Sample],
    tokenizer: Any,
    max_len: int = 1024,
    keep: Callable[[Sample], set[int] | None] | None = None,
    batch: int = 512,
) -> Iterator[Window]:
    """Windows for many samples, tokenized in batches. `keep(sample)` may return the lines a
    window must touch to be kept (None keeps every window of that sample)."""
    buf: list[Sample] = []

    def run() -> Iterator[Window]:
        enc = tokenizer(
            [s.code for s in buf], add_special_tokens=False, return_offsets_mapping=True
        )
        for s, ids, offs in zip(buf, enc["input_ids"], enc["offset_mapping"], strict=True):
            yield from _windows(s, ids, offs, tokenizer, max_len, keep(s) if keep else None)
        buf.clear()

    for s in samples:
        buf.append(s)
        if len(buf) >= batch:
            yield from run()
    if buf:
        yield from run()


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
        ids[i, :k] = torch.from_numpy(w.input_ids)
        mask[i, :k] = 1
        line_ids[i, :k] = torch.from_numpy(w.line_ids)
        m = len(w.lines)
        if m:
            labels[i, :m] = torch.from_numpy(w.labels)
            weights[i, :m] = torch.from_numpy(w.weights)
        n_lines[i] = m
    return {
        "input_ids": ids,
        "attention_mask": mask,
        "line_ids": line_ids,
        "labels": labels,
        "weights": weights,
        "n_lines": n_lines,
    }
