"""Train, threshold and run the line tagger (M6)."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from slopdet.labels import JUDGMENT
from slopdet.metrics import evaluate
from slopdet.schema import Sample, Span, read_jsonl
from slopdet.tagger.data import LABELS, Window, collate, encode_many, injected_lines
from slopdet.tagger.model import LineTagger, loss_fn

JUDGMENT_IDX = [LABELS.index(lab) for lab in JUDGMENT]
# 0.10 .. 0.90 in steps of 0.05, then finer up to 0.995: pos_weight pushes line probabilities
# up, so the best operating point can sit well above 0.9 (protocol amendment 2026-12-01).
THRESHOLDS = [round(0.1 + 0.05 * i, 2) for i in range(17)] + [
    0.92,
    0.94,
    0.95,
    0.96,
    0.97,
    0.98,
    0.99,
    0.995,
]


@dataclass
class TrainConfig:
    train: list[str] = field(default_factory=list)
    val: str = ""
    out_dir: str = "runs/tagger"
    model: str = "answerdotai/ModernBERT-base"
    max_len: int = 1024
    batch_tokens: int = 16384
    lr: float = 5e-5
    head_lr: float = 1e-3
    epochs: int = 3
    warmup: float = 0.06
    weight_decay: float = 0.01
    file_coef: float = 0.2
    pos_weight_cap: float = 20.0
    grad_clip: float = 1.0
    seed: int = 0
    bf16: bool = True
    max_train_samples: int = 0
    max_val_samples: int = 0
    crop_injected: bool = True  # keep only the windows of injected samples that hold the injection
    time_limit_h: float = 0.0  # stop training early (then evaluate and save) after this many hours
    origins: list[str] = field(default_factory=list)  # train only on these origins; empty = all


def batches(
    windows: list[Window], batch_tokens: int, rng: random.Random | None
) -> list[list[Window]]:
    """Length-bucketed batches whose padded size stays under batch_tokens."""
    order = sorted(range(len(windows)), key=lambda i: len(windows[i].input_ids))
    out: list[list[Window]] = []
    cur: list[Window] = []
    longest = 0
    for i in order:
        w = windows[i]
        longest_new = max(longest, len(w.input_ids))
        if cur and longest_new * (len(cur) + 1) > batch_tokens:
            out.append(cur)
            cur, longest_new = [], len(w.input_ids)
        cur.append(w)
        longest = longest_new
    if cur:
        out.append(cur)
    if rng is not None:
        rng.shuffle(out)
    return out


def pos_weights(windows: list[Window], cap: float) -> torch.Tensor:
    pos = np.zeros(len(LABELS), dtype=np.int64)
    tot = np.zeros(len(LABELS), dtype=np.int64)
    for w in windows:
        pos += (w.labels & w.weights).sum(0, dtype=np.int64)
        tot += w.weights.sum(0, dtype=np.int64)
    p, t = torch.from_numpy(pos).float(), torch.from_numpy(tot).float()
    return ((t - p) / p.clamp(min=1.0)).clamp(min=1.0, max=cap)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _autocast(device: torch.device, bf16: bool) -> Any:
    if bf16 and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast(device.type, enabled=False)


@torch.no_grad()
def line_probs(
    model: LineTagger,
    tokenizer: Any,
    samples: Sequence[Sample],
    max_len: int,
    batch_tokens: int,
    bf16: bool = True,
    keep: Callable[[Sample], set[int] | None] | None = None,
) -> dict[str, dict[int, list[float]]]:
    """sample id -> {line number -> per-label probability}. With `keep`, only windows touching
    the lines it returns for a sample are run (windows are packed the same way either way)."""
    device = next(model.parameters()).device
    model.eval()
    windows = list(encode_many(samples, tokenizer, max_len, keep=keep))
    out: dict[str, dict[int, list[float]]] = {s.id: {} for s in samples}
    for batch in batches(windows, batch_tokens, None):
        b = collate(batch, tokenizer.pad_token_id)
        with _autocast(device, bf16):
            logits, _file, _valid = model(
                b["input_ids"].to(device),
                b["attention_mask"].to(device),
                b["line_ids"].to(device),
                b["n_lines"].to(device),
            )
        probs = torch.sigmoid(logits.float()).cpu()
        for i, w in enumerate(batch):
            for k, ln in enumerate(w.lines.tolist()):
                out[w.sample_id][ln] = probs[i, k].tolist()
    return out


def spans_at(probs: dict[int, list[float]], code: str, threshold: float) -> list[Span]:
    """Contiguous runs of lines at or above threshold (blank lines may sit inside a run)."""
    blank = {i + 1 for i, ln in enumerate(code.splitlines()) if not ln.strip()}
    spans: list[Span] = []
    for j, lab in enumerate(LABELS):
        run: list[int] = []
        best = 0.0
        prev = None
        for ln in sorted(probs):
            p = probs[ln][j]
            if p >= threshold:
                contiguous = prev is not None and all(x in blank for x in range(prev + 1, ln))
                if run and not contiguous:
                    spans.append(Span(run[0], run[-1], lab, score=best, source="tagger"))
                    run, best = [], 0.0
                run.append(ln)
                best = max(best, p)
                prev = ln
            elif run:
                spans.append(Span(run[0], run[-1], lab, score=best, source="tagger"))
                run, best, prev = [], 0.0, None
        if run:
            spans.append(Span(run[0], run[-1], lab, score=best, source="tagger"))
    return spans


def to_predictions(
    samples: Sequence[Sample], probs: dict[str, dict[int, list[float]]], threshold: float
) -> list[Sample]:
    out = []
    for s in samples:
        p = probs.get(s.id, {})
        file_score = max((max(v[j] for j in JUDGMENT_IDX) for v in p.values()), default=0.0)
        out.append(
            Sample(
                s.id,
                s.code,
                spans_at(p, s.code, threshold),
                s.split,
                s.origin,
                {**s.meta, "file_score": round(file_score, 6), "predictor": "tagger"},
            )
        )
    return out


def choose_threshold(
    gold: Sequence[Sample], probs: dict[str, dict[int, list[float]]]
) -> tuple[float, dict[str, float]]:
    scores = {}
    for t in THRESHOLDS:
        scores[t] = evaluate(gold, to_predictions(gold, probs, t), n_boot=0)["span_macro_f1"]
    best = max(scores, key=lambda t: (scores[t], -abs(t - 0.5)))
    return best, {str(k): v for k, v in scores.items()}


def save(model: LineTagger, cfg: TrainConfig, threshold: float, path: Path) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": asdict(cfg),
            "labels": list(LABELS),
            "threshold": threshold,
            "encoder_config": model.encoder.config.to_dict(),  # type: ignore[operator,union-attr]
        },
        path,
    )


def load(path: str | Path, device: str | None = None) -> tuple[LineTagger, Any, dict[str, Any]]:
    from transformers import AutoConfig, AutoTokenizer

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    enc_cfg = dict(ckpt["encoder_config"])
    model_type = enc_cfg.pop("model_type")
    config = AutoConfig.for_model(model_type, **enc_cfg)
    model = LineTagger.from_config(config, len(ckpt["labels"]))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device or _device())
    tokenizer = AutoTokenizer.from_pretrained(ckpt["config"]["model"])
    return model, tokenizer, ckpt


def _schedule(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return max(0.0, 0.5 * (1 + math.cos(math.pi * progress)))


def _iter(paths: Sequence[str], origins: Sequence[str] = ()) -> Iterator[Sample]:
    for p in paths:
        for s in read_jsonl(p):
            if not origins or s.origin in origins:
                yield s


def _read(
    paths: Sequence[str], limit: int, rng: random.Random, origins: Sequence[str] = ()
) -> list[Sample]:
    """All samples, or a uniform sample of `limit` of them (reservoir, so memory stays small)."""
    if not limit:
        return list(_iter(paths, origins))
    keep: list[Sample] = []
    for i, s in enumerate(_iter(paths, origins)):
        if i < limit:
            keep.append(s)
        else:
            j = rng.randrange(i + 1)
            if j < limit:
                keep[j] = s
    return keep


def train(
    cfg: TrainConfig,
    model: LineTagger | None = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    device = _device()
    if model is None:
        model = LineTagger.from_pretrained(cfg.model, len(LABELS))
    model.to(device)

    source = (
        _read(cfg.train, cfg.max_train_samples, rng, cfg.origins) if cfg.max_train_samples else None
    )
    val_samples = _read([cfg.val], cfg.max_val_samples, rng) if cfg.val else []
    n_train = 0

    def counted(samples: Iterator[Sample] | list[Sample]) -> Iterator[Sample]:
        nonlocal n_train
        for s in samples:
            n_train += 1
            yield s

    keep = injected_lines if cfg.crop_injected else None
    windows = list(
        encode_many(
            counted(source or _iter(cfg.train, cfg.origins)), tokenizer, cfg.max_len, keep=keep
        )
    )
    n_tokens = sum(len(w.input_ids) for w in windows)
    print(f"train: {n_train} samples, {len(windows)} windows, {n_tokens} tokens", flush=True)
    pw = pos_weights(windows, cfg.pos_weight_cap).to(device)
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    opt = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": cfg.lr},
            {"params": head_params, "lr": cfg.head_lr},
        ],
        weight_decay=cfg.weight_decay,
    )
    base_lrs = [g["lr"] for g in opt.param_groups]
    steps_per_epoch = len(batches(windows, cfg.batch_tokens, None))
    total = steps_per_epoch * cfg.epochs
    warmup = int(cfg.warmup * total)
    step = 0
    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {"span_macro_f1": -1.0}
    t0 = time.time()
    seen_tokens = 0
    stopped_early = False
    metrics_log = open(out / "metrics.jsonl", "a")  # noqa: SIM115 - kept open for the run
    try:
        for epoch in range(cfg.epochs):
            model.train()
            for batch in batches(windows, cfg.batch_tokens, rng):
                if cfg.time_limit_h and time.time() - t0 > cfg.time_limit_h * 3600:
                    stopped_early = True
                    break
                b = collate(batch, tokenizer.pad_token_id)
                seen_tokens += sum(len(w.input_ids) for w in batch)
                file_target = (b["labels"][:, :, JUDGMENT_IDX].amax(dim=(1, 2)) > 0).float()
                for g, lr in zip(opt.param_groups, base_lrs, strict=True):
                    g["lr"] = lr * _schedule(step, total, warmup)
                with _autocast(device, cfg.bf16):
                    logits, file_logit, _v = model(
                        b["input_ids"].to(device),
                        b["attention_mask"].to(device),
                        b["line_ids"].to(device),
                        b["n_lines"].to(device),
                    )
                loss, parts = loss_fn(
                    logits,
                    file_logit,
                    b["labels"].to(device),
                    b["weights"].to(device),
                    file_target.to(device),
                    pw,
                    cfg.file_coef,
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
                step += 1
                if step % 50 == 0 or step == total:
                    elapsed = time.time() - t0
                    log_row = {
                        "step": step,
                        "of": total,
                        "epoch": epoch,
                        "loss": float(loss.detach()),
                        **{k: float(v) for k, v in parts.items()},
                        "elapsed_s": round(elapsed, 1),
                        "tokens_per_s": round(seen_tokens / max(elapsed, 1e-9)),
                    }
                    metrics_log.write(json.dumps(log_row) + "\n")
                    metrics_log.flush()
            if val_samples:
                probs = line_probs(
                    model, tokenizer, val_samples, cfg.max_len, cfg.batch_tokens, cfg.bf16
                )
                t, grid = choose_threshold(val_samples, probs)
                res = evaluate(val_samples, to_predictions(val_samples, probs, t), n_boot=0)
                row: dict[str, Any] = {
                    "epoch": epoch,
                    "step": step,
                    "threshold": t,
                    "span_macro_f1": res["span_macro_f1"],
                    "line_macro_f1": res["line_macro_f1"],
                    "file_auroc": res["file_auroc"],
                    "grid": grid,
                }
                history.append(row)
                metrics_log.write(json.dumps({"eval": row}) + "\n")
                metrics_log.flush()
                if res["span_macro_f1"] > best["span_macro_f1"]:
                    best = {**row}
                    save(model, cfg, t, out / "best.pt")
            else:
                save(model, cfg, 0.5, out / "best.pt")
            if stopped_early:
                break
    finally:
        metrics_log.close()
    summary = {
        "steps": step,
        "of": total,
        "stopped_early": stopped_early,
        "train_samples": n_train,
        "train_windows": len(windows),
        "train_tokens": n_tokens,
        "best": best,
        "history": history,
        "pos_weight": [round(x, 3) for x in pw.tolist()],
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
