"""The human-labeled gold set (M5): which files, in what order, and the labels people give them.

See docs/protocol.md ("Gold set" and the 2026-12-03 amendment). The gold list is a seeded,
interleaved order over three strata (T-ai-seen, T-ai-unseen, T-human), so any labeled prefix of
it is itself a balanced sample. Annotators label the 8 judgment labels in list order. What they
see is the canonical code with line numbers and nothing else: no origin, model family, judge
spans or model predictions.

Files in data/gold/:
    gold_list.jsonl      order, id, stratum, n_lines      (committed: ids only, no code)
    gold_code.jsonl      id, code                         (box only, like the rest of data/)
    labels/<name>.jsonl  one record per save, append-only (committed); the last record per id wins
"""

from __future__ import annotations

import datetime as dt
import os
import random
import re
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import orjson

from slopdet.labels import JUDGMENT
from slopdet.schema import Sample, Span

STRATA = ("ai-seen", "ai-unseen", "human")
SEED = "gold-v1"
TARGET = 300  # protocol amendment 2026-12-03c: the first 300 files of the list
AGREEMENT_FILES = 100  # the second annotator labels the first 100
ANNOTATOR = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")

# Short reference text for the labeling tool, condensed from docs/taxonomy.md.
LABEL_HELP: dict[str, tuple[str, str]] = {
    "restating-comment": (
        "A comment or docstring that only narrates what the adjacent code already says.",
        "Not slop: comments that explain why, units, invariants, edge cases, links.",
    ),
    "needless-abstraction": (
        "A function, class or layer that adds indirection without behavior: pass-through "
        "wrappers, one-method classes, single-implementation factories. Mark the def/class line.",
        "Not slop: wrappers that adapt an interface, validate, cache, or are a public extension "
        "point.",
    ),
    "defensive-redundancy": (
        "Checks that cannot fail given the surrounding code, or repeat validation already done. "
        "Mark the condition line.",
        "Not slop: validating external input at a public boundary; guarding a real None.",
    ),
    "silent-fallback": (
        "Code that hides failure: broad except that passes, returns a default or logs and goes "
        "on; defaults that mask a missing required value. Mark except line through its body.",
        "Not slop: narrow exceptions handled on purpose (except FileNotFoundError: ...).",
    ),
    "hollow-test": (
        "A test that cannot catch a regression: no assertion, assert True, only checks a type or "
        "existence, tests a mock. Mark the def test_ line (or the hollow assert).",
        "",
    ),
    "reinvented-stdlib": (
        "Hand-written code that duplicates a builtin or standard-library function.",
        "Not slop: a custom version with different semantics the code relies on.",
    ),
    "verbose-logic": (
        "A roundabout way to write something simple (if x: return True else: return False; "
        "range(len(xs)) only to index; assign then return). Clear cases only.",
        "",
    ),
    "log-noise": (
        "Logging or printing that narrates routine steps or decorates output: emoji, banners, "
        "'Starting X' / 'Successfully did X', variable dumps, leftover debug prints.",
        "Not slop: logs that record decisions, failures, or state an operator needs.",
    ),
}


def make_list(
    ai: Iterable[Sample], human: Iterable[Sample], per_stratum: int = 500, seed: str = SEED
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The ordered gold list and each file's code. Strata are shuffled with a fixed seed, then
    interleaved (seen, unseen, human, seen, ...), so every prefix stays balanced."""
    pools: dict[str, list[Sample]] = {s: [] for s in STRATA}
    for s in ai:
        pools["ai-unseen" if s.meta.get("test_only_family") else "ai-seen"].append(s)
    for s in human:
        pools["human"].append(s)
    rng = random.Random(seed)
    picked = {}
    for name in STRATA:
        pool = sorted(pools[name], key=lambda s: s.id)
        if len(pool) < per_stratum:
            raise ValueError(f"{name}: {len(pool)} files, fewer than {per_stratum}")
        rng.shuffle(pool)
        picked[name] = pool[:per_stratum]
    rows: list[dict[str, Any]] = []
    code: dict[str, str] = {}
    for k in range(per_stratum):
        for name in STRATA:
            s = picked[name][k]
            rows.append(
                {
                    "order": len(rows) + 1,
                    "id": s.id,
                    "stratum": name,
                    "n_lines": len(s.code.splitlines()),
                }
            )
            code[s.id] = s.code
    return rows, code


def _dump(rows: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in rows))
    tmp.replace(path)


def _load(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [orjson.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def write_list(rows: list[dict[str, Any]], code: dict[str, str], gold_dir: str | Path) -> None:
    d = Path(gold_dir)
    if (d / "gold_list.jsonl").exists():
        raise FileExistsError(f"{d / 'gold_list.jsonl'} exists; the gold list is made once")
    _dump(rows, d / "gold_list.jsonl")
    _dump(({"id": r["id"], "code": code[r["id"]]} for r in rows), d / "gold_code.jsonl")


def read_labels(path: str | Path) -> dict[str, dict[str, Any]]:
    """Latest record per file id from one annotator's append-only label file."""
    out: dict[str, dict[str, Any]] = {}
    for rec in _load(Path(path)):
        out[rec["id"]] = rec
    return out


def answered(gold_dir: str | Path, annotator: str, target: int = TARGET) -> int:
    """How many of the first `target` files in the list the annotator has answered (labeled or
    skipped)."""
    d = Path(gold_dir)
    labels = read_labels(d / "labels" / f"{annotator}.jsonl")
    return sum(row["id"] in labels for row in _load(d / "gold_list.jsonl")[:target])


def gold_samples(gold_dir: str | Path, annotator: str, target: int = TARGET) -> list[Sample]:
    """One annotator's labeled files among the first `target` of the list (skips left out), as
    Samples in list order. Spans get score 1 and source "gold"; the code comes from
    gold_code.jsonl."""
    d = Path(gold_dir)
    code = {r["id"]: r["code"] for r in _load(d / "gold_code.jsonl")}
    labels = read_labels(d / "labels" / f"{annotator}.jsonl")
    out = []
    for row in _load(d / "gold_list.jsonl")[:target]:
        rec = labels.get(row["id"])
        if rec is None or rec["status"] != "labeled":
            continue
        spans = [Span(s["start"], s["end"], s["label"], 1.0, "gold") for s in rec["spans"]]
        out.append(
            Sample(
                id=row["id"],
                code=code[row["id"]],
                spans=sorted(spans),
                split="test",
                origin="human" if row["stratum"] == "human" else "generated",
                meta={"stratum": row["stratum"], "order": row["order"]},
            )
        )
    return out


class LabelStore:
    """The gold list, its code, and every annotator's labels, for the labeling tool. Saves are
    appended and fsynced one record at a time, so a crash loses at most the file in progress."""

    def __init__(self, gold_dir: str | Path):
        self.dir = Path(gold_dir)
        self.rows = _load(self.dir / "gold_list.jsonl")
        if not self.rows:
            raise FileNotFoundError(f"no gold list in {self.dir}; run `slopdet gold sample`")
        self.code = {r["id"]: r["code"] for r in _load(self.dir / "gold_code.jsonl")}
        self._lock = threading.Lock()

    def _path(self, annotator: str) -> Path:
        if not ANNOTATOR.match(annotator):
            raise ValueError("annotator names are 1-32 characters of a-z, 0-9, _ and -")
        return self.dir / "labels" / f"{annotator}.jsonl"

    def progress(self, annotator: str) -> dict[str, Any]:
        labels = read_labels(self._path(annotator))
        first_open = next((r["order"] for r in self.rows if r["id"] not in labels), None)
        return {
            "annotator": annotator,
            "total": len(self.rows),
            "target": TARGET,
            "target_answered": sum(r["id"] in labels for r in self.rows[:TARGET]),
            "done": sum(rec["status"] == "labeled" for rec in labels.values()),
            "skipped": sum(rec["status"] == "skipped" for rec in labels.values()),
            "next": first_open,
            "seconds": round(sum(rec.get("seconds", 0.0) for rec in labels.values())),
        }

    def file(self, annotator: str, order: int) -> dict[str, Any]:
        if not 1 <= order <= len(self.rows):
            raise ValueError(f"order must be 1 to {len(self.rows)}")
        row = self.rows[order - 1]
        rec = read_labels(self._path(annotator)).get(row["id"])
        # No id, stratum or path: ids can name a repository or a model family.
        return {
            "order": order,
            "code": self.code[row["id"]],
            "spans": [] if rec is None else rec["spans"],
            "status": None if rec is None else rec["status"],
        }

    def save(
        self,
        annotator: str,
        order: int,
        spans: list[dict[str, Any]],
        status: str,
        seconds: float,
    ) -> dict[str, Any]:
        if not 1 <= order <= len(self.rows):
            raise ValueError(f"order must be 1 to {len(self.rows)}")
        row = self.rows[order - 1]
        if status not in ("labeled", "skipped"):
            raise ValueError("status is 'labeled' or 'skipped'")
        n = row["n_lines"]
        clean = []
        for s in spans:
            start, end, label = int(s["start"]), int(s["end"]), str(s["label"])
            if label not in JUDGMENT or not 1 <= start <= end <= n:
                raise ValueError(f"bad span {s!r} for a {n}-line file")
            clean.append({"start": start, "end": end, "label": label})
        rec = {
            "id": row["id"],
            "order": row["order"],
            "annotator": annotator,
            "status": status,
            "spans": sorted(clean, key=lambda d: (d["start"], d["end"], d["label"]))
            if status == "labeled"
            else [],
            "seconds": round(max(0.0, float(seconds)), 1),
            "at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        }
        path = self._path(annotator)
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "ab") as f:
                f.write(orjson.dumps(rec) + b"\n")
                f.flush()
                os.fsync(f.fileno())
        return rec


def kappa(a: list[bool], b: list[bool]) -> float | None:
    """Cohen's kappa for two raters' yes/no calls on the same items (None when undefined)."""
    if not a or len(a) != len(b):
        return None
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else round((po - pe) / (1 - pe), 4)


def agreement(ref: list[Sample], other: list[Sample], n_boot: int = 1000) -> dict[str, Any]:
    """Two annotators on the files both labeled: span-overlap F1 with `ref` as reference, and
    file-level Cohen's kappa for "any slop" and for each label's presence."""
    from slopdet.metrics import evaluate

    by_id = {s.id: s for s in other}
    a = [s for s in ref if s.id in by_id]
    b = [by_id[s.id] for s in a]
    if not a:
        return {"files": 0}
    ev = evaluate(a, b, labels=JUDGMENT, n_boot=n_boot)
    per_label = {}
    for lab in JUDGMENT:
        ya = [any(sp.label == lab for sp in s.spans) for s in a]
        yb = [any(sp.label == lab for sp in s.spans) for s in b]
        per_label[lab] = {
            "span_f1": ev["span"][lab]["f1"],
            "files_ref": sum(ya),
            "files_other": sum(yb),
            "file_kappa": kappa(ya, yb),
        }
    any_a = [bool(s.spans) for s in a]
    any_b = [bool(s.spans) for s in b]
    return {
        "files": len(a),
        "span_macro_f1": ev["span_macro_f1"],
        "span_macro_f1_ci95": ev.get("span_macro_f1_ci95"),  # absent when n_boot=0
        "line_macro_f1": ev["line_macro_f1"],
        "any_slop_kappa": kappa(any_a, any_b),
        "any_slop_files_ref": sum(any_a),
        "any_slop_files_other": sum(any_b),
        "per_label": per_label,
    }
