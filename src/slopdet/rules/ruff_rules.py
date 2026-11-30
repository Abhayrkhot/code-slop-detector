"""Ruff diagnostics mapped onto slop labels (part of baseline B0).

Only rules whose meaning matches a label closely are used. Ruff runs with `--isolated` and a
pinned version, so results are reproducible.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

from slopdet.canon import normalize_newlines, ruff_bin
from slopdet.schema import Span

RUFF_LABELS: dict[str, str] = {
    # dead-code
    "F401": "dead-code",  # unused import
    "F841": "dead-code",  # unused local variable
    "F811": "dead-code",  # redefined while unused
    "ARG001": "dead-code",  # unused function argument
    "ARG005": "dead-code",  # unused lambda argument
    "ERA001": "dead-code",  # commented-out code
    "B018": "dead-code",  # useless expression
    # silent-fallback
    "S110": "silent-fallback",  # try / except / pass
    "S112": "silent-fallback",  # try / except / continue
    # verbose-logic
    "SIM103": "verbose-logic",  # if c: return True else: return False
    "E712": "verbose-logic",  # == True / == False
    "RET504": "verbose-logic",  # assign then return
    "C416": "verbose-logic",  # [x for x in xs]
    "PERF401": "verbose-logic",  # append loop instead of a comprehension
    "SIM118": "verbose-logic",  # key in d.keys()
    "SIM210": "verbose-logic",  # True if c else False
    "SIM211": "verbose-logic",  # False if c else True
    "SIM201": "verbose-logic",  # not a == b
    "SIM202": "verbose-logic",  # not a != b
    "SIM113": "verbose-logic",  # manual counter instead of enumerate
    "FURB148": "verbose-logic",  # enumerate with an unused half
    # reinvented-stdlib
    "SIM110": "reinvented-stdlib",  # loop that reimplements any() / all()
    "PLR1730": "reinvented-stdlib",  # if-statement that reimplements min() / max()
    "FURB129": "reinvented-stdlib",  # for line in f.readlines()
}


def ruff_spans_many(sources: list[str]) -> list[list[Span]]:
    """Run ruff once over many sources and return mapped spans per source."""
    if not sources:
        return []
    with tempfile.TemporaryDirectory(prefix="slopruff-") as d:
        names = [f"f{i:06d}.py" for i in range(len(sources))]
        for name, src in zip(names, sources, strict=True):
            (Path(d) / name).write_text(normalize_newlines(src), encoding="utf-8")
        proc = subprocess.run(
            [
                ruff_bin(),
                "check",
                "--isolated",
                "--preview",
                "--select",
                ",".join(sorted(RUFF_LABELS)),
                "--output-format",
                "json",
                "--exit-zero",
                "--no-cache",
                d,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ruff check failed: {proc.stderr.strip()[:500]}")
        per_file: dict[str, list[Span]] = defaultdict(list)
        for diag in json.loads(proc.stdout or "[]"):
            code = diag.get("code")
            label = RUFF_LABELS.get(code or "")
            if label is None:
                continue
            start = diag["location"]["row"]
            end = max(diag["end_location"]["row"], start)
            per_file[Path(diag["filename"]).name].append(
                Span(start, end, label, source=f"ruff:{code}")
            )
        return [per_file.get(name, []) for name in names]
