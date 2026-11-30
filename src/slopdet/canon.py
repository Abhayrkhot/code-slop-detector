"""Canonical form: every source is formatted with ruff before labeling, training and inference.

See docs/protocol.md ("Canonical form"). Formatting runs `ruff format --isolated`, so config
files next to the code are ignored and results do not depend on where the code came from.
"""

from __future__ import annotations

import difflib
import os
import re
import subprocess
import tempfile
from pathlib import Path

from ruff.__main__ import find_ruff_bin

LINE_LENGTH = 88
TARGET = "py312"
_FMT_ARGS = ["--isolated", f"--line-length={LINE_LENGTH}", f"--target-version={TARGET}"]
_FAILED = re.compile(r"Failed to (?:format|parse) (\S+?\.py)")


def ruff_bin() -> str:
    return os.fsdecode(find_ruff_bin())


def normalize_newlines(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text if text.endswith("\n") else text + "\n"


def format_sources(texts: list[str]) -> list[str | None]:
    """Format many sources with one ruff call. Returns None for sources ruff cannot format."""
    if not texts:
        return []
    with tempfile.TemporaryDirectory(prefix="slopfmt-") as d:
        paths = [Path(d) / f"f{i:06d}.py" for i in range(len(texts))]
        for p, t in zip(paths, texts, strict=True):
            p.write_text(normalize_newlines(t), encoding="utf-8")
        proc = subprocess.run(
            [ruff_bin(), "format", *_FMT_ARGS, d],
            capture_output=True,
            text=True,
            check=False,
        )
        failed = {Path(m).name for m in _FAILED.findall(proc.stderr)}
        if proc.returncode not in (0, 2) and not failed:
            raise RuntimeError(f"ruff format failed: {proc.stderr.strip()[:500]}")
        out: list[str | None] = []
        for p in paths:
            out.append(None if p.name in failed else p.read_text(encoding="utf-8"))
        return out


def format_source(text: str) -> str | None:
    return format_sources([text])[0]


def line_map(original: str, formatted: str) -> dict[int, int]:
    """Map 1-based formatted line numbers to the closest original line numbers.

    Lines that are equal after stripping whitespace map exactly; lines inside a changed block map
    proportionally onto the original block, so a prediction on a reflowed statement still points
    at that statement in the user's file.
    """
    a = [ln.strip() for ln in original.splitlines()]
    b = [ln.strip() for ln in formatted.splitlines()]
    out: dict[int, int] = {}
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(j2 - j1):
                out[j1 + k + 1] = i1 + k + 1
        elif j2 > j1:
            span_a = max(i2 - i1, 1)
            for k in range(j2 - j1):
                out[j1 + k + 1] = min(i1 + (k * span_a) // (j2 - j1), max(len(a) - 1, 0)) + 1
    return out
