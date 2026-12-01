#!/usr/bin/env python3
"""slopdet client: scan files through the slopdet service, and its git pre-commit hook.

Standard library only (Python 3.9+), so scripts/install-hook.sh can copy this one file into a
repository's .git/hooks/pre-commit. As a hook it sends the staged Python files to the service and
reports only spans that touch lines changed in the commit. It warns by default, and a service
that cannot be reached never blocks a commit.

    python3 client.py scan PATH...   scan files or directories (also `slopdet scan`)
    python3 client.py                run as the pre-commit hook

Settings, environment first, then git config (`git config [--global] slopdet.url ...`):
    SLOPDET_URL    slopdet.url    service address, default http://127.0.0.1:8765
    SLOPDET_BLOCK  slopdet.block  "true" makes findings fail the commit
    SLOPDET_SCOPE  slopdet.scope  "changed" (default) or "file" to report whole staged files
    SLOPDET_SKIP=1                skip the check for one commit (or git commit --no-verify)
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

MARKER = "slopdet pre-commit hook"  # the installer recognizes its own hook by this line
DEFAULT_URL = "http://127.0.0.1:8765"
BATCH = 32
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "build", "dist", ".tox"}
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.M)


def setting(name: str, default: str) -> str:
    env = os.environ.get(f"SLOPDET_{name.upper()}")
    if env is not None:
        return env
    try:
        proc = subprocess.run(
            ["git", "config", "--get", f"slopdet.{name}"], capture_output=True, text=True
        )
    except OSError:
        return default
    return proc.stdout.strip() or default


def truthy(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


def _request(url: str, path: str, payload: dict | None, timeout: float) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def health(url: str, timeout: float = 2.0) -> dict:
    return _request(url, "/health", None, timeout)


def scan(
    url: str,
    files: list[tuple[str, str]],
    lines: list[set[int]] | None = None,
    timeout: float = 300.0,
) -> list[dict]:
    """Results for (path, code) pairs, in order, sent in batches. `lines`, one set per file,
    limits tagging to the model windows that hold those lines."""
    out: list[dict] = []
    for i in range(0, len(files), BATCH):
        chunk = []
        for k, (p, c) in enumerate(files[i : i + BATCH]):
            item: dict = {"path": p, "code": c}
            if lines is not None:
                item["lines"] = sorted(lines[i + k])
            chunk.append(item)
        out.extend(_request(url, "/scan", {"files": chunk}, timeout)["files"])
    return out


def changed_lines(diff: str) -> set[int]:
    """New-side line numbers added or changed, from a unified diff made with -U0."""
    lines: set[int] = set()
    for m in _HUNK.finditer(diff):
        start = int(m.group(1))
        count = 1 if m.group(2) is None else int(m.group(2))
        lines.update(range(start, start + count))
    return lines


def finding(path: str, span: dict, code_lines: list[str]) -> str:
    loc = f"{path}:{span['start']}"
    if span["end"] != span["start"]:
        loc += f"-{span['end']}"
    text = code_lines[span["start"] - 1].strip() if 0 < span["start"] <= len(code_lines) else ""
    if len(text) > 60:
        text = text[:57] + "..."
    return f"  {loc}  {span['label']}  {span['score']:.2f}  {text}"


def _git(*args: str) -> str:
    out = subprocess.run(["git", *args], capture_output=True, check=True).stdout
    return out.decode("utf-8", "replace")


def _local_hook() -> int:
    """Run a pre-commit hook the installer moved aside, so installing never disables one."""
    path = Path(_git("rev-parse", "--git-path", "hooks/pre-commit.local").strip())
    if path.is_file() and os.access(path, os.X_OK):
        return subprocess.run([str(path)]).returncode
    return 0


def hook() -> int:
    if truthy(os.environ.get("SLOPDET_SKIP", "")):
        return 0
    rc = _local_hook()
    if rc:
        return rc
    names = [
        p
        for p in _git(
            "diff", "--cached", "--name-only", "--diff-filter=AMRC", "-z", "--", "*.py"
        ).split("\0")
        if p
    ]
    if not names:
        return 0
    url = setting("url", DEFAULT_URL)
    try:
        info = health(url)
    except (OSError, ValueError) as e:
        print(f"slopdet: service at {url} unreachable, check skipped ({e})", file=sys.stderr)
        return 0
    whole = setting("scope", "changed") == "file"
    changed: dict[str, set[int]] = {}
    if not whole:
        for p in names:
            diff = _git("diff", "--cached", "-U0", "--no-color", "--no-ext-diff", "--", p)
            changed[p] = changed_lines(diff)
        names = [p for p in names if changed[p]]  # files with deletions only have nothing to tag
        if not names:
            return 0
    files = [(p, _git("show", f":{p}")) for p in names]
    try:
        results = scan(url, files, None if whole else [changed[p] for p in names])
    except (OSError, ValueError, KeyError) as e:
        print(f"slopdet: scan failed, check skipped ({e})", file=sys.stderr)
        return 0
    found = []
    for (path, code), res in zip(files, results):
        lines = code.splitlines()
        for s in res.get("spans", []):
            if whole or any(ln in changed[path] for ln in range(s["start"], s["end"] + 1)):
                found.append(finding(path, s, lines))
    if not found:
        return 0
    where = "staged files" if whole else "staged changes"
    print(
        f"slopdet: {len(found)} possible slop span(s) in the {where} "
        f"({info.get('model')}, threshold {info.get('threshold')})",
        file=sys.stderr,
    )
    for line in found:
        print(line, file=sys.stderr)
    if truthy(setting("block", "false")):
        print(
            "slopdet: commit blocked (slopdet.block). Fix, or commit with SLOPDET_SKIP=1.",
            file=sys.stderr,
        )
        return 1
    print("slopdet: warning only; `git config slopdet.block true` makes it block.", file=sys.stderr)
    return 0


def python_files(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out.extend(f for f in sorted(p.rglob("*.py")) if not SKIP_DIRS.intersection(f.parts))
        elif p.suffix == ".py":
            out.append(p)
    return out


def scan_paths(paths: list[str], url: str | None = None) -> int:
    url = url or setting("url", DEFAULT_URL)
    files = [(str(p), p.read_text(encoding="utf-8", errors="replace")) for p in python_files(paths)]
    if not files:
        print("slopdet: no Python files", file=sys.stderr)
        return 0
    info = health(url)
    counts: dict[str, int] = {}
    unparsed = 0
    for (path, code), res in zip(files, scan(url, files)):
        if "error" in res:
            unparsed += 1
            print(f"{path}: {res['error']}", file=sys.stderr)
            continue
        lines = code.splitlines()
        for s in res["spans"]:
            print(finding(path, s, lines).strip())
            counts[s["label"]] = counts.get(s["label"], 0) + 1
    total = sum(counts.values())
    by_label = ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
    print(
        f"slopdet: {total} span(s) in {len(files)} file(s)"
        + (f" ({by_label})" if by_label else "")
        + (f", {unparsed} unparsed" if unparsed else "")
        + f"; {info.get('model')}, threshold {info.get('threshold')}",
        file=sys.stderr,
    )
    return 1 if total else 0


def main(argv: list[str]) -> int:
    if len(argv) > 1 and argv[1] == "scan":
        return scan_paths(argv[2:])
    if len(argv) > 1:
        print(__doc__, file=sys.stderr)
        return 2
    return hook()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
