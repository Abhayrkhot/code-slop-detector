"""Pick the human-corpus repos and pin each to its last commit before the cutoff.

Runs where the GitHub CLI is logged in (the Mac). Writes data/repos.lock.jsonl, which is
committed; everything downstream reads only the lock file, so search-result drift does not
change the corpus.

    python scripts/select_repos.py --per-band 150
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

CUTOFF = "2021-06-01T00:00:00Z"  # before GitHub Copilot's technical preview (2021-06-29)
CREATED_BEFORE = "2019-06-01"  # at least two years of history before the cutoff
OLDEST_COMMIT = "2016-01-01"  # the pinned commit must be recent enough to be Python 3 code
LICENSES = ("mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc")
BANDS = {"200-1k": "200..999", "1k-5k": "1000..4999", "5k+": ">=5000", "large": ">=500"}
# The "large" band adds a repository-size filter (KB, includes non-Python files) to favor big codebases.
BAND_EXTRA = {"large": " size:>=20000"}
MAX_SIZE_KB = 300_000
# Repos that are mostly lists, courses or notebooks rather than maintained code.
SKIP = re.compile(
    r"awesome|tutorial|course|interview|leetcode|cheat.?sheet|exercise|homework|100.?days|"
    r"\bbook\b|notebook|\blearn|resources|paper.?list|\bpapers\b|curated|roadmap|algorithms?\b|"
    r"examples?\b|demo\b|snippets|dotfiles|lecture|bootcamp|\bguide\b",
    re.IGNORECASE,
)


def gh(path: str, **fields: str) -> dict | list:
    args = ["gh", "api", "-X", "GET", path]
    for k, v in fields.items():
        args += ["-f", f"{k}={v}"]
    for attempt in range(5):
        p = subprocess.run(args, capture_output=True, text=True)
        if p.returncode == 0:
            return json.loads(p.stdout)
        if "rate limit" in p.stderr.lower() or "403" in p.stderr:
            time.sleep(30 * (attempt + 1))
            continue
        raise RuntimeError(f"gh api {path} failed: {p.stderr.strip()}")
    raise RuntimeError(f"gh api {path}: rate limited")


def search(band: str, lic: str, pages: int) -> list[dict]:
    q = (
        f"language:python stars:{BANDS[band]} created:<{CREATED_BEFORE} license:{lic} fork:false"
        f"{BAND_EXTRA.get(band, '')}"
    )
    out: list[dict] = []
    for page in range(1, pages + 1):
        res = gh("search/repositories", q=q, sort="stars", per_page="100", page=str(page))
        assert isinstance(res, dict)
        items = res.get("items", [])
        out += items
        time.sleep(2.2)  # search API: 30 requests per minute
        if len(items) < 100:
            break
    return out


def keep(item: dict) -> bool:
    text = f"{item['name']} {item.get('description') or ''}"
    return (
        not item["fork"]
        and item["size"] <= MAX_SIZE_KB
        and (item.get("language") or "").lower() == "python"
        and not SKIP.search(text)
    )


def pin(full_name: str, branch: str) -> tuple[str, str] | None:
    res = gh(f"repos/{full_name}/commits", sha=branch, until=CUTOFF, per_page="1")
    if not isinstance(res, list) or not res:
        return None
    c = res[0]
    return c["sha"], c["commit"]["committer"]["date"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-band", type=int, default=150)
    ap.add_argument("--pages", type=int, default=4, help="search pages per (band, license)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/repos.lock.jsonl")
    ap.add_argument("--bands", default="200-1k,1k-5k,5k+", help="comma-separated band names")
    ap.add_argument(
        "--append",
        default="",
        help="tag (e.g. a date): add new train-only repos to the existing lock instead of rewriting it",
    )
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows: list[dict] = []
    out = Path(args.out)
    existing = (
        [json.loads(ln) for ln in out.read_text().splitlines() if ln.strip()] if args.append else []
    )
    taken = {r["repo"].lower() for r in existing}
    for band in args.bands.split(","):
        cands: dict[str, dict] = {}
        for lic in LICENSES:
            for it in search(band, lic, args.pages):
                if keep(it) and it["full_name"].lower() not in taken:
                    cands[it["full_name"]] = it
        names = sorted(cands)
        rng.shuffle(names)
        print(f"{band}: {len(names)} candidates", file=sys.stderr)
        picked = 0
        for name in names:
            if picked >= args.per_band:
                break
            it = cands[name]
            pinned = pin(name, it["default_branch"])
            if pinned is None or pinned[1] < OLDEST_COMMIT:
                continue
            sha, date = pinned
            taken.add(name.lower())
            extra = {"split": "train", "added": args.append} if args.append else {}
            rows.append(
                {
                    **extra,
                    "repo": name,
                    "license": it["license"]["spdx_id"],
                    "stars": it["stargazers_count"],
                    "band": band,
                    "created_at": it["created_at"],
                    "branch": it["default_branch"],
                    "sha": sha,
                    "commit_date": date,
                }
            )
            picked += 1
        print(f"{band}: pinned {picked}", file=sys.stderr)

    rows = existing + rows
    rows.sort(key=lambda r: r["repo"].lower())
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    print(f"wrote {len(rows)} repos to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
