# Data

Only `repos.lock.jsonl` is committed. Everything else here is built on the box and is
reproducible from the lock file.

## repos.lock.jsonl

Two selections. Rows with `"added"` are the 2026-11-30 expansion and are training-only
(`"split": "train"`); see the protocol amendment of that date.

**v1 (450 repos):**

450 permissively licensed Python repos (MIT, Apache-2.0, BSD, ISC), 150 from each star band
(200 to 999, 1,000 to 4,999, 5,000 and up), created before 2019-06-01. Each is pinned to the last
commit on its default branch before 2021-06-01, ahead of GitHub Copilot's technical preview.
Lists, courses, tutorials and notebook collections were filtered out by name and description.
Selection: `scripts/select_repos.py` (GitHub search, seed 0). Licenses are as GitHub reports them
today.

## Built files (box only)

| Path | Contents |
|---|---|
| `raw/<owner>__<repo>.jsonl.gz` | Python files from the pinned tarball, as JSON (`slopdet corpus fetch`); never extracted to disk |
| `corpus/human_{train,val,test}.jsonl` | Canonical (ruff-formatted), filtered, deduplicated files as `Sample` records (`slopdet corpus build`) |

Build filters: Python 3.12 must parse the file; 10 to 400 lines after formatting; no line over
300 characters; no generated-file markers; not mostly data literals; vendored, migration,
`setup.py`/`conf.py` and protobuf files skipped; at most 300 files per repo (600 for training repos). Training files over 400 lines are split
into chunks at top-level statements (`<id>#c<k>`, with `chunk` and `chunk_start` in meta). Near-duplicates
(MinHash, Jaccard 0.8 on 5-token shingles) are removed across the whole corpus, keeping test,
then val, then train copies. Counts and drop reasons: `results/corpus/stats.json`.
