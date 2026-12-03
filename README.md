# code-slop-detector

A small (~150M parameter) model that flags slop in Python code, line by line: comments that
restate the code, needless abstraction, checks that cannot fail, broad excepts that hide errors,
tests that test nothing, hand-rolled copies of the standard library, roundabout logic and noisy
logging.

It labels **patterns, not authors**. Detectors that guess whether an AI wrote a file break down on
unfamiliar code ([AICD Bench](https://arxiv.org/abs/2602.02079)); existing slop linters are
rule-based. This project trains a learned model for the judgment-call patterns that rules miss,
and measures it against a rule baseline and a large LLM reviewer.

**Status:** M0 to M4 and the main M6 run are done: taxonomy and protocol, a pre-Copilot human
corpus, rule baseline B0, slop injected by an open-weight teacher, real AI code labeled by an
open-weight judge, and a ModernBERT-base tagger trained on 491,775 files. On held-out injected
slop it scores 0.70 span macro F1 against B0's 0.35, with 0.94 macro recall on the judgment
labels; on real AI code from model families it never saw it agrees with the judge at 0.38
(B0 0.19). Training on both injected and real code beats either source alone on val (data-mix
ablation in [results/README.md](results/README.md)). It runs as a service on the build box with
a git pre-commit hook (below). The human-labeled gold set (M5) has its list drawn and a
labeling tool running, ready for annotators ([docs/labeling.md](docs/labeling.md)).
See [docs/plan.md](docs/plan.md) and [results/README.md](results/README.md).

- [docs/taxonomy.md](docs/taxonomy.md): the labels and how spans are marked
- [docs/protocol.md](docs/protocol.md): pre-registered data splits, metrics and baselines
- [docs/labeling.md](docs/labeling.md): how the gold set is labeled (`slopdet label`)

## Rule baseline

`slopdet check` runs baseline B0 (ruff rules mapped to labels plus AST and comment heuristics)
and prints findings against the file's own line numbers:

```bash
uv run slopdet check path/to/file.py
```

## Checking commits

The trained tagger runs as a small service on the build box. A git pre-commit hook sends it the
staged Python files and prints the spans that touch the lines you changed. A real commit:

```text
slopdet: 5 possible slop span(s) in the staged changes (m6_main, threshold 0.94)
  config.py:8  restating-comment  0.99  # Check if the path is not None
  config.py:11  restating-comment  1.00  # Open the file and load the JSON
  config.py:13  log-noise  1.00  logger.info(f"🚀 Loading config from {path}...")
  config.py:15  log-noise  1.00  logger.info("✅ Config loaded successfully!")
  config.py:18-19  silent-fallback  0.97  # Return an empty dict if anything goes wrong
slopdet: warning only; `git config slopdet.block true` makes it block.
```

Set up on the box:

```bash
uv run slopdet export runs/m6_main/best.pt models/m6_main --threshold-file runs/m6_main/threshold.json
scripts/serve.sh                              # build the image, start it (restarts on boot)
scripts/install-hook.sh ~/Projects/some-repo  # rerun to update; --uninstall removes it
uv run slopdet scan path/to/file_or_dir       # scan files or a whole tree
```

- **Where it listens:** localhost and the box's Tailscale address. On another machine in the
  tailnet, install the hook the same way and run
  `git config --global slopdet.url http://<box-tailnet-ip>:8765`.
- **The hook** is one standard-library Python file ([src/slopdet/client.py](src/slopdet/client.py),
  Python 3.9+). It warns by default. `git config slopdet.block true` makes findings fail the
  commit, `slopdet.scope file` reports whole staged files, and `SLOPDET_SKIP=1` skips one commit.
  If the service is down it prints one line and lets the commit through. A pre-commit hook that
  was already there is kept as `pre-commit.local` and runs first.
- **Speed** (CPU, fp32, 6 threads on an i7-12700H): the hook asks only for the model windows that
  hold changed lines, so an edited file costs about 0.5 to 1.2 s whatever its length; tagging a
  whole 340-line file takes about 3.8 s. The served model matches the offline test predictions
  (span macro F1 0.676 against 0.677 on 300 test files). See
  [results/README.md](results/README.md#serving-servecheckjson).
- **Not known yet:** how often it flags clean code. On pre-Copilot human files it marks 1.8% of
  lines; whether those lines are slop needs the M5 gold set, which is why it only warns.

## Development

Git is canonical on the build box. Everything runs in the `slopdev` container:

```bash
scripts/dev.sh 'uv run pytest -q'
```
