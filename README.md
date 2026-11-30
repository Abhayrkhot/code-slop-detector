# code-slop-detector

A small (~150M parameter) model that flags slop in Python code, line by line: comments that
restate the code, needless abstraction, checks that cannot fail, broad excepts that hide errors,
tests that test nothing, hand-rolled copies of the standard library, roundabout logic and noisy
logging.

It labels **patterns, not authors**. Detectors that guess whether an AI wrote a file break down on
unfamiliar code ([AICD Bench](https://arxiv.org/abs/2602.02079)); existing slop linters are
rule-based. This project trains a learned model for the judgment-call patterns that rules miss,
and measures it against a rule baseline and a large LLM reviewer.

**Status:** M0 to M2 done (taxonomy and protocol, a 22.6k-file pre-Copilot human corpus, rule
baseline B0 and the evaluation harness). Next: slop injection with an open-weight teacher (M3).
See [docs/plan.md](docs/plan.md) and [results/README.md](results/README.md).

- [docs/taxonomy.md](docs/taxonomy.md): the labels and how spans are marked
- [docs/protocol.md](docs/protocol.md): pre-registered data splits, metrics and baselines

## Rule baseline

`slopdet check` runs baseline B0 (ruff rules mapped to labels plus AST and comment heuristics)
and prints findings against the file's own line numbers:

```bash
uv run slopdet check path/to/file.py
```

## Development

Git is canonical on the build box. Everything runs in the `slopdev` container:

```bash
scripts/dev.sh 'uv run pytest -q'
```
