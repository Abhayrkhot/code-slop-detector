# code-slop-detector

A small (~150M parameter) model that flags slop in Python code, line by line: comments that
restate the code, needless abstraction, checks that cannot fail, broad excepts that hide errors,
tests that test nothing, hand-rolled copies of the standard library, roundabout logic and noisy
logging.

It labels **patterns, not authors**. Detectors that guess whether an AI wrote a file break down on
unfamiliar code ([AICD Bench](https://arxiv.org/abs/2602.02079)); existing slop linters are
rule-based. This project trains a learned model for the judgment-call patterns that rules miss,
and measures it against a rule baseline and a large LLM reviewer.

**Status:** in progress. See [docs/plan.md](docs/plan.md).

- [docs/taxonomy.md](docs/taxonomy.md): the labels and how spans are marked
- [docs/protocol.md](docs/protocol.md): pre-registered data splits, metrics and baselines

## Development

Git is canonical on the build box. Everything runs in the `slopdev` container:

```bash
scripts/dev.sh 'uv run pytest -q'
```
