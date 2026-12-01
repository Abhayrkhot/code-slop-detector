# Results

Hand-maintained until M7, when this file and the README tables are generated from the JSON here.

## Human corpus (`corpus/stats.json`)

1,450 pinned repos (450 v1 + 1,000 training-only additions), all from commits before 2021-06-01;
1,408 have usable files after filtering. Training files over 400 lines are split into
chunks at top-level statements (30,645 chunks); training repos keep up to 600 files.

| Split | Repos | Files | Lines |
|---|---|---|---|
| train | 1,307 | 107,980 | 16,724,737 |
| val | 51 | 2,427 | 257,667 |
| test | 50 | 2,130 | 291,836 |

v1 (before the 2026-11-30b amendment) had 18,038 training files and 2.09M training lines. The
expansion leaves val and test byte-identical (SHA-256 checked) and keeps every v1 training file.

## B0 on pre-Copilot human code (`b0/human_*_flags.json`)

Share of files where B0 (ruff rules mapped to labels plus this repo's AST and comment heuristics)
flags at least one judgment label: **36.7% test**, 28.2% val, 34.7% train
(expanded training corpus).

Test split, per label:

| Label | Spans | Per 1k lines | Files flagged |
|---|---|---|---|
| verbose-logic | 596 | 2.04 | 17.0% |
| restating-comment | 562 | 1.93 | 13.1% |
| silent-fallback | 247 | 0.85 | 6.3% |
| hollow-test | 250 | 0.86 | 4.6% |
| needless-abstraction | 46 | 0.16 | 1.7% |
| log-noise | 34 | 0.12 | 1.0% |
| reinvented-stdlib | 28 | 0.10 | 0.9% |
| defensive-redundancy | 16 | 0.06 | 0.5% |
| dead-code (mechanical) | 1,870 | 6.41 | 33.3% |
| placeholder (mechanical) | 379 | 1.30 | 10.7% |
| hallucinated-import (mechanical) | 0 | 0.00 | 0.0% |

**What this does and does not show.** Most of these flags are literal matches of the taxonomy
(assign-then-return, docstrings that repeat the function name, broad excepts that pass), so
pre-2021 human code is not slop-free by these definitions. The flag rate is therefore an upper
bound on B0's false-positive rate, not a measurement of it; precision needs the gold set (M5).
The same caution applies to the protocol's "clean-file flag rate" on T-human: it will be reported
next to the gold-set human label rate, not as a pure false-positive rate.

Spot-checking flags on the test split found six B0 false-positive patterns, now fixed with
regression tests: interface methods counted as pass-through wrappers, `if xs:` loop guards that
are really None checks, the word "placeholder" inside test data, one-word section comments,
benchmark functions and assertion helpers counted as hollow tests, and Python 2 or Windows-only
imports counted as hallucinated.

## Judge agreement (`real/judge_agreement.json`)

The main judge (gpt-oss-120b) and the second judge (Qwen3-Coder-30B-A3B) labeled the same 1,000
files (975 generated, 6 human; 981 parsed by both). Treating the main judge as reference:

| Cut-off | Judgment span macro F1 (95% CI) | All-label span macro F1 | File flag agreement |
|---|---|---|---|
| confidence 3 | 0.198 (0.176-0.218) | 0.216 | 90.2% |
| confidence 2+ | 0.226 (0.205-0.244) | 0.237 | 93.1% |

Per label at confidence 3: placeholder 0.49, silent-fallback 0.43, restating-comment 0.32,
log-noise 0.32, needless-abstraction 0.19, hollow-test 0.17, verbose-logic 0.10, dead-code 0.09,
defensive-redundancy 0.06, reinvented-stdlib 0.00.

**What this means.** The two judges agree that nearly every generated file has some slop (91% and
96% of files flagged) but rarely agree on which lines and which label. Judge labels are therefore
a noisy training signal, and agreement with the judge is a weak target: a model cannot be scored
much above the judges' agreement with each other. The injected spans (exact by construction) and
the human gold set (M5) carry the evaluation; judge-based scores are reported only as a sanity
check.
