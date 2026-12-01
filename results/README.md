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
a noisy training signal, and agreement with the main judge is a weak target: a model trained on
that judge's labels can score above the judges' agreement with each other (the M6 tagger does)
by learning that one judge's taste, which says little about correctness. The injected spans
(exact by construction) and the human gold set (M5) carry the evaluation; judge-based scores
are reported only as a sanity check.

## M6 tagger (`m6/m6_main.json`)

ModernBERT-base (149M) line tagger, `configs/m6_main.json`: 491,775 training samples cut into
636,036 windows (483M tokens per epoch, injected samples cropped to the windows that hold the
injection), 2 epochs, 29,750 steps, 94 minutes on one H200. Every label's `pos_weight` hit the cap
of 20. The operating threshold was chosen on all 5,476 val files: 0.94, val judgment span macro F1
0.673 (`m6/m6_main_threshold.json`; the training loop's grid stopped at 0.90, see the 2026-12-01
protocol amendment). Test sets were scored once, at that threshold.

| Set | Files | Gold | Tagger span macro F1 (95% CI) | B0 span macro F1 (95% CI) | Tagger flags files | B0 flags files |
|---|---|---|---|---|---|---|
| T-syn | 1,815 | injected spans, 10 labels | **0.702** (0.687-0.715) | 0.349 (0.333-0.365) | 91.9% | 63.1% |
| T-ai-seen | 624 | judge, confidence 3 | **0.348** (0.311-0.380) | 0.233 (0.173-0.287) | 87.2% | 65.2% |
| T-ai-unseen | 708 | judge, confidence 3 | **0.383** (0.329-0.428) | 0.192 (0.151-0.233) | 89.7% | 64.7% |
| T-human | 2,112 | judge, confidence 3 | **0.332** (0.295-0.360) | 0.166 (0.141-0.192) | 54.7% | 36.3% |

On T-syn the 8 judgment labels alone score 0.771 (B0 0.346), with macro recall 0.941 (B0 0.377).
The judge flags 57.9% of T-human files and 84.5% of generated test files.

T-syn per label (gold = injected spans only):

| Label | Precision | Recall | F1 | B0 F1 | Gold spans |
|---|---|---|---|---|---|
| restating-comment | 0.414 | 0.995 | 0.584 | 0.190 | 1,477 |
| needless-abstraction | 0.566 | 0.963 | 0.713 | 0.433 | 245 |
| defensive-redundancy | 0.938 | 0.926 | 0.932 | 0.028 | 542 |
| silent-fallback | 0.438 | 0.946 | 0.599 | 0.572 | 242 |
| hollow-test | 0.612 | 0.952 | 0.745 | 0.361 | 146 |
| reinvented-stdlib | 0.863 | 0.936 | 0.898 | 0.493 | 141 |
| verbose-logic | 0.698 | 0.812 | 0.751 | 0.238 | 602 |
| log-noise | 0.895 | 0.996 | 0.943 | 0.455 | 1,878 |
| dead-code | 0.130 | 0.990 | 0.230 | 0.143 | 195 |
| placeholder | 0.451 | 0.993 | 0.621 | 0.576 | 294 |

Real code against the judge, span F1 per label (tagger / B0, gold spans in brackets):

| Label | T-ai-seen | T-ai-unseen | T-human |
|---|---|---|---|
| restating-comment | 0.697 / 0.198 [2,407] | 0.685 / 0.198 [2,520] | 0.460 / 0.148 [2,729] |
| needless-abstraction | 0.449 / 0.171 [79] | 0.317 / 0.129 [91] | 0.342 / 0.086 [280] |
| defensive-redundancy | 0.000 / 0.000 [21] | 0.178 / 0.085 [33] | 0.017 / 0.019 [90] |
| silent-fallback | 0.712 / 0.619 [111] | 0.693 / 0.713 [135] | 0.707 / 0.645 [266] |
| hollow-test | 0.400 / 0.346 [47] | 0.418 / 0.182 [61] | 0.446 / 0.274 [111] |
| reinvented-stdlib | 0.000 / 0.143 [7] | 0.000 / 0.000 [3] | 0.000 / 0.000 [19] |
| verbose-logic | 0.102 / 0.233 [63] | 0.263 / 0.178 [39] | 0.232 / 0.085 [227] |
| log-noise | 0.423 / 0.155 [117] | 0.511 / 0.051 [143] | 0.456 / 0.067 [235] |

**What this means.**

- **Injected slop is found almost every time.** Recall is 0.81 to 1.00 per label. T-syn precision
  is a lower bound: gold holds only the injected spans, while the tagger also flags slop that was
  already in the human file (it marks 6.7% of lines against 4.2% injected). Dead-code precision
  (0.13) is mostly this effect, since its training labels are 1.1M rule spans on human code.
- **On real code the tagger agrees with gpt-oss-120b better than Qwen3-Coder does** (0.33 to 0.38
  against 0.20). It has learned that judge's taste, so this is imitation, not proof of
  correctness. Test-only generator families (0.383) score no lower than training families
  (0.348), so there is no sign of overfitting to the generators.
- **Strong on real code:** restating-comment, silent-fallback, log-noise, and hollow-test, plus
  needless-abstraction on AI code. **Weak:** defensive-redundancy and verbose-logic (the judges
  themselves agree at 0.06 and 0.10 on these), and reinvented-stdlib has too few judge spans (3 to
  19 per set) to say anything.
- **On pre-Copilot human code** the tagger flags 54.7% of files, fewer than the judge (57.9%), but
  only 1.8% of lines. Whether those lines are real slop needs the M5 gold set, which is also what a
  git hook's false-alarm rate depends on.

### Data-mix ablation (`m6/m6_inj_only*.json`, `m6/m6_real_only*.json`)

Same model, schedule, val set and threshold procedure as the main run; only the training origins
change (`configs/m6_inj_only.json`, `configs/m6_real_only.json`). Injected only: 365,017 files,
306M tokens per epoch, 59 minutes. Real only (human plus generated, judge and rule labels):
126,758 files, 177M tokens per epoch, 37 minutes. Span macro F1 (95% CI):

| Training data | Threshold | Val | T-syn | T-ai-seen | T-ai-unseen | T-human | Flags T-human files |
|---|---|---|---|---|---|---|---|
| Both (main run) | 0.94 | **0.673** | 0.702 (0.687-0.715) | 0.348 (0.311-0.380) | 0.383 (0.329-0.428) | 0.332 (0.295-0.360) | 54.7% |
| Injected only | 0.99 | 0.570 | **0.768** (0.755-0.780) | 0.254 (0.218-0.287) | 0.244 (0.199-0.285) | 0.193 (0.173-0.215) | 29.6% |
| Real only | 0.85 | 0.513 | 0.386 (0.370-0.399) | **0.392** (0.332-0.448) | **0.385** (0.328-0.428) | **0.378** (0.333-0.411) | 69.3% |
| B0 (rules) | | | 0.349 | 0.233 | 0.192 | 0.166 | 36.3% |

**What this means.** Each data source mostly teaches its own test. Injected-only training is best
on injected slop but barely beats the rules on real code. Real-only training matches the judge
best but finds injected slop little better than the rules (judgment macro recall 0.49 against
0.94 for the main run; hollow-test recall 0.06), and it flags 69% of pre-Copilot human files,
more than the judge does (57.9%). The mix is the only run that does well on both: it gives up
0.07 on T-syn to injected-only, and on real code its intervals overlap real-only's. Val, which
holds both kinds of labels, also picks the mix, so the main run stays the model.

## Serving (`serve/check.json`)

`slopdet serve` runs the M6 checkpoint (`slopdet export`, threshold 0.94) on CPU in fp32 on the
build box: Intel i7-12700H, AVX2 without AVX-512 or AMX, docker `--cpus 8`, 6 torch threads.
`scripts/serve_check.py` measures it through the HTTP API.

**Same predictions as the offline run.** On 300 random T-syn files (46,739 lines), 286 files get
exactly the spans of the GPU (bf16) test predictions, 1,603 of about 1,615 spans are shared, and
span macro F1 is 0.676 served against 0.677 offline on those files. The rest are probabilities
near the threshold that land on the other side under a different precision.

**Latency per request** (15 held-out human files per row, timed at the client, ruff
canonicalization and HTTP included):

| File length | Median lines | Whole file, median (max) | 3 changed lines, median (max) |
|---|---|---|---|
| 1-100 | 68 | 0.52 s (0.77) | 0.48 s (0.87) |
| 101-200 | 140 | 1.81 s (2.64) | 0.99 s (1.15) |
| 201-300 | 232 | 2.76 s (3.85) | 0.86 s (1.22) |
| 301+ | 340 | 3.81 s (5.86) | 1.02 s (1.23) |

The pre-commit hook sends the changed lines, and the service then runs only the token windows
(up to 1,024 tokens) that hold them, so an edit costs about one window whatever the file length.
The model's forward pass is nearly all of the time (about 1,100 tokens/s; ruff and tokenization
take under 10 ms). Twelve threads were slower than six on this CPU, and int8 dynamic quantization
gave only 1.2 to 1.8x while changing predictions, so neither is used. Scanning whole repositories
runs at about 84 lines/s on this CPU, so bulk scans (M9) belong on a GPU.

A full commit through the installed hook (one 20-line file) took 0.22 s; from a Mac over
Tailscale with the system Python 3.9, 0.46 s.
