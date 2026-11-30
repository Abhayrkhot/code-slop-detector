# Plan

| Milestone | Deliverable | Done when |
|---|---|---|
| M0 (done) | Repo, dev container, CI, taxonomy, pre-registered protocol | CI green; `docs/taxonomy.md` and `docs/protocol.md` committed |
| M1 (done) | Human corpus pipeline | `data/repos.lock.jsonl` committed; corpus built on the box; `results/corpus/stats.json` committed |
| M2 (done) | Rule baseline (B0) and evaluation harness | `slopdet rules` and `slopdet eval` work; unit tests per rule; B0 flag rates on human test split committed |
| M3 | Slop injection with an open-weight teacher on Explorer | ~150k injected samples with exact spans; validation report (parse rate, span sanity, per-label counts) |
| M4 | Real AI code from several model families, labeled by the LLM judge plus rules | test-only families fixed in `protocol.md` before generation; judge agreement check against a second family |
| M5 | Gold set and labeling tool | ~1,500 human-labeled files; inter-annotator agreement measured |
| M6 | Train ModernBERT-base line tagger | per-line multi-label head plus file score; data-mix ablation (injected only, real only, both) |
| M7 | Evaluation, packaging, README | all protocol metrics with CIs; CLI and pre-commit hook; ONNX int8 CPU latency; README generated from `results/` |

## End goal: scan, fix, open pull requests

The detector is step one of a hosted service that scans repositories, rewrites slop into clean
code and opens small pull requests.

| Milestone | Deliverable | Done when |
|---|---|---|
| M8 | Fixer: a small code model that rewrites flagged spans | trained on the reversed M3 pairs (slop -> original human code, conditioned on the label); every fix must parse, keep the repo's tests passing, clear the detector's flag and stay a minimal diff; measured on held-out repos |
| M9 | Pull-request bot | GitHub App hosted on the box: scans on push or on a schedule, opens one focused PR per file or label with an explanation and the checks it passed; runs only on repos that opted in (installed the app), with rate limits |

## Where things run

- Git is canonical on the box (`~/Projects/code-slop-detector`); the Mac copy is an edit mirror
  synced with `~/bin/sx`.
- CPU work (corpus, rules, eval) runs in the `slopdev` container on the box.
- Teacher generation and training run on Explorer GPUs (one GPU per job, 8 h limit), so every
  long job checkpoints and resumes.
