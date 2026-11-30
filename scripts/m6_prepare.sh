#!/usr/bin/env bash
# Build the M6 training and validation files on the box, after the judge responses are pulled to
# data/real/judge_all_responses.jsonl.   scripts/dev.sh 'scripts/m6_prepare.sh'
set -euo pipefail
J=data/real/judge_all_responses.jsonl
mkdir -p data/real/judged data/train results/train
for split in train val test; do
  # Keep confidence-2 spans (score 0.67): the trainer leaves them out of the loss.
  uv run slopdet real apply-judge "data/corpus/human_${split}.jsonl" "$J" "data/real/judged/human_${split}.jsonl" --min-confidence 2
  uv run slopdet real apply-judge "data/real/generated_${split}.jsonl" "$J" "data/real/judged/generated_${split}.jsonl" --min-confidence 2
done
for split in train val; do
  uv run slopdet assemble \
    --injected "data/injected/injected_${split}.jsonl" \
    --human-judged "data/real/judged/human_${split}.jsonl" \
    --others "data/real/judged/generated_${split}.jsonl" \
    --others "data/real/judged/human_${split}.jsonl" \
    --out "data/train/${split}.jsonl" --stats "results/train/assemble_${split}.json"
done
# Validation gold keeps only certain spans: thresholds are chosen against clear-cut labels.
uv run python - <<'PY'
from slopdet.schema import Sample, read_jsonl, write_jsonl
rows = [Sample(s.id, s.code, [sp for sp in s.spans if sp.score >= 1 - 1e-6], s.split, s.origin, s.meta)
        for s in read_jsonl("data/train/val.jsonl")]
print("val samples", write_jsonl("data/train/val_certain.jsonl", rows))
PY
