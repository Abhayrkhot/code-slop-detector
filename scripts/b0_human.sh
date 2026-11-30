#!/usr/bin/env bash
# Baseline B0 on the human corpus: predictions (box only) and flag rates (committed).
#   scripts/dev.sh 'scripts/b0_human.sh test'
set -euo pipefail
split=${1:-test}
mkdir -p data/preds results/b0
uv run slopdet rules "data/corpus/human_${split}.jsonl" "data/preds/b0_human_${split}.jsonl" --workers "${WORKERS:-8}"
uv run slopdet flags "data/preds/b0_human_${split}.jsonl" --out "results/b0/human_${split}_flags.json"
