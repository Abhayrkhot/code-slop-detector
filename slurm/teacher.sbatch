#!/usr/bin/env bash
#SBATCH --job-name=slop-teacher
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/slop/logs/%x-%j.out
# Teacher generation for one shard. Submit from a synced code dir (sxe sync):
#   [SLOP_TEACHER=<hf model>] sbatch slurm/teacher.sbatch <requests.jsonl.gz> <out.jsonl> [shard num_shards]
# Resubmitting with the same arguments resumes where a killed job stopped.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "git $SLOP_GIT_SHA  job $SLURM_JOB_ID  node $(hostname -s)"
MODEL=${SLOP_TEACHER:-Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8}
EXTRA=()
case "$MODEL" in mistralai/*) EXTRA=(--tokenizer-mode mistral --config-format mistral --load-format mistral) ;; esac
in_image python3 scripts/run_teacher.py --requests "$1" --out "$2" --model "$MODEL" \
  --shard "${3:-0}" --num-shards "${4:-1}" ${SLOP_MAX_LEN:+--max-model-len "$SLOP_MAX_LEN"} "${EXTRA[@]}"
