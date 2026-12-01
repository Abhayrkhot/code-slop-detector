#!/usr/bin/env bash
#SBATCH --job-name=slop-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/slop/logs/%x-%j.out
# Train or predict with the line tagger inside the vLLM image plus the slop venv (slurm/setup.sbatch).
#   sbatch slurm/train.sbatch train configs/<name>.json
#   sbatch slurm/train.sbatch predict <ckpt> <samples.jsonl> <out.jsonl>
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
export TOKENIZERS_PARALLELISM=true  # batch tokenization; this job never forks
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "git $SLOP_GIT_SHA  job $SLURM_JOB_ID  node $(hostname -s)"
in_venv python3 -m slopdet.cli "$@"
