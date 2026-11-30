#!/usr/bin/env bash
#SBATCH --job-name=slop-setup
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/%u/slop/logs/%x-%j.out
# CPU node, once per requirements change: a venv on top of the vLLM image with this package's
# runtime dependencies, so training and prediction jobs can import slopdet.
#   cd /scratch/$USER/slop/code/<sha> && sbatch slurm/setup.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
apptainer exec --bind "/scratch/$USER" "$SLOP_SIF" bash -c '
  set -e
  [ -d "$SLOP_VENV" ] || python3 -m venv --system-site-packages "$SLOP_VENV"
  source "$SLOP_VENV/bin/activate"
  pip freeze | grep -v " @ " > /tmp/slop-base.txt
  pip install -q -c /tmp/slop-base.txt -r slurm/requirements.txt
  pip freeze > "$SLOP_ROOT/logs/pip-freeze.txt"
  PYTHONPATH=$PWD/src python3 -c "import torch, transformers, orjson, typer, ruff, slopdet.cli, slopdet.tagger.train; print(\"torch\", torch.__version__, \"transformers\", transformers.__version__)"
  python3 - <<PY
from huggingface_hub import snapshot_download
print(snapshot_download("answerdotai/ModernBERT-base"))
PY
'
