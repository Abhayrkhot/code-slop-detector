# Sourced by every Explorer job: paths, caches and `in_image` (run a command in the vLLM image).
# The scratch copy of the code is a `git archive` of one commit with GIT_SHA next to it.
export SLOP_ROOT=${SLOP_ROOT:-/scratch/$USER/slop}
export SLOP_SIF=${SLOP_SIF:-/scratch/$USER/icp/vllm.sif}   # vllm/vllm-openai v0.34.0 (CUDA 13)
export SLOP_VENV=$SLOP_ROOT/venv
export HF_HOME=$SLOP_ROOT/hf HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME=$SLOP_ROOT/cache TRITON_CACHE_DIR=$SLOP_ROOT/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$SLOP_ROOT/cache/inductor VLLM_CACHE_ROOT=$SLOP_ROOT/cache/vllm
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1  # ~/.local has an old torch
export TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false
export no_proxy=localhost,127.0.0.1${no_proxy:+,$no_proxy} NO_PROXY=localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}
export SLOP_GIT_SHA=${SLOP_GIT_SHA:-$(cat "${SLURM_SUBMIT_DIR:-.}/GIT_SHA" 2>/dev/null || echo unknown)}
mkdir -p "$SLOP_ROOT/logs" "$HF_HOME" "$XDG_CACHE_HOME" "$SLOP_ROOT/inject"
# The image's CUDA 13 user-mode driver needs driver >= 580; A100/H200 nodes (570) use compat libs.
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1 || true)
export SLOP_CUDA_COMPAT=0
if [ -n "$DRIVER" ] && [ "$DRIVER" -lt 580 ]; then SLOP_CUDA_COMPAT=1; fi

in_image() {
  apptainer exec --nv --bind "/scratch/$USER" --pwd "$PWD" "$SLOP_SIF" bash -c '
    if [ "$SLOP_CUDA_COMPAT" = 1 ]; then export LD_LIBRARY_PATH=/usr/local/cuda/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}; fi
    exec "$@"' _ "$@"
}

# in_venv <command...>: like in_image, with the slop venv and this checkout's src/ on the path.
in_venv() {
  apptainer exec --nv --bind "/scratch/$USER" --pwd "$PWD" "$SLOP_SIF" bash -c '
    if [ "$SLOP_CUDA_COMPAT" = 1 ]; then export LD_LIBRARY_PATH=/usr/local/cuda/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}; fi
    source "$SLOP_VENV/bin/activate"
    export PYTHONPATH=$PWD/src
    exec "$@"' _ "$@"
}
