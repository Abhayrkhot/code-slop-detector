#!/usr/bin/env bash
# Run a command inside the slopdev container with the repo mounted at /src.
#   scripts/dev.sh 'uv run pytest -q'
# Env: SLOP_CPUS (docker --cpus, default 8). Corpus data lives in data/ (box only).
set -euo pipefail
cd "$(dirname "$0")/.."
image=slopdev:py3.12
if ! docker image inspect "$image" >/dev/null 2>&1; then
  docker build -q -t "$image" -f docker/dev.Dockerfile docker >/dev/null
fi
mkdir -p "$HOME/.cache/slopdev"
args=(--rm -i -v "$PWD:/src" -v "$HOME/.cache/slopdev:/cache" -w /src
      --user "$(id -u):$(id -g)" -e HOME=/cache --network host
      --cpus "${SLOP_CPUS:-8}" -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}")
exec docker run "${args[@]}" "$image" bash -lc "$*"
