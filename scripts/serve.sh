#!/usr/bin/env bash
# Build the slopdet service image and (re)start it here, listening on localhost and, when
# Tailscale is up, the tailnet address (so a Mac on the tailnet can use it). Run on the box.
#   scripts/serve.sh [MODEL_DIR]        default models/m6_main (from `slopdet export`)
# Env: SLOPDET_PORT (8765), SLOPDET_CPUS (8, docker --cpus), SLOPDET_THREADS (6, torch threads)
set -euo pipefail
cd "$(dirname "$0")/.."
model=$(cd "${1:-models/m6_main}" && pwd)
[ -f "$model/model.pt" ] || { echo "no $model/model.pt; run slopdet export first" >&2; exit 1; }
addrs=(127.0.0.1)
ts=$(tailscale ip -4 2>/dev/null | head -1 || true)
[ -z "$ts" ] || addrs+=("$ts")
hosts=()
for a in "${addrs[@]}"; do hosts+=(--host "$a"); done
docker build -q -t slopdet-serve:latest -f docker/serve.Dockerfile . >/dev/null
docker rm -f slopdet >/dev/null 2>&1 || true
docker run -d --name slopdet --restart unless-stopped --network host \
  --cpus "${SLOPDET_CPUS:-8}" -v "$model:/model:ro" \
  slopdet-serve:latest /model "${hosts[@]}" --port "${SLOPDET_PORT:-8765}" \
  --threads "${SLOPDET_THREADS:-6}" >/dev/null
echo "slopdet: container started; listening on ${addrs[*]} port ${SLOPDET_PORT:-8765}"
