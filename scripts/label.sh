#!/usr/bin/env bash
# Start the gold-set labeling tool here (container slopdet-label, restarts on boot), on localhost
# and, when Tailscale is up, the tailnet address. Labels are appended to data/gold/labels/.
#   scripts/label.sh            then open http://<box-tailnet-ip>:8766
# Env: SLOPDET_LABEL_PORT (8766)
set -euo pipefail
cd "$(dirname "$0")/.."
gold=$(cd data/gold && pwd)
[ -f "$gold/gold_list.jsonl" ] || { echo "no data/gold/gold_list.jsonl; run slopdet gold sample" >&2; exit 1; }
port=${SLOPDET_LABEL_PORT:-8766}
addrs=(127.0.0.1)
ts=$(tailscale ip -4 2>/dev/null | head -1 || true)
[ -z "$ts" ] || addrs+=("$ts")
hosts=()
for a in "${addrs[@]}"; do hosts+=(--host "$a"); done
docker build -q -t slopdet-serve:latest -f docker/serve.Dockerfile . >/dev/null
docker rm -f slopdet-label >/dev/null 2>&1 || true
docker run -d --name slopdet-label --restart unless-stopped --network host --cpus 1 \
  --user "$(id -u):$(id -g)" -v "$gold:/gold" --entrypoint slopdet \
  slopdet-serve:latest label /gold "${hosts[@]}" --port "$port" >/dev/null
echo "slopdet-label: listening on ${addrs[*]} port $port"
