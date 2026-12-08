#!/usr/bin/env bash
# Run this on the Mac (not in OrbStack): serves Qwen3-4B on the Apple GPU via MLX.
# The pipeline inside the OrbStack Ubuntu machine reaches it at host.orb.internal:8080.
#
#   bash scripts/start_qwen_mac.sh            # Ctrl-C to stop
#   QWEN_HOST=0.0.0.0 bash scripts/start_qwen_mac.sh   # only if Ubuntu cannot reach it
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "This script must run on an Apple Silicon Mac (MLX only works there)." >&2
  exit 1
fi

VENV=.venv-mlx
if [[ ! -x "$VENV/bin/mlx_lm.server" ]]; then
  echo "== Creating $VENV and installing mlx-lm (first run only)"
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q "mlx-lm==0.31.3"
fi

HOST="${QWEN_HOST:-127.0.0.1}"
echo "== Starting Qwen3-4B on http://$HOST:8080 (first run downloads about 2.3 GB)"
echo "   Leave this window open. Ctrl-C to stop."
exec "$VENV/bin/mlx_lm.server" \
  --model mlx-community/Qwen3-4B-Instruct-2507-4bit --host "$HOST" --port 8080
