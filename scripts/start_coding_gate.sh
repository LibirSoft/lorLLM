#!/usr/bin/env bash
set -euo pipefail
cd /home/libir/Desktop/lor
exec .venv/bin/python scripts/serve_coding_gate.py \
  --host 127.0.0.1 \
  --port "${CODING_GATE_PORT:-8766}" \
  --tau "${CODING_GATE_TAU:-0.70}" \
  --device "${CODING_GATE_DEVICE:-auto}"
