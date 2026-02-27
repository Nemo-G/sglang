#!/usr/bin/env bash
set -euo pipefail

# PD Router: point to rank0 endpoints of prefill/decode clusters.
PREFILL_HTTP="${PREFILL_HTTP:-http://10.0.0.141:30000}"
DECODE_HTTP="${DECODE_HTTP:-http://10.0.0.145:30001}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"

ROUTER_HOST="${ROUTER_HOST:-0.0.0.0}"
ROUTER_PORT="${ROUTER_PORT:-8000}"

echo "[router] prefill=${PREFILL_HTTP} bootstrap_port=${BOOTSTRAP_PORT}"
echo "[router] decode=${DECODE_HTTP}"
echo "[router] listen=${ROUTER_HOST}:${ROUTER_PORT}"

python3 -m sglang_router.launch_router \
  --pd-disaggregation \
  --prefill "${PREFILL_HTTP}" "${BOOTSTRAP_PORT}" \
  --decode "${DECODE_HTTP}" \
  --policy cache_aware \
  --host "${ROUTER_HOST}" \
  --port "${ROUTER_PORT}"
