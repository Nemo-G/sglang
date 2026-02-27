#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  pd-compile-deep-gemm.sh --role <p1|p2|d1|d2>

What it does:
- Runs `python -m sglang.compile_deep_gemm` with the same 2-node topology as pd-start.sh.
- Intended to be launched simultaneously on BOTH nodes of a cluster.

Notes:
- Default DISAGG_MODE is "null" to avoid PD bootstrap/transfer dependencies during compilation.
- You should run this on every node that will serve traffic (DeepGEMM cache is per-node).
- For GLM-5-FP8 in PD (2p2d): run on p1+p2 AND d1+d2.
EOF
}

ROLE="${ROLE:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --role)
      ROLE="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown arg: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$ROLE" ]]; then
  echo "ERROR: --role is required" >&2
  usage >&2
  exit 2
fi

# Prefer python3, fallback to python.
PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

SOCKET_IFNAME="${SOCKET_IFNAME:-${NCCL_SOCKET_IFNAME:-eth0}}"

# Detect local 10.x IP on a NIC (eth0 by default).
detect_local_ip() {
  local nic="$1"
  local ip_addr=""

  if command -v ip >/dev/null 2>&1; then
    ip_addr=$(ip -4 -o addr show dev "$nic" 2>/dev/null \
      | awk '{print $4}' \
      | cut -d/ -f1 \
      | grep -E '^10\.' \
      | head -n1 || true)
  fi

  if [[ -z "$ip_addr" ]]; then
    ip_addr=$(hostname -I 2>/dev/null \
      | tr ' ' '\n' \
      | grep -E '^10\.' \
      | head -n1 || true)
  fi

  if [[ -z "$ip_addr" ]]; then
    echo "ERROR: cannot detect a 10.x IPv4 on $nic" >&2
    exit 1
  fi

  echo "$ip_addr"
}

LOCAL_IP="$(detect_local_ip "$SOCKET_IFNAME")"

# Common config (override via env)
MODEL_PATH="${MODEL_PATH:-/mnt/GLM-5-FP8}"
TP="${TP:-16}"
NNODES="${NNODES:-2}"
DP_SIZE="${DP_SIZE:-1}"

# Cluster master IPs
PREFILL_MASTER_IP="${PREFILL_MASTER_IP:-10.0.0.141}"
DECODE_MASTER_IP="${DECODE_MASTER_IP:-10.0.0.145}"

# Use dedicated ports for compilation by default (avoid clashing with live servers)
COMPILE_HTTP_PORT="${COMPILE_HTTP_PORT:-31000}"
PREFILL_COMPILE_DIST_PORT="${PREFILL_COMPILE_DIST_PORT:-21000}"
DECODE_COMPILE_DIST_PORT="${DECODE_COMPILE_DIST_PORT:-21010}"

# Disaggregation mode for compilation
DISAGG_MODE_RAW="${DISAGG_MODE:-null}"
case "$DISAGG_MODE_RAW" in
  null|prefill|decode)
    ;;
  *)
    echo "ERROR: DISAGG_MODE must be one of: null|prefill|decode (got '$DISAGG_MODE_RAW')" >&2
    exit 2
    ;;
 esac

# Optional server knobs
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.90}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-}"
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-}"

# DeepGEMM compile knobs
COMPILE_TIMEOUT="${COMPILE_TIMEOUT:-3600}"
export SGLANG_DG_CACHE_DIR="${SGLANG_DG_CACHE_DIR:-/mnt/glm5-sglang-2p2d/deep_gemm_cache}"
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP="${SGLANG_JIT_DEEPGEMM_FAST_WARMUP:-true}"

# Network env defaults
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-$SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$SOCKET_IFNAME}"

NODE_RANK=""
DIST_INIT_ADDR=""

case "$ROLE" in
  p1)
    NODE_RANK=0
    DIST_INIT_ADDR="${LOCAL_IP}:${PREFILL_COMPILE_DIST_PORT}"
    ;;
  p2)
    NODE_RANK=1
    DIST_INIT_ADDR="${PREFILL_MASTER_IP}:${PREFILL_COMPILE_DIST_PORT}"
    ;;
  d1)
    NODE_RANK=0
    DIST_INIT_ADDR="${LOCAL_IP}:${DECODE_COMPILE_DIST_PORT}"
    ;;
  d2)
    NODE_RANK=1
    DIST_INIT_ADDR="${DECODE_MASTER_IP}:${DECODE_COMPILE_DIST_PORT}"
    ;;
  *)
    echo "ERROR: invalid role: $ROLE" >&2
    usage >&2
    exit 2
    ;;
 esac

ARGS=(
  --model-path "$MODEL_PATH"
  --host "$LOCAL_IP"
  --port "$COMPILE_HTTP_PORT"
  --trust-remote-code
  --tensor-parallel-size "$TP"
  --pipeline-parallel-size 1
  --data-parallel-size "$DP_SIZE"
  --nnodes "$NNODES"
  --node-rank "$NODE_RANK"
  --dist-init-addr "$DIST_INIT_ADDR"
  --mem-fraction-static "$MEM_FRACTION_STATIC"
  --timeout "$COMPILE_TIMEOUT"
)

if [[ -n "$CONTEXT_LENGTH" ]]; then
  ARGS+=(--context-length "$CONTEXT_LENGTH")
fi
if [[ -n "$MAX_TOTAL_TOKENS" ]]; then
  ARGS+=(--max-total-tokens "$MAX_TOTAL_TOKENS")
fi
if [[ -n "$CHUNKED_PREFILL_SIZE" ]]; then
  ARGS+=(--chunked-prefill-size "$CHUNKED_PREFILL_SIZE")
fi
if [[ -n "$MAX_PREFILL_TOKENS" ]]; then
  ARGS+=(--max-prefill-tokens "$MAX_PREFILL_TOKENS")
fi

if [[ "$DISAGG_MODE_RAW" != "null" ]]; then
  # If you really want to compile in PD mode, you must also provide PD backend config.
  # These defaults match pd-start.sh.
  IB_DEVICES="${IB_DEVICES:-mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4}"
  BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"
  ARGS+=(
    --disaggregation-mode "$DISAGG_MODE_RAW"
    --disaggregation-transfer-backend mooncake
    --disaggregation-ib-device "$IB_DEVICES"
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT"
  )
fi

echo "[compile][$ROLE] local_ip=$LOCAL_IP node_rank=$NODE_RANK/$NNODES"
echo "[compile][$ROLE] dist_init_addr=$DIST_INIT_ADDR http_port=$COMPILE_HTTP_PORT disagg_mode=$DISAGG_MODE_RAW"
echo "[compile][$ROLE] dg_cache_dir=$SGLANG_DG_CACHE_DIR fast_warmup=$SGLANG_JIT_DEEPGEMM_FAST_WARMUP timeout=$COMPILE_TIMEOUT"

exec "$PYTHON_BIN" -m sglang.compile_deep_gemm "${ARGS[@]}"
