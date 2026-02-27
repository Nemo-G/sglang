#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  pd-start.sh --role <p1|p2|d1|d2|router>

Roles:
  p1     Prefill cluster rank0 (master)
  p2     Prefill cluster rank1 (worker)
  d1     Decode cluster rank0 (master)
  d2     Decode cluster rank1 (worker)
  router PD router (OpenAI-compatible entry)

Notes:
- LOCAL_IP is auto-detected from eth0 (or $SOCKET_IFNAME) and must be a 10.x address.
- In PD mode, prefill bootstrap_host is taken from --host, so do NOT use 0.0.0.0.
- Set SPEC_ALGO=none to disable speculative decoding (recommended when optimizing TTFT).
EOF
}

ROLE="${ROLE:-}"

# Parse args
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

bool_env_true() {
  # Treat 1/true/yes/on (case-insensitive) as true.
  local v="${1:-}"
  v="$(echo "$v" | tr '[:upper:]' '[:lower:]')"
  case "$v" in
    1|true|yes|y|on)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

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

  # Fallback: use hostname -I (may include other NICs), still pick a 10.x IP.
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

# Common config (override via env if needed)
MODEL_PATH="${MODEL_PATH:-/mnt/GLM-5-FP8}"
TP="${TP:-16}"
NNODES="${NNODES:-2}"
DP_SIZE="${DP_SIZE:-1}"

# PD ports
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"
PREFILL_HTTP_PORT="${PREFILL_HTTP_PORT:-30000}"
DECODE_HTTP_PORT="${DECODE_HTTP_PORT:-30001}"

# Dist ports (prefill/decode are separate process groups)
PREFILL_DIST_PORT="${PREFILL_DIST_PORT:-20000}"
DECODE_DIST_PORT="${DECODE_DIST_PORT:-20010}"

# Cluster master IPs (used by non-rank0 nodes and router)
PREFILL_MASTER_IP="${PREFILL_MASTER_IP:-10.0.0.141}"
DECODE_MASTER_IP="${DECODE_MASTER_IP:-10.0.0.145}"

# RDMA / RoCE
# NCCL_IB_DEVICES: used for NCCL intra-cluster TP communication (includes management NIC mlx5_0)
# MOONCAKE_IB_DEVICES: used for mooncake PD KV transfer (excludes mlx5_0 to avoid cross-network RDMA failures)
IB_DEVICES="${IB_DEVICES:-mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4}"
MOONCAKE_IB_DEVICES="${MOONCAKE_IB_DEVICES:-mlx5_1,mlx5_2,mlx5_3,mlx5_4}"

# Speculative decoding
# - Set SPEC_ALGO=none to disable.
# - SGLang server expects algorithm names in uppercase.
SPEC_ALGO_RAW="${SPEC_ALGO:-EAGLE}"
SPEC_NUM_STEPS="${SPEC_NUM_STEPS:-3}"
SPEC_EAGLE_TOPK="${SPEC_EAGLE_TOPK:-1}"
SPEC_NUM_DRAFT_TOKENS="${SPEC_NUM_DRAFT_TOKENS:-4}"

SPEC_ALGO_UPPER="$(echo "$SPEC_ALGO_RAW" | tr '[:lower:]' '[:upper:]')"
case "$SPEC_ALGO_UPPER" in
  ""|NONE|NULL|DISABLE|DISABLED)
    SPEC_ALGO_UPPER=""
    ;;
  EAGLE|EAGLE3|NEXTN|STANDALONE|NGRAM)
    ;;
  *)
    echo "ERROR: invalid SPEC_ALGO='$SPEC_ALGO_RAW' (use EAGLE/EAGLE3/NEXTN/STANDALONE/NGRAM or none)" >&2
    exit 2
    ;;
esac

SPEC_ARGS=()
if [[ -n "$SPEC_ALGO_UPPER" ]]; then
  SPEC_ARGS+=(--speculative-algorithm "$SPEC_ALGO_UPPER")
  SPEC_ARGS+=(--speculative-num-steps "$SPEC_NUM_STEPS")
  SPEC_ARGS+=(--speculative-num-draft-tokens "$SPEC_NUM_DRAFT_TOKENS")
  if [[ "$SPEC_ALGO_UPPER" == "EAGLE" || "$SPEC_ALGO_UPPER" == "EAGLE3" ]]; then
    SPEC_ARGS+=(--speculative-eagle-topk "$SPEC_EAGLE_TOPK")
  fi
fi

# Prefill tuning knobs (optional)
PREFILL_ENABLE_PIECEWISE_CUDA_GRAPH="${PREFILL_ENABLE_PIECEWISE_CUDA_GRAPH:-0}"
PREFILL_PIECEWISE_CUDA_GRAPH_COMPILER="${PREFILL_PIECEWISE_CUDA_GRAPH_COMPILER:-}"
PREFILL_PIECEWISE_CUDA_GRAPH_MAX_TOKENS="${PREFILL_PIECEWISE_CUDA_GRAPH_MAX_TOKENS:-}"
PREFILL_PIECEWISE_CUDA_GRAPH_TOKENS="${PREFILL_PIECEWISE_CUDA_GRAPH_TOKENS:-}"
PREFILL_SCHEDULE_POLICY="${PREFILL_SCHEDULE_POLICY:-}"
PREFILL_MAX_REQUESTS="${PREFILL_MAX_REQUESTS:-}"
PREFILL_MAX_RUNNING_REQUESTS="${PREFILL_MAX_RUNNING_REQUESTS:-}"

PREFILL_TUNE_ARGS=()
if [[ -n "$PREFILL_SCHEDULE_POLICY" ]]; then
  PREFILL_TUNE_ARGS+=(--schedule-policy "$PREFILL_SCHEDULE_POLICY")
fi
if [[ -n "$PREFILL_MAX_REQUESTS" ]]; then
  PREFILL_TUNE_ARGS+=(--prefill-max-requests "$PREFILL_MAX_REQUESTS")
fi
if [[ -n "$PREFILL_MAX_RUNNING_REQUESTS" ]]; then
  PREFILL_TUNE_ARGS+=(--max-running-requests "$PREFILL_MAX_RUNNING_REQUESTS")
fi

if bool_env_true "$PREFILL_ENABLE_PIECEWISE_CUDA_GRAPH"; then
  # In PD prefill mode, SGLang otherwise disables cuda graph; when enabling piecewise,
  # explicitly keep standard decode cuda-graph disabled (prefill server doesn't decode).
  PREFILL_TUNE_ARGS+=(--enable-piecewise-cuda-graph --disable-cuda-graph)
  if [[ -n "$PREFILL_PIECEWISE_CUDA_GRAPH_COMPILER" ]]; then
    PREFILL_TUNE_ARGS+=(--piecewise-cuda-graph-compiler "$PREFILL_PIECEWISE_CUDA_GRAPH_COMPILER")
  fi
  if [[ -n "$PREFILL_PIECEWISE_CUDA_GRAPH_MAX_TOKENS" ]]; then
    PREFILL_TUNE_ARGS+=(--piecewise-cuda-graph-max-tokens "$PREFILL_PIECEWISE_CUDA_GRAPH_MAX_TOKENS")
  fi
  if [[ -n "$PREFILL_PIECEWISE_CUDA_GRAPH_TOKENS" ]]; then
    read -r -a __pcg_tokens <<< "$PREFILL_PIECEWISE_CUDA_GRAPH_TOKENS"
    if [[ ${#__pcg_tokens[@]} -gt 0 ]]; then
      PREFILL_TUNE_ARGS+=(--piecewise-cuda-graph-tokens "${__pcg_tokens[@]}")
    fi
  fi
fi

# Decode tuning knobs (optional)
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-256}"
DECODE_MAX_RUNNING_REQUESTS="${DECODE_MAX_RUNNING_REQUESTS:-$MAX_RUNNING_REQUESTS}"
DECODE_SCHEDULE_POLICY="${DECODE_SCHEDULE_POLICY:-}"
DECODE_POLLING_INTERVAL="${DECODE_POLLING_INTERVAL:-}"
DECODE_CUDA_GRAPH_MAX_BS="${DECODE_CUDA_GRAPH_MAX_BS:-}"

DECODE_TUNE_ARGS=()
if [[ -n "$DECODE_SCHEDULE_POLICY" ]]; then
  DECODE_TUNE_ARGS+=(--schedule-policy "$DECODE_SCHEDULE_POLICY")
fi
if [[ -n "$DECODE_POLLING_INTERVAL" ]]; then
  DECODE_TUNE_ARGS+=(--disaggregation-decode-polling-interval "$DECODE_POLLING_INTERVAL")
fi
if [[ -n "$DECODE_CUDA_GRAPH_MAX_BS" ]]; then
  DECODE_TUNE_ARGS+=(--cuda-graph-max-bs "$DECODE_CUDA_GRAPH_MAX_BS")
fi

# Memory
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.90}"

# Long-context / KV-pool knobs (optional)
#
# NOTE: For long prompts, you typically need BOTH:
# - context length large enough (model-config override)
# - KV pool large enough (max_total_tokens / mem_fraction_static)
CONTEXT_LENGTH="${CONTEXT_LENGTH:-}"
PREFILL_CONTEXT_LENGTH="${PREFILL_CONTEXT_LENGTH:-$CONTEXT_LENGTH}"
DECODE_CONTEXT_LENGTH="${DECODE_CONTEXT_LENGTH:-$CONTEXT_LENGTH}"

MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-}"
PREFILL_MAX_TOTAL_TOKENS="${PREFILL_MAX_TOTAL_TOKENS:-$MAX_TOTAL_TOKENS}"
DECODE_MAX_TOTAL_TOKENS="${DECODE_MAX_TOTAL_TOKENS:-$MAX_TOTAL_TOKENS}"

CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-}"
PREFILL_CHUNKED_PREFILL_SIZE="${PREFILL_CHUNKED_PREFILL_SIZE:-$CHUNKED_PREFILL_SIZE}"
DECODE_CHUNKED_PREFILL_SIZE="${DECODE_CHUNKED_PREFILL_SIZE:-$CHUNKED_PREFILL_SIZE}"

MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-}"
PREFILL_MAX_PREFILL_TOKENS="${PREFILL_MAX_PREFILL_TOKENS:-$MAX_PREFILL_TOKENS}"
DECODE_MAX_PREFILL_TOKENS="${DECODE_MAX_PREFILL_TOKENS:-$MAX_PREFILL_TOKENS}"

ALLOW_AUTO_TRUNCATE="${ALLOW_AUTO_TRUNCATE:-0}"
PREFILL_ALLOW_AUTO_TRUNCATE="${PREFILL_ALLOW_AUTO_TRUNCATE:-$ALLOW_AUTO_TRUNCATE}"
DECODE_ALLOW_AUTO_TRUNCATE="${DECODE_ALLOW_AUTO_TRUNCATE:-$ALLOW_AUTO_TRUNCATE}"

PREFILL_LIMIT_ARGS=()
if [[ -n "$PREFILL_CONTEXT_LENGTH" ]]; then
  PREFILL_LIMIT_ARGS+=(--context-length "$PREFILL_CONTEXT_LENGTH")
fi
if [[ -n "$PREFILL_MAX_TOTAL_TOKENS" ]]; then
  PREFILL_LIMIT_ARGS+=(--max-total-tokens "$PREFILL_MAX_TOTAL_TOKENS")
fi
if [[ -n "$PREFILL_CHUNKED_PREFILL_SIZE" ]]; then
  PREFILL_LIMIT_ARGS+=(--chunked-prefill-size "$PREFILL_CHUNKED_PREFILL_SIZE")
fi
if [[ -n "$PREFILL_MAX_PREFILL_TOKENS" ]]; then
  PREFILL_LIMIT_ARGS+=(--max-prefill-tokens "$PREFILL_MAX_PREFILL_TOKENS")
fi
if bool_env_true "$PREFILL_ALLOW_AUTO_TRUNCATE"; then
  PREFILL_LIMIT_ARGS+=(--allow-auto-truncate)
fi

DECODE_LIMIT_ARGS=()
if [[ -n "$DECODE_CONTEXT_LENGTH" ]]; then
  DECODE_LIMIT_ARGS+=(--context-length "$DECODE_CONTEXT_LENGTH")
fi
if [[ -n "$DECODE_MAX_TOTAL_TOKENS" ]]; then
  DECODE_LIMIT_ARGS+=(--max-total-tokens "$DECODE_MAX_TOTAL_TOKENS")
fi
if [[ -n "$DECODE_CHUNKED_PREFILL_SIZE" ]]; then
  DECODE_LIMIT_ARGS+=(--chunked-prefill-size "$DECODE_CHUNKED_PREFILL_SIZE")
fi
if [[ -n "$DECODE_MAX_PREFILL_TOKENS" ]]; then
  DECODE_LIMIT_ARGS+=(--max-prefill-tokens "$DECODE_MAX_PREFILL_TOKENS")
fi
if bool_env_true "$DECODE_ALLOW_AUTO_TRUNCATE"; then
  DECODE_LIMIT_ARGS+=(--allow-auto-truncate)
fi

# Network env defaults
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-$SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$SOCKET_IFNAME}"
export NCCL_IB_HCA="${NCCL_IB_HCA:-$IB_DEVICES}"
# If RoCE NCCL hangs, you may need the correct GID index (common: 3).
# export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"

# PD timeouts
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT="${SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT:-600}"
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT="${SGLANG_DISAGGREGATION_WAITING_TIMEOUT:-600}"

ulimit -n 65536 || true

log_kv() {
  echo "[$ROLE] $1=$2"
}

log_kv "LOCAL_IP" "$LOCAL_IP"
log_kv "SOCKET_IFNAME" "$SOCKET_IFNAME"
log_kv "MODEL_PATH" "$MODEL_PATH"
log_kv "TP" "$TP"
log_kv "NNODES" "$NNODES"
log_kv "IB_DEVICES" "$IB_DEVICES"
log_kv "SPEC_ALGO" "${SPEC_ALGO_UPPER:-none}"

COMMON_SERVER_ARGS=(
  --model-path "$MODEL_PATH"
  --disaggregation-transfer-backend mooncake
  --disaggregation-ib-device "$MOONCAKE_IB_DEVICES"
  --disaggregation-bootstrap-port "$BOOTSTRAP_PORT"
  --host "$LOCAL_IP"
  --trust-remote-code
  --tensor-parallel-size "$TP"
  --pipeline-parallel-size 1
  --data-parallel-size "$DP_SIZE"
  --tool-call-parser glm47
  --reasoning-parser glm45
  --mem-fraction-static "$MEM_FRACTION_STATIC"
  --enable-metrics
)

case "$ROLE" in
  p1)
    # Rank0 must host the TCPStore on a local address.
    NODE_RANK=0
    MASTER_IP="$LOCAL_IP"
    DIST_INIT_ADDR="${MASTER_IP}:${PREFILL_DIST_PORT}"

    exec "$PYTHON_BIN" -m sglang.launch_server \
      "${COMMON_SERVER_ARGS[@]}" \
      "${PREFILL_LIMIT_ARGS[@]}" \
      --disaggregation-mode prefill \
      --port "$PREFILL_HTTP_PORT" \
      --nnodes "$NNODES" \
      --node-rank "$NODE_RANK" \
      --dist-init-addr "$DIST_INIT_ADDR" \
      "${SPEC_ARGS[@]}" \
      "${PREFILL_TUNE_ARGS[@]}"
    ;;

  p2)
    NODE_RANK=1
    DIST_INIT_ADDR="${PREFILL_MASTER_IP}:${PREFILL_DIST_PORT}"

    exec "$PYTHON_BIN" -m sglang.launch_server \
      "${COMMON_SERVER_ARGS[@]}" \
      "${PREFILL_LIMIT_ARGS[@]}" \
      --disaggregation-mode prefill \
      --port "$PREFILL_HTTP_PORT" \
      --nnodes "$NNODES" \
      --node-rank "$NODE_RANK" \
      --dist-init-addr "$DIST_INIT_ADDR" \
      "${SPEC_ARGS[@]}" \
      "${PREFILL_TUNE_ARGS[@]}"
    ;;

  d1)
    NODE_RANK=0
    MASTER_IP="$LOCAL_IP"
    DIST_INIT_ADDR="${MASTER_IP}:${DECODE_DIST_PORT}"

    exec "$PYTHON_BIN" -m sglang.launch_server \
      "${COMMON_SERVER_ARGS[@]}" \
      "${DECODE_LIMIT_ARGS[@]}" \
      --disaggregation-mode decode \
      --port "$DECODE_HTTP_PORT" \
      --nnodes "$NNODES" \
      --node-rank "$NODE_RANK" \
      --dist-init-addr "$DIST_INIT_ADDR" \
      --max-running-requests "$DECODE_MAX_RUNNING_REQUESTS" \
      "${SPEC_ARGS[@]}" \
      "${DECODE_TUNE_ARGS[@]}"
    ;;

  d2)
    NODE_RANK=1
    DIST_INIT_ADDR="${DECODE_MASTER_IP}:${DECODE_DIST_PORT}"

    exec "$PYTHON_BIN" -m sglang.launch_server \
      "${COMMON_SERVER_ARGS[@]}" \
      "${DECODE_LIMIT_ARGS[@]}" \
      --disaggregation-mode decode \
      --port "$DECODE_HTTP_PORT" \
      --nnodes "$NNODES" \
      --node-rank "$NODE_RANK" \
      --dist-init-addr "$DIST_INIT_ADDR" \
      --max-running-requests "$DECODE_MAX_RUNNING_REQUESTS" \
      "${SPEC_ARGS[@]}" \
      "${DECODE_TUNE_ARGS[@]}"
    ;;

  router)
    PREFILL_HTTP="${PREFILL_HTTP:-http://${PREFILL_MASTER_IP}:${PREFILL_HTTP_PORT}}"
    DECODE_HTTP="${DECODE_HTTP:-http://${DECODE_MASTER_IP}:${DECODE_HTTP_PORT}}"
    ROUTER_HOST="${ROUTER_HOST:-0.0.0.0}"
    ROUTER_PORT="${ROUTER_PORT:-8000}"
    ROUTER_POLICY="${ROUTER_POLICY:-cache_aware}"

    ROUTER_PREFILL_POLICY="${ROUTER_PREFILL_POLICY:-}"
    ROUTER_DECODE_POLICY="${ROUTER_DECODE_POLICY:-}"
    ROUTER_CACHE_THRESHOLD="${ROUTER_CACHE_THRESHOLD:-}"
    ROUTER_BALANCE_ABS_THRESHOLD="${ROUTER_BALANCE_ABS_THRESHOLD:-}"
    ROUTER_BALANCE_REL_THRESHOLD="${ROUTER_BALANCE_REL_THRESHOLD:-}"
    ROUTER_EVICTION_INTERVAL_SECS="${ROUTER_EVICTION_INTERVAL_SECS:-}"
    ROUTER_MAX_TREE_SIZE="${ROUTER_MAX_TREE_SIZE:-}"
    ROUTER_DISABLE_CIRCUIT_BREAKER="${ROUTER_DISABLE_CIRCUIT_BREAKER:-1}"
    ROUTER_QUEUE_TIMEOUT_SECS="${ROUTER_QUEUE_TIMEOUT_SECS:-120}"

    # Health checks (worker registry)
    # If decode is marked unhealthy due to intermittent 10.x connectivity/jitter, relax timeouts or disable.
    ROUTER_DISABLE_HEALTH_CHECK="${ROUTER_DISABLE_HEALTH_CHECK:-0}"
    ROUTER_HEALTH_CHECK_TIMEOUT_SECS="${ROUTER_HEALTH_CHECK_TIMEOUT_SECS:-}"
    ROUTER_HEALTH_CHECK_INTERVAL_SECS="${ROUTER_HEALTH_CHECK_INTERVAL_SECS:-}"
    ROUTER_HEALTH_FAILURE_THRESHOLD="${ROUTER_HEALTH_FAILURE_THRESHOLD:-}"
    ROUTER_HEALTH_SUCCESS_THRESHOLD="${ROUTER_HEALTH_SUCCESS_THRESHOLD:-}"

    log_kv "PREFILL_HTTP" "$PREFILL_HTTP"
    log_kv "DECODE_HTTP" "$DECODE_HTTP"
    log_kv "ROUTER_LISTEN" "${ROUTER_HOST}:${ROUTER_PORT}"

    ROUTER_ARGS=(
      --pd-disaggregation
      --prefill "$PREFILL_HTTP" "$BOOTSTRAP_PORT"
      --decode "$DECODE_HTTP"
      --policy "$ROUTER_POLICY"
      --host "$ROUTER_HOST"
      --port "$ROUTER_PORT"
    )
    if [[ -n "$ROUTER_PREFILL_POLICY" ]]; then
      ROUTER_ARGS+=(--prefill-policy "$ROUTER_PREFILL_POLICY")
    fi
    if [[ -n "$ROUTER_DECODE_POLICY" ]]; then
      ROUTER_ARGS+=(--decode-policy "$ROUTER_DECODE_POLICY")
    fi
    if [[ -n "$ROUTER_CACHE_THRESHOLD" ]]; then
      ROUTER_ARGS+=(--cache-threshold "$ROUTER_CACHE_THRESHOLD")
    fi
    if [[ -n "$ROUTER_BALANCE_ABS_THRESHOLD" ]]; then
      ROUTER_ARGS+=(--balance-abs-threshold "$ROUTER_BALANCE_ABS_THRESHOLD")
    fi
    if [[ -n "$ROUTER_BALANCE_REL_THRESHOLD" ]]; then
      ROUTER_ARGS+=(--balance-rel-threshold "$ROUTER_BALANCE_REL_THRESHOLD")
    fi
    if [[ -n "$ROUTER_EVICTION_INTERVAL_SECS" ]]; then
      ROUTER_ARGS+=(--eviction-interval-secs "$ROUTER_EVICTION_INTERVAL_SECS")
    fi
    if [[ -n "$ROUTER_MAX_TREE_SIZE" ]]; then
      ROUTER_ARGS+=(--max-tree-size "$ROUTER_MAX_TREE_SIZE")
    fi
    if bool_env_true "$ROUTER_DISABLE_CIRCUIT_BREAKER"; then
      ROUTER_ARGS+=(--disable-circuit-breaker)
    fi
    if [[ -n "$ROUTER_QUEUE_TIMEOUT_SECS" ]]; then
      ROUTER_ARGS+=(--queue-timeout-secs "$ROUTER_QUEUE_TIMEOUT_SECS")
    fi

    if bool_env_true "$ROUTER_DISABLE_HEALTH_CHECK"; then
      ROUTER_ARGS+=(--disable-health-check)
    fi
    if [[ -n "$ROUTER_HEALTH_CHECK_TIMEOUT_SECS" ]]; then
      ROUTER_ARGS+=(--health-check-timeout-secs "$ROUTER_HEALTH_CHECK_TIMEOUT_SECS")
    fi
    if [[ -n "$ROUTER_HEALTH_CHECK_INTERVAL_SECS" ]]; then
      ROUTER_ARGS+=(--health-check-interval-secs "$ROUTER_HEALTH_CHECK_INTERVAL_SECS")
    fi
    if [[ -n "$ROUTER_HEALTH_FAILURE_THRESHOLD" ]]; then
      ROUTER_ARGS+=(--health-failure-threshold "$ROUTER_HEALTH_FAILURE_THRESHOLD")
    fi
    if [[ -n "$ROUTER_HEALTH_SUCCESS_THRESHOLD" ]]; then
      ROUTER_ARGS+=(--health-success-threshold "$ROUTER_HEALTH_SUCCESS_THRESHOLD")
    fi

    exec python3 -m sglang_router.launch_router "${ROUTER_ARGS[@]}"
    ;;

  *)
    echo "ERROR: invalid role: $ROLE" >&2
    usage >&2
    exit 2
    ;;
esac
