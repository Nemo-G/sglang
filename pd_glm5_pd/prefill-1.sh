#!/usr/bin/env bash
set -euo pipefail

# Prefill cluster (rank0)
MODEL_PATH="${MODEL_PATH:-/mnt/GLM-5-FP8}"
LOCAL_IP="10.0.0.141"
PREFILL_MASTER_IP="10.0.0.141"
NNODES="${NNODES:-2}"
NODE_RANK="0"
TP="${TP:-16}"

# Ports
DIST_INIT_ADDR="${PREFILL_MASTER_IP}:20000"
PREFILL_HTTP_PORT="${PREFILL_HTTP_PORT:-30000}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"

# RoCE / RDMA
IB_DEVICES="${IB_DEVICES:-mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4}"
SOCKET_IFNAME="${SOCKET_IFNAME:-eth0}"

# Speculative (EAGLE)
SPEC_ALGO="EAGLE"
SPEC_NUM_STEPS="3"
SPEC_EAGLE_TOPK="1"
SPEC_NUM_DRAFT_TOKENS="4"

# Memory
MEM_FRACTION_STATIC="${PREFILL_MEM_FRACTION_STATIC:-0.90}"

# Network env (override if needed)
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-$SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$SOCKET_IFNAME}"
export NCCL_IB_HCA="${NCCL_IB_HCA:-$IB_DEVICES}"
# RoCE sometimes needs this if NCCL hangs; set to your fabric's correct GID index.
# export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"

# PD timeouts
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT="${SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT:-600}"

ulimit -n 65536 || true

echo "[prefill-1] local_ip=${LOCAL_IP} rank=${NODE_RANK}/${NNODES} tp=${TP}"
echo "[prefill-1] dist_init_addr=${DIST_INIT_ADDR}"
echo "[prefill-1] http_port=${PREFILL_HTTP_PORT} bootstrap_port=${BOOTSTRAP_PORT}"
echo "[prefill-1] ib_devices=${IB_DEVICES} socket_ifname=${SOCKET_IFNAME}"

echo "[prefill-1] starting..."
python -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --disaggregation-mode prefill \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device "${IB_DEVICES}" \
  --disaggregation-bootstrap-port "${BOOTSTRAP_PORT}" \
  --host "${LOCAL_IP}" \
  --port "${PREFILL_HTTP_PORT}" \
  --trust-remote-code \
  --tensor-parallel-size "${TP}" \
  --nnodes "${NNODES}" \
  --node-rank "${NODE_RANK}" \
  --dist-init-addr "${DIST_INIT_ADDR}" \
  --tool-call-parser glm47 \
  --reasoning-parser glm45 \
  --speculative-algorithm "${SPEC_ALGO}" \
  --speculative-num-steps "${SPEC_NUM_STEPS}" \
  --speculative-eagle-topk "${SPEC_EAGLE_TOPK}" \
  --speculative-num-draft-tokens "${SPEC_NUM_DRAFT_TOKENS}" \
  --mem-fraction-static "${MEM_FRACTION_STATIC}" \
  --enable-metrics
