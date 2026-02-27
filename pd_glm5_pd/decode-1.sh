#!/usr/bin/env bash
set -euo pipefail

# Decode cluster (rank0)
MODEL_PATH="${MODEL_PATH:-/mnt/GLM-5-FP8}"
LOCAL_IP="10.0.0.145"
DECODE_MASTER_IP="10.0.0.145"
NNODES="${NNODES:-2}"
NODE_RANK="0"
TP="${TP:-16}"

# Ports
DIST_INIT_ADDR="${DECODE_MASTER_IP}:20010"
DECODE_HTTP_PORT="${DECODE_HTTP_PORT:-30001}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"  # must match prefill

# RoCE / RDMA
IB_DEVICES="${IB_DEVICES:-mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4}"
SOCKET_IFNAME="${SOCKET_IFNAME:-eth0}"

# Speculative (EAGLE)
SPEC_ALGO="EAGLE"
SPEC_NUM_STEPS="3"
SPEC_EAGLE_TOPK="1"
SPEC_NUM_DRAFT_TOKENS="4"

# Memory
MEM_FRACTION_STATIC="${DECODE_MEM_FRACTION_STATIC:-0.90}"

# Network env (override if needed)
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-$SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$SOCKET_IFNAME}"
export NCCL_IB_HCA="${NCCL_IB_HCA:-$IB_DEVICES}"
# export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"

export SGLANG_DISAGGREGATION_WAITING_TIMEOUT="${SGLANG_DISAGGREGATION_WAITING_TIMEOUT:-600}"

ulimit -n 65536 || true

echo "[decode-1] local_ip=${LOCAL_IP} rank=${NODE_RANK}/${NNODES} tp=${TP}"
echo "[decode-1] dist_init_addr=${DIST_INIT_ADDR}"
echo "[decode-1] http_port=${DECODE_HTTP_PORT} bootstrap_port=${BOOTSTRAP_PORT}"
echo "[decode-1] ib_devices=${IB_DEVICES} socket_ifname=${SOCKET_IFNAME}"

echo "[decode-1] starting..."
python -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device "${IB_DEVICES}" \
  --disaggregation-bootstrap-port "${BOOTSTRAP_PORT}" \
  --host "${LOCAL_IP}" \
  --port "${DECODE_HTTP_PORT}" \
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
  --max-running-requests "${MAX_RUNNING_REQUESTS:-128}" \
  --enable-metrics
