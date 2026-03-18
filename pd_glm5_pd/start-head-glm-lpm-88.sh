#!/bin/bash
set -euo pipefail

# Multi-node SGLang: head node (node-rank 0)
# Head IP: 10.0.0.43
# Worker IP: 10.0.0.42
# dist-init-addr must be reachable from all nodes.

MODEL_PATH="/mnt/GLM-5-FP8"
DIST_INIT_ADDR="10.0.0.43:20000"
NNODES=2
NODE_RANK=0
TP=16
MEM_FRACTION_STATIC=0.9
MAX_RUNNING_REQUESTS=8
MAX_QUEUED_REQUESTS=8
SCHEDULE_POLICY="lpm"

echo "Starting SGLang head (rank ${NODE_RANK}/${NNODES})..."
echo "Model: ${MODEL_PATH}"
echo "dist-init-addr: ${DIST_INIT_ADDR}"
echo "mem-fraction-static: ${MEM_FRACTION_STATIC}"
echo "max-running-requests: ${MAX_RUNNING_REQUESTS}"
echo "max-queued-requests: ${MAX_QUEUED_REQUESTS}"
echo "schedule-policy: ${SCHEDULE_POLICY}"

python -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --tensor-parallel-size "${TP}" \
  --nnodes "${NNODES}" \
  --node-rank "${NODE_RANK}" \
  --dist-init-addr "${DIST_INIT_ADDR}" \
  --tool-call-parser glm47 \
  --reasoning-parser glm45 \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --mem-fraction-static "${MEM_FRACTION_STATIC}" \
  --max-running-requests "${MAX_RUNNING_REQUESTS}" \
  --max-queued-requests "${MAX_QUEUED_REQUESTS}" \
  --schedule-policy "${SCHEDULE_POLICY}" \
  --enable-metrics \
  --host 0.0.0.0 \
  --port 8000