#!/bin/bash
set -euo pipefail

MODEL_PATH="/mnt/GLM-5-FP8"
DIST_INIT_ADDR="${DIST_INIT_ADDR:?must set DIST_INIT_ADDR=<head_ip>:<port>}" 
NNODES=2
NODE_RANK=1
TP=16
CONTEXT_LENGTH=139264
SERVED_MODEL_NAME="glm-5-fp8-128k"
MEM_FRACTION_STATIC=0.9
MAX_RUNNING_REQUESTS=8
MAX_QUEUED_REQUESTS=8
SCHEDULE_POLICY="lpm"

echo "=== SGLang worker (128k lpm 8/8) ==="
echo "dist-init-addr: ${DIST_INIT_ADDR}"
echo "served-model-name: ${SERVED_MODEL_NAME}"
echo "context-length: ${CONTEXT_LENGTH}"
echo "mem-fraction-static: ${MEM_FRACTION_STATIC}"
echo "max-running-requests: ${MAX_RUNNING_REQUESTS}"
echo "max-queued-requests: ${MAX_QUEUED_REQUESTS}"
echo "schedule-policy: ${SCHEDULE_POLICY}"

python -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --context-length "${CONTEXT_LENGTH}" \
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