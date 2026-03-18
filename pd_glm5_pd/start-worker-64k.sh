#!/bin/bash
set -euo pipefail

MODEL_PATH="/mnt/GLM-5-FP8"
DIST_INIT_ADDR="${DIST_INIT_ADDR:?must set DIST_INIT_ADDR=<head_ip>:<port>}"
NNODES=2
NODE_RANK=1
TP=16
CONTEXT_LENGTH=73728
SERVED_MODEL_NAME="glm-5-fp8-64k"
MEM_FRACTION_STATIC=0.86
MAX_RUNNING_REQUESTS=64
CHUNKED_PREFILL_SIZE=16384
MAX_PREFILL_TOKENS=32768
NUM_CONTINUOUS_DECODE_STEPS=2

echo "=== SGLang worker (64k) ==="
echo "dist-init-addr: ${DIST_INIT_ADDR}"
echo "served-model-name: ${SERVED_MODEL_NAME}"
echo "context-length: ${CONTEXT_LENGTH}"
echo "mem-fraction-static: ${MEM_FRACTION_STATIC}"
echo "max-running-requests: ${MAX_RUNNING_REQUESTS}"
echo "chunked-prefill-size: ${CHUNKED_PREFILL_SIZE}"
echo "max-prefill-tokens: ${MAX_PREFILL_TOKENS}"
echo "num-continuous-decode-steps: ${NUM_CONTINUOUS_DECODE_STEPS}"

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
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}" \
  --max-prefill-tokens "${MAX_PREFILL_TOKENS}" \
  --num-continuous-decode-steps "${NUM_CONTINUOUS_DECODE_STEPS}" \
  --enable-metrics \
  --host 0.0.0.0 \
  --port 8000
