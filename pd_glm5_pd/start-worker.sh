#!/bin/bash
set -euo pipefail

# GLM-5-FP8 TP=16 2-node: worker (rank 1)
# Align with ref instance (10.0.0.39)

MODEL_PATH="/mnt/GLM-5-FP8"
DIST_INIT_ADDR="${DIST_INIT_ADDR:?must set DIST_INIT_ADDR=<head_ip>:<port>}"
NNODES=2
NODE_RANK=1
TP=16

echo "=== SGLang worker (rank ${NODE_RANK}/${NNODES}) ==="
echo "dist-init-addr: ${DIST_INIT_ADDR}"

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
  --mem-fraction-static 0.9 \
  --enable-metrics \
  --host 0.0.0.0 \
  --port 8000
