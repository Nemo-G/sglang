#!/usr/bin/env bash
# ============================================================================
# dp-deploy.sh — Deploy GLM-5-FP8 with DP=N (N independent TP=16 instances)
#
# Usage:
#   ./dp-deploy.sh up      # Start all instances + router
#   ./dp-deploy.sh down    # Stop everything
#   ./dp-deploy.sh status  # Check health of all instances
#   ./dp-deploy.sh test    # Quick throughput test
#
# Each instance = 2 nodes × 8 GPUs = TP=16.
# Router load-balances across all instances.
# ============================================================================
set -euo pipefail

# ── Configuration ──────────────────────────────────────────────────────────
# Each line: "RANK0_INTERNAL_IP:RANK1_INTERNAL_IP:RANK0_PUBLIC_IP:RANK1_PUBLIC_IP"
# RANK0 hosts the HTTP server and TCPStore for the instance.
INSTANCES=(
  "10.0.0.141:10.0.0.140:118.196.12.86:118.196.64.223"    # Instance 1: h20-13 + h20-12
  "10.0.0.145:10.0.0.144:118.196.13.9:118.196.12.139"     # Instance 2: h20-10 + h20-09
  # Add more pairs here when nodes are available:
  # "10.0.0.X:10.0.0.Y:PUB_X:PUB_Y"                       # Instance 3: ...
)

# Router runs on a separate node (or colocated with any rank1 node)
ROUTER_PUBLIC_IP="14.103.251.161"
ROUTER_INTERNAL_IP="10.0.0.146"

# Model / serving config
MODEL_PATH="/mnt/GLM-5-FP8"
IMAGE="docker.1ms.run/lmsysorg/sglang:glm5-hopper"
INSTANCE_PORT=30000            # Each instance listens on this port (on its rank0 internal IP)
ROUTER_PORT=8000
DIST_PORT_BASE=20000           # Each instance uses DIST_PORT_BASE + instance_index

# Tuning
MEM_FRACTION_STATIC="0.90"
CHUNKED_PREFILL_SIZE="16384"
MAX_PREFILL_TOKENS="32768"

# SSH
SSH_KEY="$HOME/.ssh/ssh_private_key"
SSH="ssh -i $SSH_KEY -o StrictHostKeyChecking=no -o ConnectTimeout=5"
SCP="scp -i $SSH_KEY -o StrictHostKeyChecking=no"

# IB / RDMA
IB_DEVICES="mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4"
NCCL_IB_HCA="$IB_DEVICES"

# DeepGEMM
DG_CACHE_DIR="/mnt/glm5-sglang-2p2d/deep_gemm_cache"

# ── Common docker run args ─────────────────────────────────────────────────
DOCKER_COMMON=(
  --rm -d
  --network host --ipc host --privileged
  --shm-size 100g
  --security-opt seccomp=unconfined
  --cap-add ALL
  --ulimit memlock=-1 --ulimit stack=67108864
  --gpus all
  -v /mnt:/mnt
  -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  -e NCCL_DEBUG=WARN
  -e NCCL_SOCKET_IFNAME=eth0
  -e GLOO_SOCKET_IFNAME=eth0
  -e "NCCL_IB_HCA=$NCCL_IB_HCA"
  -e "SGLANG_DG_CACHE_DIR=$DG_CACHE_DIR"
  -e SGLANG_ENABLE_JIT_DEEPGEMM=true
  -e SGLANG_JIT_DEEPGEMM_PRECOMPILE=false
  -e SGLANG_JIT_DEEPGEMM_FAST_WARMUP=true
  -e SGLANG_WARMUP_TIMEOUT=1800
)

# ── Functions ──────────────────────────────────────────────────────────────

num_instances() { echo "${#INSTANCES[@]}"; }

parse_instance() {
  # Parse "rank0_int:rank1_int:rank0_pub:rank1_pub"
  local IFS=':'
  read -r R0_INT R1_INT R0_PUB R1_PUB <<< "$1"
}

container_name() {
  local idx=$1 rank=$2
  echo "glm5-dp${idx}-rank${rank}"
}

start_instance() {
  local idx=$1
  parse_instance "${INSTANCES[$((idx-1))]}"
  local dist_port=$((DIST_PORT_BASE + idx))
  local dist_init_addr="${R0_INT}:${dist_port}"

  echo "=== Starting Instance $idx: ${R0_INT} + ${R1_INT} ==="

  # Server args (same for both ranks)
  local SERVER_ARGS=(
    python3 -m sglang.launch_server
    --model-path "$MODEL_PATH"
    --host "$R0_INT"
    --port "$INSTANCE_PORT"
    --trust-remote-code
    --tensor-parallel-size 16
    --data-parallel-size 1
    --nnodes 2
    --dist-init-addr "$dist_init_addr"
    --mem-fraction-static "$MEM_FRACTION_STATIC"
    --chunked-prefill-size "$CHUNKED_PREFILL_SIZE"
    --max-prefill-tokens "$MAX_PREFILL_TOKENS"
    --tool-call-parser glm47
    --reasoning-parser glm45
    --enable-metrics
  )

  # Rank 0 (hosts HTTP server)
  local name0=$(container_name "$idx" 0)
  $SSH "root@${R0_PUB}" "
    docker rm -f $name0 2>/dev/null || true
    docker run ${DOCKER_COMMON[*]} \
      --name $name0 \
      $IMAGE \
      ${SERVER_ARGS[*]} --node-rank 0
  " &

  # Rank 1
  local name1=$(container_name "$idx" 1)
  $SSH "root@${R1_PUB}" "
    docker rm -f $name1 2>/dev/null || true
    docker run ${DOCKER_COMMON[*]} \
      --name $name1 \
      $IMAGE \
      ${SERVER_ARGS[*]} --node-rank 1
  " &

  wait
  echo "  Instance $idx containers started."
}

stop_instance() {
  local idx=$1
  parse_instance "${INSTANCES[$((idx-1))]}"
  echo "=== Stopping Instance $idx ==="
  $SSH "root@${R0_PUB}" "docker rm -f $(container_name "$idx" 0) 2>/dev/null" &
  $SSH "root@${R1_PUB}" "docker rm -f $(container_name "$idx" 1) 2>/dev/null" &
  wait
}

start_router() {
  echo "=== Starting Router on ${ROUTER_PUBLIC_IP} ==="

  # Build worker URLs
  local workers=()
  for i in $(seq 1 $(num_instances)); do
    parse_instance "${INSTANCES[$((i-1))]}"
    workers+=("http://${R0_INT}:${INSTANCE_PORT}")
  done

  # Format as comma-separated for --worker-urls
  local worker_csv=$(IFS=,; echo "${workers[*]}")

  local router_name="glm5-dp-router"
  $SSH "root@${ROUTER_PUBLIC_IP}" "
    docker rm -f $router_name 2>/dev/null || true
    docker run --rm -d \
      --network host --ipc host \
      --name $router_name \
      -v /mnt:/mnt \
      $IMAGE \
      python3 -m sglang_router.launch_router \
        --host 0.0.0.0 \
        --port $ROUTER_PORT \
        --worker-urls $worker_csv \
        --policy cache_aware \
        --cache-threshold 0.2 \
        --balance-abs-threshold 32 \
        --balance-rel-threshold 1.3 \
        --queue-timeout-secs 600
  "
  echo "  Router started at ${ROUTER_INTERNAL_IP}:${ROUTER_PORT}"
  echo "  Workers: $worker_csv"
}

stop_router() {
  echo "=== Stopping Router ==="
  $SSH "root@${ROUTER_PUBLIC_IP}" "docker rm -f glm5-dp-router 2>/dev/null" || true
}

wait_healthy() {
  echo "Waiting for all instances to be healthy..."
  local all_ok=false
  for attempt in $(seq 1 120); do
    sleep 10
    all_ok=true
    local status_line="[${attempt}0s]"
    for i in $(seq 1 $(num_instances)); do
      parse_instance "${INSTANCES[$((i-1))]}"
      local code=$($SSH "root@${R0_PUB}" \
        "curl -s -o /dev/null -w '%{http_code}' http://${R0_INT}:${INSTANCE_PORT}/health --max-time 5" 2>/dev/null)
      status_line+=" inst${i}=${code}"
      [[ "$code" != "200" ]] && all_ok=false
    done
    # Router
    local r_code=$(curl -s -o /dev/null -w '%{http_code}' "http://${ROUTER_PUBLIC_IP}:${ROUTER_PORT}/health" --max-time 5 2>/dev/null)
    status_line+=" router=${r_code}"
    echo "$status_line"
    if $all_ok && [[ "$r_code" == "200" ]]; then
      echo "All services healthy!"
      return 0
    fi
  done
  echo "ERROR: Timeout waiting for services."
  return 1
}

check_status() {
  echo "=== Cluster Status ==="
  for i in $(seq 1 $(num_instances)); do
    parse_instance "${INSTANCES[$((i-1))]}"
    local code=$($SSH "root@${R0_PUB}" \
      "curl -s -o /dev/null -w '%{http_code}' http://${R0_INT}:${INSTANCE_PORT}/health --max-time 5" 2>/dev/null)
    local r0_up=$($SSH "root@${R0_PUB}" "docker ps --filter name=$(container_name $i 0) --format '{{.Status}}'" 2>/dev/null)
    local r1_up=$($SSH "root@${R1_PUB}" "docker ps --filter name=$(container_name $i 1) --format '{{.Status}}'" 2>/dev/null)
    echo "Instance $i (${R0_INT}+${R1_INT}): health=${code} rank0=[${r0_up}] rank1=[${r1_up}]"
  done
  local r_code=$(curl -s -o /dev/null -w '%{http_code}' "http://${ROUTER_PUBLIC_IP}:${ROUTER_PORT}/health" --max-time 5 2>/dev/null)
  echo "Router (${ROUTER_INTERNAL_IP}:${ROUTER_PORT}): health=${r_code}"
}

quick_test() {
  echo "=== Quick Throughput Test (16 concurrent, 256 output tokens) ==="
  local start=$(date +%s%N)
  for i in $(seq 1 16); do
    curl -s "http://${ROUTER_PUBLIC_IP}:${ROUTER_PORT}/v1/completions" \
      -H "Content-Type: application/json" \
      -d "{\"model\":\"default\",\"prompt\":\"Explain quantum computing.\",\"max_tokens\":256,\"temperature\":0.7}" \
      --max-time 120 -o /tmp/dp_test_$i.json &
  done
  wait
  local end=$(date +%s%N)
  local elapsed_ms=$(( (end - start) / 1000000 ))

  local total_tokens=0
  local ok=0
  for i in $(seq 1 16); do
    local t=$(python3 -c "import json; d=json.load(open('/tmp/dp_test_$i.json')); print(d['usage']['completion_tokens'])" 2>/dev/null || echo 0)
    total_tokens=$((total_tokens + t))
    [[ "$t" -gt 0 ]] && ok=$((ok + 1))
  done

  echo "  Completed: $ok/16 requests"
  echo "  Total tokens: $total_tokens"
  echo "  Elapsed: ${elapsed_ms}ms"
  python3 -c "print(f'  Throughput: {${total_tokens} / (${elapsed_ms}/1000):.1f} tok/s')"
}

# ── Main ───────────────────────────────────────────────────────────────────
case "${1:-help}" in
  up)
    echo "Deploying $(num_instances) TP=16 instances + router"
    echo ""
    for i in $(seq 1 $(num_instances)); do
      start_instance "$i"
    done
    start_router
    echo ""
    wait_healthy
    ;;
  down)
    stop_router
    for i in $(seq 1 $(num_instances)); do
      stop_instance "$i"
    done
    echo "All stopped."
    ;;
  status)
    check_status
    ;;
  test)
    quick_test
    ;;
  restart)
    $0 down
    sleep 3
    $0 up
    ;;
  *)
    echo "Usage: $0 {up|down|status|test|restart}"
    exit 1
    ;;
esac
