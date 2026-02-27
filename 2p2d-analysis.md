# 2p2d1r Bring-up / Analysis (GLM-5-FP8 + SGLang PD)

Date: 2026-02-27

## Goal / Topology

- "2p2d1r" = PD disaggregation:
  - Prefill cluster: 2 nodes (rank0 + rank1)
  - Decode cluster: 2 nodes (rank0 + rank1)
  - Router: 1 node (OpenAI-compatible entry, PD bootstrap to prefill)
- Model: `GLM-5-FP8`
- Network: RoCE RDMA
- Router: SGLang Router (SMG)

## Current Live Mapping (Public IP -> eth0 10.* -> Role)

Verified by SSH + `ip addr` + `docker ps` on 5 hosts:

- `118.196.12.86` -> `10.0.0.141` -> `glm5-pd-p1` (prefill master / rank0)
- `118.196.64.223` -> `10.0.0.140` -> `glm5-pd-p2` (prefill worker / rank1)
- `118.196.13.9` -> `10.0.0.145` -> `glm5-pd-d1` (decode master / rank0)
- `118.196.12.139` -> `10.0.0.144` -> `glm5-pd-d2` (decode worker / rank1) + `glm5-pd-router` (router)
- `14.103.251.161` -> `10.0.0.146` -> (no `glm5-pd-*` container running; extra node)

## Deployment / Push (parallel-ssh / parallel-scp)

This section documents a reproducible way to "push" the 2p2d1r deployment artifacts to all nodes using pssh tooling.

### Host List

Public hosts (5):

- 118.196.12.139 (d2 + router)
- 118.196.13.9 (d1)
- 14.103.251.161 (extra)
- 118.196.64.223 (p2)
- 118.196.12.86 (p1)

SSH options (as provided by user):

- user: root
- key: `~/.ssh/ssh_private_key`
- StrictHostKeyChecking=no

### Artifacts

Files typically copied to all nodes (host path -> remote path):

- `pd_glm5_pd/pd-start.sh` -> `/mnt/glm5-sglang-2p2d/pd-start.sh`
- `pd_glm5_pd/compose.pd-4node.pd-start.yaml` -> `/mnt/glm5-sglang-2p2d/compose.pd-4node.pd-start.yaml`

(Optional helper scripts):

- `pd_glm5_pd/pd-compile-deep-gemm.sh` -> `/mnt/glm5-sglang-2p2d/pd-compile-deep-gemm.sh`

### Post-push setup (parallel-ssh)

Make scripts executable:

parallel-ssh -i -l root -x "-i ~/.ssh/ssh_private_key -o StrictHostKeyChecking=no" \
  -H "118.196.12.139 118.196.13.9 14.103.251.161 118.196.64.223 118.196.12.86" \
  "chmod +x /mnt/glm5-sglang-2p2d/pd-start.sh /mnt/glm5-sglang-2p2d/pd-compile-deep-gemm.sh || true"

### Start/Stop (docker compose)

Run on the corresponding node:

- p1 node: `docker compose -f /mnt/glm5-sglang-2p2d/compose.pd-4node.pd-start.yaml up -d p1`
- p2 node: `docker compose -f /mnt/glm5-sglang-2p2d/compose.pd-4node.pd-start.yaml up -d p2`
- d1 node: `docker compose -f /mnt/glm5-sglang-2p2d/compose.pd-4node.pd-start.yaml up -d d1`
- d2 node: `docker compose -f /mnt/glm5-sglang-2p2d/compose.pd-4node.pd-start.yaml up -d d2`
- router node (same as d2 here): `docker compose -f /mnt/glm5-sglang-2p2d/compose.pd-4node.pd-start.yaml up -d router`

## Deployment Status (Router / Workers)

- Router entry: `118.196.12.139:8000`
- Health probes (expected):
  - `GET /workers` should show 2 healthy workers:
    - prefill: `http://10.0.0.141:30000`
    - decode: `http://10.0.0.145:30001`
  - `GET /v1/models` should list served model like `"/mnt/GLM-5-FP8"`

## Important Mechanics / Why Some Behaviors Are Expected

- Base URL `GET /` returning 404 is normal (no landing page). Use:
  - `GET /v1/models`
  - `GET /workers`
  - `GET /server_info`

- In PD mode, decode server forces radix cache off (uses chunk cache):
  - `python/sglang/srt/server_args.py` (PD decode handling sets `disable_radix_cache=True`)
  - Consequence: cross-request prefix reuse on decode is limited; throughput/TTFT tuning should focus on batching + KV pool sizing.

- 400 + client-side `TransferEncodingError` / "payload incomplete" is commonly:
  - server returns an early error (400 JSON),
  - client expects a streamed response and fails while parsing.
  - Action: capture server-side error body / logs, or send a non-streaming request to see the real error message.

## Likely Root Causes for Long-Prompt 400s (64k / 200k)

Do NOT override model `context-length` (GLM5 supports 200k+ natively). The common rejection points are instead:

1) KV pool / token pool too small
   - PD prefill and decode both have checks like:
     - `len(origin_input_ids) > max_total_num_tokens` -> abort 400
   - Effective max input length is gated by:
     - `max_req_input_len` (server_info)
   - If `max_req_input_len` < prompt tokens, 64k requests will 400 even if model context supports it.

2) Tokenizer-side validation (context_len)
   - Tokenizer manager validates `input_tokens < context_len` and also `input+max_new_tokens < context_len`.
   - If your client sets `max_new_tokens` too high relative to the model context, it can reject.

3) Client streaming mismatch
   - The server might be returning a non-streaming error payload while the client is parsing stream chunks.

## Incident Notes / Fix Record (2026-02-27)

### Symptom A: Prefill crash-loop (TorchDynamo / piecewise CUDA graph)

Observed on prefill master `glm5-pd-p1` (10.0.0.141:30000): prefill would crash during warmup when piecewise CUDA graph attempted to capture a torch.compile path.

Fix applied:
- Disable piecewise CUDA graph by default:
  - `PREFILL_ENABLE_PIECEWISE_CUDA_GRAPH=0`

### Symptom B: Long warmup / readiness failures (DeepGEMM JIT)

Observed:
- Prefill/decode could take a long time to become ready due to DeepGEMM JIT / kernel warmup.

Fix applied:
- Relax warmup timeout in compose:
  - `SGLANG_WARMUP_TIMEOUT=1800`

### Symptom C: Decode container crash-loop with `Capture cuda graph failed: CUDA error: out of memory`

Observed on decode master `glm5-pd-d1` (10.0.0.145:30001): decode server finished loading weights + KV pool, then started CUDA graph capture and crashed with OOM.

Key log pattern (decode):
- `Memory pool end. avail mem=~9 GB`
- `Capture cuda graph bs [...]` (spec/EAGLE path captured up to a large max bs)
- `Exception: Capture cuda graph failed: CUDA error: out of memory`

Root cause:
- With `mem_fraction_static=0.90` and high `max_running_requests` (previously 256), the KV pool consumed most HBM.
- In speculative/EAGLE mode, decode CUDA graph capture attempts large batch sizes; the additional graph buffers/activations exceeded remaining free memory.

Fix applied:
- Reduce decode-side static memory fraction and concurrency to lower KV pool size and reduce CUDA graph capture max batch:
  - Set (decode only) `MEM_FRACTION_STATIC=0.85`
  - Set (decode only) `MAX_RUNNING_REQUESTS=64`
- After this change, decode CUDA graph capture max bs dropped to 64 and no longer OOM'd; both decode nodes eventually listened on `:30001`.

Implementation detail:
- The overrides were applied only on decode services (d1/d2) via compose service-level `environment:` to avoid impacting prefill.

### Symptom D: Router `/workers` only showed prefill even when decode `:30001` was already listening

Observed:
- Both decode nodes were up and listening (`10.0.0.145:30001`, `10.0.0.144:30001`), and `/health` on decode returned 200.
- Router `/workers` still returned only 1 worker (prefill).

Root cause:
- Router container was not actually restarted; `docker compose up -d router` reported `Running` and `StartedAt` did not change.
- Router kept the old in-memory worker discovery state.

Fix applied:
- Force recreate router container:
  - `docker compose -f /mnt/glm5-sglang-2p2d/compose.pd-4node.pd-start.yaml up -d --force-recreate router`
- After force recreate, router `/workers` correctly showed 2 healthy workers:
  - prefill `http://10.0.0.141:30000`
  - decode `http://10.0.0.145:30001`

### Symptom E: Spec V2 overlap scheduling not taking effect

Observed:
- `SGLANG_ENABLE_SPEC_V2=true` was set, but decode `get_server_info` showed `disable_overlap_schedule=True`.

Root cause:
- In compose, service-level `environment:` blocks on d1/d2 overrode the common environment map and dropped `SGLANG_ENABLE_SPEC_V2`.

Fix applied:
- Refactor compose to use a YAML merge anchor for a shared env map (`x-sglang-env-common`) and re-add it under d1/d2.
- After `--force-recreate d1/d2/router`, decode reported `disable_overlap_schedule=False`.

## Current Runtime Config (as of 2026-02-27)

Source of truth: `pd_glm5_pd/compose.pd-4node.pd-start.yaml` + `pd_glm5_pd/pd-start.sh`.

### Common

- Image: `docker.1ms.run/lmsysorg/sglang:glm5-hopper`
- `network_mode: host`
- `MODEL_PATH=/mnt/GLM-5-FP8`
- PD transfer backend: `mooncake`
- `TP=16`, `NNODES=2`, `DP_SIZE=1`
- Ports:
  - prefill HTTP `30000`
  - decode HTTP `30001`
  - bootstrap `8998`
  - prefill dist `20000`
  - decode dist `20010`
- Speculative decoding (currently enabled):
  - `SPEC_ALGO=EAGLE`
  - `SPEC_NUM_STEPS=3`
  - `SPEC_EAGLE_TOPK=1`
  - `SPEC_NUM_DRAFT_TOKENS=4`
- Timeouts:
  - `SGLANG_WARMUP_TIMEOUT=1800`
  - `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600`
  - `SGLANG_DISAGGREGATION_WAITING_TIMEOUT=600`

### Prefill (p1/p2)

- `MEM_FRACTION_STATIC=0.90`
- `MAX_RUNNING_REQUESTS=256` (global env, but prefill currently only uses it if `PREFILL_MAX_RUNNING_REQUESTS` is set)
- `PREFILL_ENABLE_PIECEWISE_CUDA_GRAPH=0`
- `PREFILL_PIECEWISE_CUDA_GRAPH_MAX_TOKENS=8192` (present but inactive)

### Decode (d1/d2)

- `MEM_FRACTION_STATIC=0.85`
- `MAX_RUNNING_REQUESTS=64`
- `SGLANG_ENABLE_SPEC_V2=true` (effective; decode `disable_overlap_schedule=False`)

### Router

- `ROUTER_DISABLE_CIRCUIT_BREAKER=1`
- `ROUTER_QUEUE_TIMEOUT_SECS=120`

## Current Performance Issue

- 2P2D deployment is stable (both prefill + decode healthy in `/workers`).
- TTFT for short prompts remains high even after enabling Spec V2 overlap scheduling.
- Suspected contributors:
  - speculative/EAGLE first-token flush behavior or extra PD transfer bytes
  - PD handoff overhead (prefill→decode KV + aux + status sync)
  - router non-streaming path (client measures TTFB but request is not actually streaming)

## 2-node vs 4-node (2P2D) Benchmark Snapshot

User-provided summary:

```
┌──────────────┬───────────────┬───────────────┬────────────┐
│ 指标         │ 2 node        │ 4 node (2p2d) │ 变化       │
├──────────────┼───────────────┼───────────────┼────────────┤
│ 输入吞吐     │ 2267.02 tok/s │ 2169.29 tok/s │ ↓ 4.3%     │
│ 输出吞吐     │ 35.42 tok/s   │ 33.90 tok/s   │ ↓ 4.3%     │
│ E2E 延迟     │ 348846 ms     │ 276573 ms     │ ✅ ↓ 20.7% │
│ TTFT 首token │ 220756 ms     │ 268553 ms     │ ❌ ↑ 21.7% │
│ TPOT 每token │ 125.21 ms     │ 7.84 ms       │ ✅ ↓ 93.7% │
│ ITL 间延迟   │ 673.27 ms     │ 40.91 ms      │ ✅ ↓ 94.1% │
│ 并发度       │ 12.07         │ 9.15          │ ↓ 24.2%    │
└──────────────┴───────────────┴───────────────┴────────────┘
```

Notes:
- TTFT / TPOT / ITL likely depend on whether the client used `stream=true` and how the benchmark tool defines each metric.
- The large absolute values (e.g. TTFT ~220s) suggest the benchmark workload is likely very long-context and/or includes significant queueing.

## Throughput Optimization Plan (2026-02-27)

**Goal:** 拉高 2P2D decode 吞吐 (output tokens/s)，同时 TTFT 在可接受范围内.

### Bottleneck Analysis

1. **Decode overlap scheduling 未开启** — EAGLE 投机解码默认禁用了 overlap schedule
   (`disable_overlap_schedule=True`). 但代码中已实现 `event_loop_overlap_disagg_decode`
   (python/sglang/srt/disaggregation/decode.py)，可通过 `SGLANG_ENABLE_SPEC_V2=True` 开启.
   效果：调度与 GPU 执行流水线化，预计 10-30% 吞吐提升.

2. **Decode max_running_requests=128** — token_capacity=421,440 可支撑更高并发，
   提升到 256 能改善 batch 填充率和 GPU 利用率.

3. **Prefill 未开启 piecewise CUDA graph** — 开启后可加速 chunked prefill，降低 TTFT.

### Changes Applied (files modified, pending push)

**compose.pd-4node.pd-start.yaml:**

- `SGLANG_ENABLE_SPEC_V2=true` — 开启 EAGLE Spec V2 + overlap scheduling (decode 侧)
  - 代码路径：`server_args.py` L2401-2408, EAGLE + SPEC_V2 → `disable_overlap_schedule=False`
  - scheduler 选择：`event_loop_overlap_disagg_decode` (流水线化 batch 处理)
  - 与 PD decode 兼容（`disaggregation_decode_enable_offload_kvcache=False` 时无冲突）
- `MAX_RUNNING_REQUESTS=256` (原 128) — 提升 decode 侧并发上限
- `PREFILL_ENABLE_PIECEWISE_CUDA_GRAPH=1` — 开启 prefill 侧 piecewise CUDA graph
- `PREFILL_PIECEWISE_CUDA_GRAPH_MAX_TOKENS=8192` — 对齐 chunked_prefill_size

**pd-start.sh:**

- `MAX_RUNNING_REQUESTS` 默认值从 128 改为 256

### Push & Restart Procedure

```bash
# 1) Push files to all nodes
parallel-scp -l root -O "IdentityFile=$HOME/.ssh/ssh_private_key" -O "StrictHostKeyChecking=no" \
  -H "118.196.12.139 118.196.13.9 14.103.251.161 118.196.64.223 118.196.12.86" \
  pd_glm5_pd/pd-start.sh /mnt/glm5-sglang-2p2d/pd-start.sh

parallel-scp -l root -O "IdentityFile=$HOME/.ssh/ssh_private_key" -O "StrictHostKeyChecking=no" \
  -H "118.196.12.139 118.196.13.9 14.103.251.161 118.196.64.223 118.196.12.86" \
  pd_glm5_pd/compose.pd-4node.pd-start.yaml /mnt/glm5-sglang-2p2d/compose.pd-4node.pd-start.yaml

# 2) Restart decode cluster first (d1 on 118.196.13.9, d2 on 118.196.12.139)
#    On d1 node:
docker compose -f /mnt/glm5-sglang-2p2d/compose.pd-4node.pd-start.yaml up -d d1
#    On d2 node:
docker compose -f /mnt/glm5-sglang-2p2d/compose.pd-4node.pd-start.yaml up -d d2

# 3) Restart prefill cluster (p1 on 118.196.12.86, p2 on 118.196.64.223)
#    On p1 node:
docker compose -f /mnt/glm5-sglang-2p2d/compose.pd-4node.pd-start.yaml up -d p1
#    On p2 node:
docker compose -f /mnt/glm5-sglang-2p2d/compose.pd-4node.pd-start.yaml up -d p2

# 4) Router restart (optional, on 118.196.12.139)
docker compose -f /mnt/glm5-sglang-2p2d/compose.pd-4node.pd-start.yaml up -d router
```

### Post-Restart Verification

```bash
# Check workers healthy
curl http://118.196.12.139:8000/workers

# Verify decode now uses overlap schedule (should show disable_overlap_schedule=false)
curl http://118.196.13.9:30001/get_server_info | python3 -c "
import sys,json; d=json.load(sys.stdin)
si = d['scheduler_info'] if 'scheduler_info' in d else d
for k in ['max_running_requests','disable_overlap_schedule','speculative_algorithm']:
    print(f'{k}: {si.get(k, "N/A")}')"

# Quick throughput smoke test
curl http://118.196.12.139:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"/mnt/GLM-5-FP8","prompt":"Hello","max_tokens":64}'
```

### Expected Outcome vs Baseline

| Metric | Baseline | Expected |
|--------|----------|----------|
| Decode overlap schedule | OFF | ON |
| Decode max_running_requests | 128 | 256 |
| Prefill piecewise CUDA graph | OFF | ON |
| Throughput (output tok/s) | baseline | +15-30% |
| TTFT | baseline | same or better (piecewise CG helps) |

## EAGLE 投机解码分析

EAGLE 使用轻量 draft 模型猜测未来 token，主模型一次 verify 接受多个。当前配置：
`num_steps=3, topk=1, draft_tokens=4`，每次 decode 步骤可产出 2-3 tokens（取决于 acceptance rate）。

**对 PD 模式的特殊影响：** EAGLE 开启时，prefill→decode 的 KV 传输量增大——
不仅传 target model KV cache，还要传 draft model KV cache
（`disaggregation/prefill.py` L145-153: `draft_token_to_kv_pool` 也加入传输）。
这会增加 TTFT，但 decode 吞吐提升 1.5-2.5x，总体收益远大于 TTFT 开销。

## 熔断问题诊断 (2026-02-27)

### 现象

Router 报错：`No available prefill workers (all circuits open or unhealthy)`

测试负载：16 并发，每请求 65,536 tokens input.

### 根因分析

1. **KV pool 容量不足以同时处理所有并发长请求**
   - 16 × 65,536 = 1,048,576 tokens 需求
   - KV pool `token_capacity` = 421,440 tokens
   - 最多同时容纳 `421,440 / 65,536 ≈ 6` 个 65k 请求

2. **Prefill 处理缓慢导致排队**
   - 每个 65k 请求：`65536 / 8192 = 8 个 chunk`，prefill 耗时 10-20 秒
   - 加上 mooncake RDMA 传输 KV（含 draft model KV）又是几秒
   - 16 个请求需要分 2-3 轮处理

3. **Router 熔断器触发**
   - 排队/超时的请求被 router 记为失败
   - 连续 ≥5 次失败（默认 `failure_threshold=10`，但可能被 health check 叠加）→ 熔断器 Open
   - 熔断后 **所有请求** 都被拒绝（包括短 prompt），持续 60 秒

4. **1P1D 拓扑下熔断 = 全挂**
   - 只有 1 个 prefill worker，熔断后无法路由到其他 worker
   - 熔断器本为多 worker 负载均衡设计，在单 worker 下反而有害

### 请求在 router 中的生命周期

```
请求到达 → select_pd_pair()
  → is_available() = is_healthy() && circuit_breaker.can_execute()
  → 全部 false → "No available prefill workers"
```

关键代码 (`pd_router.rs` L798-808)：
```rust
let available_workers = workers.iter()
    .filter(|w| w.is_available())  // is_healthy() + CB.can_execute()
    .collect();
if available_workers.is_empty() {
    return Err("No available {worker_type} workers (all circuits open or unhealthy)");
}
```

### 修复：禁用熔断器 + 增大排队超时

**compose.pd-4node.pd-start.yaml (router service):**

- `ROUTER_DISABLE_CIRCUIT_BREAKER=1`
  - 效果：`failure_threshold = u32::MAX`（约 43 亿），永不触发熔断
  - 请求改为排队等待，而不是被快速拒绝
- `ROUTER_QUEUE_TIMEOUT_SECS=120`（原 60 → 2 分钟）
  - 对 16 并发 65k 场景，最慢一轮可能需要 60+ 秒，2 分钟留足余量

**pd-start.sh (router case):**

- 新增 `ROUTER_DISABLE_CIRCUIT_BREAKER` 环境变量 → `--disable-circuit-breaker`
- 新增 `ROUTER_QUEUE_TIMEOUT_SECS` 环境变量 → `--queue-timeout-secs`

### 禁用熔断的风险评估

| 场景 | 有熔断 | 无熔断 |
|------|--------|--------|
| Worker 过载（当前） | 连续失败→全部拒绝 30s | 排队等待，过载恢复后继续 |
| Worker 真挂 | 快速返回错误 | 卡住直到 queue_timeout (2min) |
| 多 Worker 部分挂 | 自动绕开坏节点 | 仍往坏节点发请求 |

**结论：1P1D 拓扑下禁用熔断是正确的。** 等扩展到多 prefill/多 decode 时再启用。

## 所有待推送改动汇总 (2026-02-27)

### compose.pd-4node.pd-start.yaml

| 改动 | 原值 | 新值 | 影响范围 |
|------|------|------|----------|
| `PREFILL_ENABLE_PIECEWISE_CUDA_GRAPH` | 未设置 | 1 | prefill |
| `PREFILL_PIECEWISE_CUDA_GRAPH_MAX_TOKENS` | 未设置 | 8192 | prefill |
| `SGLANG_ENABLE_SPEC_V2` | 未设置 | true | all (decode 主要受益) |
| `MAX_RUNNING_REQUESTS` | 128 | 256 | decode |
| `ROUTER_DISABLE_CIRCUIT_BREAKER` | 未设置 | 1 | router |
| `ROUTER_QUEUE_TIMEOUT_SECS` | 60 (default) | 120 | router |

### pd-start.sh

| 改动 | 说明 |
|------|------|
| `MAX_RUNNING_REQUESTS` 默认值 128→256 | decode 侧并发上限 |
| 新增 `ROUTER_DISABLE_CIRCUIT_BREAKER` 支持 | `--disable-circuit-breaker` |
| 新增 `ROUTER_QUEUE_TIMEOUT_SECS` 支持 | `--queue-timeout-secs` |

### 推送 + 重启（全量重启）

```bash
# 1) Push (use scp loop as fallback if parallel-scp has issues)
HOSTS="118.196.12.139 118.196.13.9 14.103.251.161 118.196.64.223 118.196.12.86"
for h in $HOSTS; do
  scp -i ~/.ssh/ssh_private_key -o StrictHostKeyChecking=no \
    pd_glm5_pd/pd-start.sh root@$h:/mnt/glm5-sglang-2p2d/pd-start.sh &
  scp -i ~/.ssh/ssh_private_key -o StrictHostKeyChecking=no \
    pd_glm5_pd/compose.pd-4node.pd-start.yaml root@$h:/mnt/glm5-sglang-2p2d/compose.pd-4node.pd-start.yaml &
done
wait

# 2) Restart decode (d1: 118.196.13.9, d2: 118.196.12.139)
# 3) Restart prefill (p1: 118.196.12.86, p2: 118.196.64.223)
# 4) Restart router (118.196.12.139)
```