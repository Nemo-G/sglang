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

## Current Live Mapping (Public IP -> Internal IP -> Host -> Container) (updated 2026-03-11)

Verified by SSH + `ip addr` + `docker ps` on current GLM5 nodes:

- Group 1
  - `14.103.197.243` -> `10.0.0.39` -> `codely-h20-05` -> `sglang-head`
  - `14.103.250.191` -> `10.0.0.41` -> `codely-h20-04` -> `sglang-worker`
- Group 2
  - `118.196.12.86` -> `10.0.0.141` -> `codely-h20-13` -> `sglang-head`
  - `118.196.64.223` -> `10.0.0.140` -> `codely-h20-12` -> `sglang-worker`
- Group 3
  - `118.196.13.9` -> `10.0.0.145` -> `codely-h20-10` -> `sglang-head`
  - `118.196.12.139` -> `10.0.0.144` -> `codely-h20-09` -> `sglang-worker`
- Group 4
  - `14.103.249.99` -> `10.0.0.43` -> `codely-h20-06` -> `glm-head`
  - `14.103.252.188` -> `10.0.0.42` -> `codely-h20-07` -> `glm-worker`

Spare node:
- `14.103.251.161` -> `10.0.0.146` -> `codely-h20-11` -> (no `glm5/sglang/router` container)

## Deployment / Push (parallel-ssh / parallel-scp)

This section documents a reproducible way to "push" the 2p2d1r deployment artifacts to all nodes using pssh tooling.

### Host List

Public hosts for current 4-group GLM5 deployment (8 + 1 spare):

- 14.103.197.243 (group1 head, `sglang-head`)
- 14.103.250.191 (group1 worker, `sglang-worker`)
- 118.196.12.86 (group2 head, `sglang-head`)
- 118.196.64.223 (group2 worker, `sglang-worker`)
- 118.196.13.9 (group3 head, `sglang-head`)
- 118.196.12.139 (group3 worker, `sglang-worker`)
- 14.103.249.99 (group4 head, `glm-head`)
- 14.103.252.188 (group4 worker, `glm-worker`)
- 14.103.251.161 (spare)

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


---


## 最新问题总结（TTFT 高 & 2P2D 吞吐未接近 2x）(2026-02-27)


### 现象（可复现）


同一个短请求（`prompt="hi"`, `max_tokens=16`, `stream=true`）：


- **经 Router (PD path)**：`ttfb ~11–12s`

- **直连 Prefill**：`ttfb ~15ms`

- **直连 Decode**：`ttfb ~16ms`


结论：prefill/decode 单机 compute 并不慢，**~12s 的延迟几乎全部发生在“经 Router 的 PD 路径”（router 本身 / 或 PD handoff 等待）**。


同时：2-node vs 2p2d benchmark 表现为 **TPOT/ITL 大幅变好，但 TTFT 更差、并发下降、总体吞吐没有接近 2x**。


### 已做的关键尝试 / 修复（对齐“配置是否真的生效”）


1) **Decode CUDA graph capture OOM**

- 通过降低 decode `MEM_FRACTION_STATIC=0.85` + `MAX_RUNNING_REQUESTS=64` 解决。

- 解释：KV pool + spec/EAGLE graph capture 额外 buffer 导致 OOM。


2) **Spec V2 overlap scheduling 实际未生效**

- 根因：compose service env 覆盖导致 `SGLANG_ENABLE_SPEC_V2` 丢失。

- 修复：用 YAML anchor 合并 common env。

- 验证：decode `/get_server_info` 显示 `disable_overlap_schedule=False`。


3) **Router /workers 缺 decode**

- 根因：router 容器没有真正重启，worker registry 状态旧。

- 修复：`docker compose ... up -d --force-recreate router`。

- 验证：`/workers` 看到 prefill + decode 都 healthy。


4) **EAGLE & 并发参数 A/B（并确认实际生效）**

- 做过 decode-only：`SPEC_ALGO=none`、`MAX_RUNNING_REQUESTS=128`（并设置 `DECODE_CUDA_GRAPH_MAX_BS=128`），通过 `/get_server_info` 确认生效。

- 做过 prefill+decode 对齐：prefill 也设 `SPEC_ALGO=none` + `PREFILL_MAX_RUNNING_REQUESTS=128`，确认生效。

- 最后恢复：prefill+decode 都开 EAGLE，并保守并发 64；均通过 `/get_server_info` 确认。


5) **Router 熔断/健康检查导致“短请求也被拒绝/排队异常”**

- 观察到单 worker 情况下熔断器会把系统“熔断到全挂”。

- 已支持/写入参数：禁用熔断、放宽队列超时、放宽健康检查阈值/timeout。


### 当前最可能的根因假设（需实验定位）


> 关键矛盾：直连 prefill/decode 都快，但经 router 的 PD path 首 token 很慢。


假设 H1（Router 侧）：

- router 选择 worker / bootstrap room 创建 / retry / health check 等逻辑导致长等待（例如隐式重试、worker 视图不一致、room 创建阻塞）。


假设 H2（PD handoff 侧）：

- decode 在拿到 bootstrap 信息后，**等待 prefill 发送 KV / 状态同步**，或者 mooncake transfer 发生阻塞/超时/重传；router 自身并未卡住，但“首 token 不能出”。


假设 H3（Spec/EAGLE 侧）：

- EAGLE 在 PD 模式下会额外传 draft KV（prefill→decode），对 TTFT 施加额外传输；但“12s”更像等待/超时，不像纯带宽问题。


### 下一步计划（必须能把 12s 拆开）


1) **绕过 Router，直接复现 PD 路径（router-mimic）**

- 目标：判断 12s 是 router 造成，还是 decode 等 KV/状态造成。

- 方法：构造带 `bootstrap_*` 字段的请求，**并行**发给 prefill + decode（模拟 router 的双发/握手），测：

  - decode 端从 HTTP 建连到 SSE 第一条 `data:` 的时间（first-byte）

  - prefill 端处理耗时

- 结果判读：

  - 若 router-mimic 下 decode 仍然 ~12s 才出首 token → 更偏 PD handoff / transfer / polling。

  - 若 router-mimic 明显变快 → router 侧排队/worker 选择/重试/健康检查/room 管理。


2) **打通请求级关联（router request_id ↔ worker 日志）**

- 目标：把 12s 定位到 router 内部阶段（队列、dispatch、等待、重试）或 decode 内部阶段（等待 bootstrap / 等待 kv / polling）。

- 手段：抓 router log 中同一 request_id 的 start/finish，必要时开启更细日志级别（若支持）。


3) **Router 参数实验（定性“是不是重试/健康检查/队列导致”）**

- 实验建议（每次只改 1-2 个变量，且用 `/get_server_info` + `/workers` 校验生效）：

  - 临时禁用/放宽 health check（timeout/threshold/interval）

  - 临时禁用 retry（若有）

  - 改 routing policy（从 cache_aware 换成更简单策略）


4) **PD transfer / decode waiting 相关参数实验**

- 若定位在 decode 等待 KV：

  - 检查 mooncake 线程数/ RDMA/错误率（KVTransferError）

  - 调 decode polling interval（如 `--disaggregation-decode-polling-interval`）

  - 观察 waiting timeout（当前 `SGLANG_DISAGGREGATION_WAITING_TIMEOUT=600`）下是否发生长等待接近超时。


5) **吞吐未 2x 的验证路线（避免“看起来快但被饿死”）**


- 用同一负载分别测：prefill 利用率、decode 利用率、有效并发（router 侧 queue depth / worker batch size）。


- 重点确认是否存在：decode 很快但长期空转（被 prefill/starvation 限制），或 router 端并发未真正打上去（max_running_requests 未生效/队列超时/熔断/健康检查抖动）。



### Router-mimic 实验（绕过 router 复现 PD handoff）



目的：把「12s 的 TTFB」拆成两段：


- router 自身造成的等待（选择/重试/队列/健康检查/room 创建等）


- PD handoff 造成的等待（decode 等待 KV/状态、mooncake 传输、polling interval 等）



#### 字段约定（与 router 注入一致）



在 SGLang / sgl-model-gateway 测试里，PD 所需字段名为：


- `bootstrap_host`


- `bootstrap_port`


- `bootstrap_room`



并且在 `http_server.py` 的 PD warmup 里也会注入 `bootstrap_host` + `bootstrap_room`（`bootstrap_port` 在部分路径可选）。



#### 脚本



已新增脚本：`pd_glm5_pd/router-mimic.sh`

本机（`/home/nemo/sglang` 这台）实测：**无法直连 10.0.0.141:30000 / 10.0.0.145:30001（3s connect timeout）**。
- 本机网段：`10.86.96.0/22`，路由表无 `10.0.0.0/8` 路由。
- 但可访问公网：`curl http://118.196.12.139:8000/workers` 正常。
- 因此 router-mimic 需要在 router 节点（118.196.12.139）或同 VPC/内网可达节点执行。



用法示例（**必须在能访问 10.0.0.x 内网的机器上执行**，通常是 `glm5-pd-router` / `glm5-pd-d2` 所在节点）：




```bash



PREFILL_URL=http://10.0.0.141:30000 \



DECODE_URL=http://10.0.0.145:30001 \



BOOTSTRAP_HOST=10.0.0.141 \



BOOTSTRAP_PORT=8998 \



PROMPT=hi MAX_NEW_TOKENS=16 \



./pd_glm5_pd/router-mimic.sh



```




如果你当前机器 **无法路由到 10.0.0.0/8**（常见现象：`curl 10.0.0.145:30001` 连接超时），需要：




- 方式 A：SSH 到 router 节点执行（推荐）：



  - `ssh -i ~/.ssh/ssh_private_key root@118.196.12.139` 然后在远端跑上面的命令。



- 方式 B：临时用公网 IP 直连（仅用于“连通性验证”，不等价于 PD router-mimic 因为 bootstrap_host 仍建议用内网 IP）：




```bash



PREFILL_URL=http://118.196.12.86:30000 \



DECODE_URL=http://118.196.13.9:30001 \



BOOTSTRAP_HOST=10.0.0.141 \



BOOTSTRAP_PORT=8998 \



PROMPT=hi MAX_NEW_TOKENS=16 \



./pd_glm5_pd/router-mimic.sh



```




输出关注点：


- `prefill_total_ms=...`


- `decode_first_data_ms=...`（decode SSE 中第一条以 `data:` 开头的行）



#### 判读




- 若 `decode_first_data_ms` 仍然接近 11–12s：



  - 更可能是 PD handoff / mooncake transfer / decode polling 等（H2）。



- 若 `decode_first_data_ms` 明显小于 1s，但经 router 仍然 11–12s：



  - 更可能是 router 行为（H1：队列/重试/健康检查/room 创建/worker registry 抖动）。



- 若脚本直接显示连接超时（`curl: (28) Connection timed out ...`）：



  - 优先检查“执行节点是否能访问 10.0.0.x”，以及 worker 是否对公网暴露。




### 下一轮 A/B 实验矩阵（建议顺序）



前提：每次改动后，必须 **强制重建相关容器**，并用 `/get_server_info` + `/workers` 校验参数确实生效。



1) 先固定并复现（当前基线）：EAGLE=on，prefill/decode `max_running_requests=64`。


2) 关 EAGLE（两侧一起关）：`SPEC_ALGO=none`，并保持并发不变 → 观察 TTFT 是否显著下降。


3) 调并发：`max_running_requests=64 → 128`（prefill 用 `PREFILL_MAX_RUNNING_REQUESTS`，decode 用 `MAX_RUNNING_REQUESTS`/`--max-running-requests`）


   - 同时注意 decode CUDA graph capture OOM 风险（必要时配合 `DECODE_CUDA_GRAPH_MAX_BS`）。



### “配置是否生效” Checklist（每次实验必做）



- router：


  - `curl http://<router>:8000/workers`（prefill/decode 都必须 healthy）


  - 如变更 router 环境/参数：必须 `docker compose ... up -d --force-recreate router`


- prefill：


  - `curl http://<p1>:30000/get_server_info` 检查：


    - `speculative_algorithm`


    - `max_running_requests`


- decode：


  - `curl http://<d1>:30001/get_server_info` 检查：


    - `speculative_algorithm`


    - `max_running_requests`


    - `disable_overlap_schedule`（期望 `False`）


    - `cuda_graph_max_bs`（若调整过）


## 根因定位：Mooncake RDMA 跨网络传输失败 (2026-02-28)

### 诊断过程

1) 经 Router 发短请求 (`prompt="hi"`, `max_tokens=16`, `stream=true`)：
   - TTFT = **11.6s**（`time_starttransfer=11.613s`），稳定复现
   - Router 日志中每个请求 latency 都在 11.5-12.1s

2) 直连 Prefill/Decode 均正常（~15ms），排除 compute 问题

3) **Prefill p1 日志发现大量 Mooncake RDMA 传输错误：**

```
E0227 18:41:11 worker_pool.cpp:297] Worker: Process failed for slice
  (opcode: 1, local_nic: mlx5_0, peer_nic: 10.0.0.145:15316@mlx5_1,
   retry_cnt: 0): transport retry counter exceeded
E0227 18:41:11 ... local_nic: mlx5_2, peer_nic: 10.0.0.145:15444@mlx5_0 ...
E0227 18:41:15 ... retry_cnt: 1 ... transport retry counter exceeded
E0227 18:41:19 ... retry_cnt: 2 ... transport retry counter exceeded
```

   - Transfer throughput: **1.24 MB/s → 0.00 MB/s**（应为 GB/s 级别）
   - 3 轮 retry，每轮 ~3.7s，合计 ~11s ≈ 观测到的 TTFT

### 网络拓扑分析

通过 `ibstat` + `ibv_devinfo` + `ip addr` 确认 5 个 NIC 的角色：

| NIC | 设备 | 速率 | MTU | p1 IP | d1 IP | 网络 |
|-----|------|------|-----|-------|-------|------|
| mlx5_0 (eth0) | MT4126 | **200G** | **1024** | 10.0.0.141 | 10.0.0.145 | 管理网 |
| mlx5_1 (eth1) | MT41692 | **400G** | **4096** | 26.113.7.66 | 26.113.7.34 | RDMA |
| mlx5_2 (eth2) | MT41692 | **400G** | **4096** | 26.113.7.74 | 26.113.7.42 | RDMA |
| mlx5_3 (eth3) | MT41692 | **400G** | **4096** | 26.113.5.66 | 26.113.5.34 | RDMA |
| mlx5_4 (eth4) | MT41692 | **400G** | **4096** | 26.113.5.74 | 26.113.5.42 | RDMA |

**mlx5_0** 是管理网卡（200G, MTU 1024, 10.0.0.x），**mlx5_1-4** 是 RDMA 高速网卡（400G, MTU 4096, 26.x）。

### 跨集群 RDMA 连通性验证

从 p1 ping d1 的 RDMA NIC 全部可达：
```
p1 → d1 eth1 (26.113.7.34): 0.134ms  ✅
p1 → d1 eth2 (26.113.7.42): 0.083ms  ✅
p1 → d1 eth3 (26.113.5.34): 0.122ms  ✅
p1 → d1 eth4 (26.113.5.42): 0.094ms  ✅
```

### 失败机制

当前 `IB_DEVICES=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4` 包含了管理网卡 mlx5_0。
Mooncake transfer engine 尝试所有 local_nic × peer_nic 组合：

- `mlx5_0 (10.0.0.x) → mlx5_1 (26.x)`：**跨网络不可达** → transport retry
- `mlx5_2 (26.x) → mlx5_0 (10.0.0.x)`：**跨网络不可达** → transport retry
- 仅 `mlx5_0 ↔ mlx5_0` 可达但 MTU 1024 性能极差

每次 retry 超时 ~3.7s × 3 轮 ≈ **11s TTFT 开销**。

### 各节点完整 IP 映射

```
Prefill p1 (118.196.12.86):
  eth0/mlx5_0: 10.0.0.141/24   (管理)
  eth1/mlx5_1: 26.113.7.66/29  (RDMA)
  eth2/mlx5_2: 26.113.7.74/29  (RDMA)
  eth3/mlx5_3: 26.113.5.66/29  (RDMA)
  eth4/mlx5_4: 26.113.5.74/29  (RDMA)

Prefill p2 (118.196.64.223):
  eth0/mlx5_0: 10.0.0.140/24   (管理)
  eth1/mlx5_1: 26.113.6.242/29 (RDMA)
  eth2/mlx5_2: 26.113.6.250/29 (RDMA)
  eth3/mlx5_3: 26.113.4.242/29 (RDMA)
  eth4/mlx5_4: 26.113.4.250/29 (RDMA)

Decode d1 (118.196.13.9):
  eth0/mlx5_0: 10.0.0.145/24   (管理)
  eth1/mlx5_1: 26.113.7.34/29  (RDMA)
  eth2/mlx5_2: 26.113.7.42/29  (RDMA)
  eth3/mlx5_3: 26.113.5.34/29  (RDMA)
  eth4/mlx5_4: 26.113.5.42/29  (RDMA)

Decode d2 + Router (118.196.12.139):
  eth0/mlx5_0: 10.0.0.144/24   (管理)
  eth1/mlx5_1: 26.113.96.178/29 (RDMA)
  eth2/mlx5_2: 26.113.96.186/29 (RDMA)
  eth3/mlx5_3: 26.113.98.178/29 (RDMA)
  eth4/mlx5_4: 26.113.98.186/29 (RDMA)
```

### 修复

**分离 NCCL 和 Mooncake 的 IB 设备配置：**

- 第一次尝试：简单将 `IB_DEVICES` 从 `mlx5_0,...,mlx5_4` 改为 `mlx5_1,...,mlx5_4`
  - 结果：**NCCL 初始化失败**（`ncclCommInitRank: internal error`），因为 `NCCL_IB_HCA` 也引用 `IB_DEVICES`，
    NCCL 节点间 TP 通信需要 mlx5_0（10.0.0.x 管理网，节点间 TP 对等连接走此网络）

- 最终方案：新增 `MOONCAKE_IB_DEVICES` 环境变量，与 `IB_DEVICES` 分离：
  - `IB_DEVICES=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4` → `NCCL_IB_HCA`（NCCL TP 通信）
  - `MOONCAKE_IB_DEVICES=mlx5_1,mlx5_2,mlx5_3,mlx5_4` → `--disaggregation-ib-device`（mooncake PD KV 传输）

**修改的文件：**

1. `pd-start.sh`:
   - 新增 `MOONCAKE_IB_DEVICES` 变量（默认 `mlx5_1,mlx5_2,mlx5_3,mlx5_4`）
   - `--disaggregation-ib-device` 使用 `$MOONCAKE_IB_DEVICES` 而非 `$IB_DEVICES`
   - `NCCL_IB_HCA` 继续使用 `$IB_DEVICES`（包含 mlx5_0）

2. `compose.pd-4node.pd-start.yaml`:
   - `IB_DEVICES` 恢复为 `mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4`
   - 新增 `MOONCAKE_IB_DEVICES: mlx5_1,mlx5_2,mlx5_3,mlx5_4`

**预期效果：**
- 消除所有跨网络 RDMA 失败和 retry 开销
- Mooncake 从 200G/MTU-1024 (mlx5_0) 升级到 400G/MTU-4096 (mlx5_1-4)
- NCCL 不受影响（继续使用所有 5 张 NIC）
- TTFT 从 ~11.6s 降至 <1s，吞吐接近理论 2x

### 验证结果 (2026-02-28)

修复后 3 次短请求 TTFT 测试（经 Router，`stream=true`）：

```
Test 1: prompt="hi"            → ttfb=0.570s  (was 11.6s, ↓ 95%)
Test 2: prompt="hello world"   → ttfb=1.238s  (↓ 89%)
Test 3: prompt="What is 1+1?"  → ttfb=0.890s  (↓ 92%)
```

Prefill 日志确认：
- **0 个 `transport retry` 错误**（修复前每请求 ~15-30 个）
- Transfer throughput: 2.48 MB/s（稳定，无 0.00 MB/s 停滞）
- 所有请求 200 OK，无失败

注：2.48 MB/s 吞吐相对 400G 带宽仍很低，因为短 prompt KV cache 很小（几 KB）。
长 prompt 场景下 KV 传输量大，预计吞吐会显著更高。

### 完整 TTFT 对比（修复前 vs 修复后）

连接 warm 后稳定测试（经 Router, `stream=true`, `max_tokens=8`, 请求间隔 3s）：

```
┌────────────┬────────────┬────────────┬────────────┐
│ Prompt 长度 │ 修复前      │ 修复后      │ 变化       │
├────────────┼────────────┼────────────┼────────────┤
│ ~15 tok    │ ~11.6s     │ 0.349s     │ ↓ 97%      │
│ ~100 tok   │ ~11.6s     │ 0.337s     │ ↓ 97%      │
│ ~500 tok   │ ~11.6s     │ 0.344s     │ ↓ 97%      │
│ ~1k tok    │ ~11.6s     │ 0.349s     │ ↓ 97%      │
│ ~2k tok    │ ~11.6s     │ 0.364s     │ ↓ 97%      │
│ ~4k tok    │ ~12-13s    │ 1.312s     │ ↓ 89%      │
│ ~8k tok    │ ~12-14s    │ 2.506s     │ ↓ 80%      │
│ ~16k tok   │ ~15-20s    │ 9.021s     │ ↓ 50%      │
└────────────┴────────────┴────────────┴────────────┘
```

- 2k 以下：TTFT < 0.4s，基本不受 prompt 长度影响，瓶颈为 PD handoff 固定开销
- 4k+：TTFT 随 prompt 长度增长，主要是 prefill compute + KV transfer（4 × 400G RDMA，实测 ~194 MB/s 聚合）
- 16k：9s，其中大部分是 chunked prefill 计算（8192 chunk × 2 轮）+ KV 传输

### 首次请求 warmup 效应

首次对新 prompt pattern 发请求时，mooncake RDMA QP 连接尚未建立，需额外 2-3s（建 QP、地址解析等）。
连续请求后 QP 复用，TTFT 稳定在正常水平。生产环境下可考虑：
- 预热请求（系统启动后发几个空请求 warm RDMA 连接）
- 或接受首个请求稍慢

---

## 吞吐分析 (2026-02-28)

### 问题：改动后 benchmark 吞吐下降

用户 benchmark：16 × 65k input tokens, ~1024 output tokens, rate=2.0

**原配置 (bda5aba19: "decode no EAGLE 128 req") → 33.9 tok/s output**
**我的改动 (a6b061834) → 30.91 tok/s output — 变差了！**

### 原因分析

#### 关键配置差异

| 参数 | 原配置 (33.9 tok/s) | 错误改动 (30.91 tok/s) |
|------|---------------------|----------------------|
| Decode SPEC_ALGO | **none** | EAGLE |
| Decode MAX_RUNNING_REQUESTS | **128** | 64 |
| Decode CUDA_GRAPH_MAX_BS | **128** | 64 |
| Prefill MAX_RUNNING_REQUESTS | 256 (default) | 64 |
| MOONCAKE_IB_DEVICES | 无（和IB_DEVICES一样） | mlx5_1-4 (新增) |

#### 三个错误：

1. **Decode 恢复了 EAGLE**：原配置明确 `SPEC_ALGO=none`。EAGLE 在 decode 端增加 draft model forward + tree attention 开销，对吞吐有害。
2. **MAX_RUNNING_REQUESTS 砍半**：128→64 降低了批处理容量。
3. **EAGLE prefill + none decode 不兼容**：mooncake 传输时 `dst_kv_ptrs[layer_id]` IndexError — prefill 有 draft model 的 KV 层，decode 没有，层数不匹配导致崩溃。

#### 一个正确改动（保留）：

- **MOONCAKE_IB_DEVICES 分离**：修复了 RDMA 跨网络问题，TTFT 从 11.6s→0.35s

### 修复后配置

```yaml
# 公共默认
SPEC_ALGO: none            # 全节点一致，避免层数不匹配
MOONCAKE_IB_DEVICES: mlx5_1,mlx5_2,mlx5_3,mlx5_4  # 修复 RDMA

# Decode 覆盖
SPEC_ALGO: none
MEM_FRACTION_STATIC: 0.85
MAX_RUNNING_REQUESTS: 128
DECODE_CUDA_GRAPH_MAX_BS: 128
```

### 修复后验证 (2026-02-28 03:47-03:49)

短 prompt 并发吞吐测试（非 65k 长 prompt）：

```
┌──────────┬──────────┬──────────────┬──────────────┐
│ 并发数    │ 总 tokens│ 总耗时       │ 输出吞吐      │
├──────────┼──────────┼──────────────┼──────────────┤
│ 8        │ 2,048    │ 13.8s        │ ~148 tok/s   │
│ 16       │ 7,410    │ 29.9s        │ ~248 tok/s   │
└──────────┴──────────┴──────────────┴──────────────┘
```

Decode batch logs 确认：
- 8 并发: 183 tok/s
- 13 并发: 233 tok/s
- CUDA graph: True

### 用户 65k benchmark 吞吐 33.9 tok/s 的本质

33.9 tok/s 并非 decode 速率，而是 **总输出 / 总时间**：

```
总输入 = 16 × 65,536 = 1,048,576 tokens
Prefill 处理速率 ≈ 2,170 tok/s input
Prefill 总耗时 ≈ 1,048,576 / 2,170 ≈ 483s（≈ benchmark duration）
输出 tokens = 16,384
"输出吞吐" = 16,384 / 483 ≈ 33.9 tok/s
```

**99% 时间花在 prefill**，decode 只是在等 prefill 把 KV 传过来。

### 吞吐提升方向

对于 65k 长 prompt workload，瓶颈是 prefill compute：

1. ~~**开启 piecewise CUDA graph**~~: NSA attention backend 不兼容 torch.compile，capture 时 graph break 导致 crash
2. **增大 chunked_prefill_size**: 8192→16384（已部署），减少 50% 调度轮次
3. **增大 max_prefill_tokens**: 16384→32768（已部署），允许更多 batching

### 根本问题：2P2D 在 prefill-heavy workload 下 = 2 节点

```
2P2D (4 nodes):  2 prefill nodes (TP=16) + 2 decode nodes (TP=16, 空闲)
                 → prefill 算力 = 2 节点 baseline → 吞吐 ≈ baseline

DP=2 (4 nodes):  2 × TP=16 独立实例
                 → 吞吐 ≈ 2× baseline
```

PD 分离对 65k input workload 完全无益 — decode 节点 99% 时间空闲。
唯一适用场景是 TTFT 优先的在线交互（短 prompt 0.35s TTFT）。

---

## DP=N 部署方案 (2026-02-28)

### 目标

8-10 个 H20 节点（每节点 8 卡），GLM-5-FP8 需要 TP=16（2 节点），最大化吞吐。

### 架构

```
N instances × TP=16 (2 nodes each) + 1 SGLang Router (load balancer)

┌─────────┐
│  Router  │ (cache_aware policy)
└──┬──┬──┬─┘
   │  │  │
┌──▼┐┌▼──┐┌▼──┐
│I1 ││I2 ││I_N│  每个 = 2 nodes, TP=16, 独立 serve
└───┘└───┘└───┘
```

### 节点分配

| Nodes | Instances | 预期吞吐 |
|-------|-----------|----------|
| 4     | DP=2      | ~70 tok/s |
| 6     | DP=3      | ~105 tok/s |
| 8     | DP=4      | ~140 tok/s |
| 10    | DP=5      | ~175 tok/s |

### 部署脚本

`pd_glm5_pd/dp-deploy.sh` — 一键部署/停止/测试

```bash
# 编辑 INSTANCES 数组添加节点对
./dp-deploy.sh up      # 启动所有实例 + router
./dp-deploy.sh status  # 检查健康状态
./dp-deploy.sh test    # 快速吞吐测试
./dp-deploy.sh down    # 停止所有
```