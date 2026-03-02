# GLM-5-FP8 2Node TP=16 DP=N Deployment

## Current Live State (2026-02-28)

### Instance 1 — Reference (原始配置)

- Head: codely-h20-05 (14.103.197.243 / 10.0.0.39)
- Worker: codely-h20-04 (14.103.250.191 / 10.0.0.41)
- HTTP: `http://10.0.0.39:8000`
- Status: **healthy**

脚本位置（节点上）: `/mnt/sglang/start-head.sh`, `/mnt/sglang/start-worker.sh`

```bash
python -m sglang.launch_server \
  --model-path /mnt/GLM-5-FP8 \
  --tensor-parallel-size 16 --nnodes 2 --node-rank 0 \
  --dist-init-addr 10.0.0.39:20000 \
  --tool-call-parser glm47 --reasoning-parser glm45 \
  --speculative-algorithm EAGLE --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --mem-fraction-static 0.9 \
  --enable-metrics --host 0.0.0.0 --port 8000
```

Docker env: `CUDA_VISIBLE_DEVICES=0-7`, `NCCL_SOCKET_IFNAME=eth0`, `GLOO_SOCKET_IFNAME=eth0`
无 SPEC_V2, 无 DeepGEMM 缓存, 无 NCCL_IB_HCA

实际生效参数 (get_server_info):
- max_running_requests: **48** (EAGLE 默认)
- disable_overlap_schedule: **True** (无 SPEC_V2)
- chunked_prefill_size: **8192** (H20 默认)
- max_prefill_tokens: **16384** (默认)
- max_total_num_tokens: ~421k
- kv_cache_dtype: bfloat16

### Instance 2 — 优化版 (A/B 测试中)

- Head: codely-h20-13 (118.196.12.86 / 10.0.0.141)
- Worker: codely-h20-12 (118.196.64.223 / 10.0.0.140)
- HTTP: `http://10.0.0.141:8000`
- Status: **healthy**

脚本位置（本地）: `pd_glm5_pd/start-head.sh`, `pd_glm5_pd/start-worker.sh`
脚本位置（节点上）: `/mnt/sglang/start-head.sh`, `/mnt/sglang/start-worker.sh`
Compose 文件: `pd_glm5_pd/compose.dp.yaml` → 节点上 `/mnt/sglang/compose.dp.yaml`

#### start-head.sh (rank 0)

```bash
#!/bin/bash
set -euo pipefail

MODEL_PATH="/mnt/GLM-5-FP8"
DIST_INIT_ADDR="${DIST_INIT_ADDR:?must set DIST_INIT_ADDR=<head_ip>:<port>}"
NNODES=2
NODE_RANK=0
TP=16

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
  --mem-fraction-static 0.85 \
  --max-running-requests 32 \
  --chunked-prefill-size 16384 \
  --max-prefill-tokens 32768 \
  --num-continuous-decode-steps 2 \
  --enable-metrics \
  --host 0.0.0.0 \
  --port 8000
```

#### start-worker.sh (rank 1)

与 start-head.sh 相同，仅 `NODE_RANK=1`。

#### compose.dp.yaml (Docker Compose)

```yaml
x-sglang-env: &sglang-env
  CUDA_VISIBLE_DEVICES: 0,1,2,3,4,5,6,7
  NCCL_SOCKET_IFNAME: eth0
  GLOO_SOCKET_IFNAME: eth0
  NCCL_IB_HCA: mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4
  NCCL_DEBUG: WARN
  SGLANG_ENABLE_SPEC_V2: "true"
  SGLANG_ENABLE_JIT_DEEPGEMM: "true"
  SGLANG_JIT_DEEPGEMM_PRECOMPILE: "false"
  SGLANG_JIT_DEEPGEMM_FAST_WARMUP: "true"
  SGLANG_DG_CACHE_DIR: /mnt/deep_gemm_cache
  SGLANG_WARMUP_TIMEOUT: "1800"
  DIST_INIT_ADDR: ${DIST_INIT_ADDR:?set DIST_INIT_ADDR=<head_internal_ip>:20000}

# image: docker.1ms.run/lmsysorg/sglang:glm5-hopper
# network_mode: host, privileged, shm_size 100g, all GPUs, /mnt:/mnt
```

启动命令:
```bash
# Head (h20-13):
DIST_INIT_ADDR=10.0.0.141:20000 docker compose -f /mnt/sglang/compose.dp.yaml up -d sglang-head
# Worker (h20-12):
DIST_INIT_ADDR=10.0.0.141:20000 docker compose -f /mnt/sglang/compose.dp.yaml up -d sglang-worker
```

实际生效参数 (get_server_info):
- max_running_requests: **32**
- disable_overlap_schedule: **False** (SPEC_V2 生效)
- chunked_prefill_size: **16384**
- max_prefill_tokens: **32768**
- num_continuous_decode_steps: **2**
- mem_fraction_static: **0.85**
- max_total_num_tokens: **370752**
- speculative_algorithm: EAGLE
- kv_cache_dtype: bfloat16
- nsa_prefill_backend: flashmla_sparse
- nsa_decode_backend: fa3
- cuda_graph_max_bs: 512

#### Instance 2 vs Instance 1 对比

| 参数 | Instance 1 (Reference) | Instance 2 (优化) | 变化 |
|------|----------------------|-------------------|------|
| max_running_requests | 48 (EAGLE default) | 32 | ↓ (保守，防 OOM) |
| disable_overlap_schedule | True | **False** | GPU/CPU 流水线化 |
| chunked_prefill_size | 8192 | **16384** | 65k: 8轮→4轮 |
| max_prefill_tokens | 16384 | **32768** | prefill batching ×2 |
| num_continuous_decode_steps | 1 | **2** | 减少调度开销 |
| mem_fraction_static | 0.90 | 0.85 | 为 activation 留空间 |
| max_total_num_tokens | ~421k | 370k | KV pool ↓12% |
| NCCL_IB_HCA | 未设置 | mlx5_0-4 | 显式全 NIC |
| SGLANG_ENABLE_SPEC_V2 | 未设置 | true | 开启 overlap |
| DeepGEMM 缓存 | 容器内(重启丢失) | /mnt/deep_gemm_cache | 持久化 |

#### OOM 事件记录 (2026-02-28)

首次部署使用 `mem_fraction_static=0.88, max_running_requests=128`:
- CUDA graph capture 成功（avail_mem=3.48 GB after capture）
- Benchmark 期间 `flash_mla_sparse_fwd` 尝试分配 1024 MiB → OOM crash
- 根因: 3.48 GB avail 不够 NSA prefill 的 activation (1GB+ per chunk)
- 修复: 降 mem_fraction_static 到 0.85, 降 max_running_requests 到 32

---

## All Available Nodes

| Hostname | Public IP | Internal IP | Current State |
|---|---|---|---|
| codely-h20-05 | 14.103.197.243 | 10.0.0.39 | **Instance 1 head** (reference, sglang-head) |
| codely-h20-04 | 14.103.250.191 | 10.0.0.41 | **Instance 1 worker** (reference, sglang-worker) |
| codely-h20-13 | 118.196.12.86 | 10.0.0.141 | **Instance 2 head** (optimized, sglang-head) |
| codely-h20-12 | 118.196.64.223 | 10.0.0.140 | **Instance 2 worker** (optimized, sglang-worker) |
| codely-h20-10 | 118.196.13.9 | 10.0.0.145 | Available (dcgm-exporter only) |
| codely-h20-09 | 118.196.12.139 | 10.0.0.144 | Available (dcgm-exporter only) |
| codely-h20-11 | 14.103.251.161 | 10.0.0.146 | Available (empty) |

Total: 7 nodes (8x H20 each), 56 GPUs

---

## DP=3 Deployment Plan

### Instance Layout

| Instance | Head (rank 0) | Worker (rank 1) | dist-init-addr | HTTP |
|---|---|---|---|---|
| 1 (reference) | h20-05 / 10.0.0.39 | h20-04 / 10.0.0.41 | 10.0.0.39:20000 | http://10.0.0.39:8000 |
| 2 (optimized) | h20-13 / 10.0.0.141 | h20-12 / 10.0.0.140 | 10.0.0.141:20000 | http://10.0.0.141:8000 |
| 3 (pending) | h20-10 / 10.0.0.145 | h20-09 / 10.0.0.144 | 10.0.0.145:20000 | http://10.0.0.145:8000 |

Router (pending): h20-11 / 10.0.0.146 (14.103.251.161)
- Workers: http://10.0.0.39:8000, http://10.0.0.141:8000, http://10.0.0.145:8000
- Policy: cache_aware

### Other Services on These Nodes

Both h20-05 and h20-04 also have:
- **glm47** (vLLM, GLM-4.7-FP8, TP=8, single-node) — container `glm47`
- **glm5-head/glm5-worker** (vLLM, GLM-5 via Ray, 2-node) — containers `glm5-head`/`glm5-worker`

The ex-PD nodes (h20-13/12/10/09) only have dcgm-exporter monitoring containers.
h20-11 is completely empty.

---

## 吞吐优化分析：Reference DP Instance vs 最优配置

### 背景

2P2D (PD disaggregation) 对 65k prefill-heavy 负载完全无益（decode 节点 99% 时间空闲），
实测 4 节点 2P2D 吞吐 = 2 节点 baseline（33.9 tok/s）。
因此切换到 DP=N（N 个独立 TP=16 实例），需要优化每个实例的吞吐。

### 当前 Reference Instance 的隐性默认值

**Reference start-head.sh 没有显式设置的参数，全部使用 SGLang 默认值：**

源码位置: `python/sglang/srt/server_args.py`

| 参数 | 默认值 | 来源 | 问题 |
|------|--------|------|------|
| `max_running_requests` | **48** | L2395-2398: EAGLE 开启时强制 48 | **严重瓶颈：并发上限仅 48** |
| `disable_overlap_schedule` | **True** | L2416-2421: 无 SPEC_V2 时禁用 | **调度与 GPU 不重叠，吞吐损失 5-15%** |
| `chunked_prefill_size` | **8192** | H20 自动检测 | 65k input = 8 轮，可减半 |
| `max_prefill_tokens` | **16384** | 默认值 | 可翻倍提高 batching |
| `num_continuous_decode_steps` | **1** | 默认值 | 每步都回调度器，开销大 |
| `schedule_policy` | **fcfs** | 默认值 | 对混合负载非最优 |
| `NCCL_IB_HCA` | **未设置** | 依赖驱动自动检测 | 可能未利用全部 5 张 NIC |
| `SGLANG_ENABLE_JIT_DEEPGEMM` | **True (auto)** | 镜像内置 | 但无持久缓存目录 |
| `SGLANG_DG_CACHE_DIR` | **~/.cache/deep_gemm** | 默认值 | 容器重启后丢失，需挂载 |

### 关键代码路径分析

#### 1. max_running_requests = 48 (EAGLE 硬编码)

```python
# server_args.py L2395-2398
if self.max_running_requests is None:
    self.max_running_requests = 48
    logger.warning("Max running requests is reset to 48 for speculative decoding.")
```

Reference 实例未设 `--max-running-requests`，命中此逻辑。
48 并发 × 65k tokens/req = 3.1M tokens 需求，但 KV pool 可能只有 420k tokens，
实际同时 prefill 的请求数受 KV pool 限制（~6 个 65k），48 看似够用。
但对短 prompt 混合负载，48 严重限制 batching 效率。

**建议**：显式设 `--max-running-requests 128`（或更高）。

#### 2. overlap scheduling 被 EAGLE 禁用

```python
# server_args.py L2401-2421
if self.speculative_algorithm in ["EAGLE", "EAGLE3", "STANDALONE"]
    and envs.SGLANG_ENABLE_SPEC_V2.get():
    self.disable_overlap_schedule = False    # ← SPEC_V2 开启才走这
else:
    self.disable_overlap_schedule = True     # ← Reference 走这（无 SPEC_V2）
```

Reference 实例的 Docker env 没有 `SGLANG_ENABLE_SPEC_V2=true`，
因此 overlap scheduling 被禁用。这意味着 CPU 调度器等待 GPU forward 完成后才运行，
造成 5-15% 的吞吐损失。

**建议**：添加 `SGLANG_ENABLE_SPEC_V2=true` 环境变量。

#### 3. chunked_prefill_size = 8192

```python
# server_args.py: H20 (96GB) 自动检测为 8192
```

65k input / 8192 = 8 轮 prefill。每轮有调度开销 + AllReduce 同步。
改为 16384 = 4 轮（50% fewer rounds）。

**注意**：增大 chunk 需要更多 activation memory。
mem_fraction_static=0.9 下 free memory 只有 ~9.6GB，16384 chunk 需约 24GB activation
（8192×1.5 coefficient = 12.3GB）。可能需要降 mem_fraction_static 到 0.88。

**建议**：`--chunked-prefill-size 16384 --mem-fraction-static 0.88`

#### 4. NSA Attention Backend（自动检测，无需手动）

```python
# server_args.py L1148-1170
# GLM-5-FP8 → kv_cache_dtype = fp8_e4m3 (Hopper SM90 自动)
# → nsa_prefill_backend = flashmla_auto
# → nsa_decode_backend = flashmla_kv
```

这些自动检测值已是最优（FP8 KV cache + FlashMLA），无需手动设置。

#### 5. DeepGEMM JIT（自动开启，但缓存需持久化）

镜像 `sglang:glm5-hopper` 已含 deep_gemm，`SGLANG_ENABLE_JIT_DEEPGEMM` 默认 True。
但容器重建后编译缓存丢失，需重新编译 (~5-10min)。

**建议**：设置 `SGLANG_DG_CACHE_DIR=/mnt/deep_gemm_cache`（挂载到 /mnt，持久化）。

#### 6. Piecewise CUDA Graph（不可用）

NSA attention backend 不兼容 torch.compile，piecewise CUDA graph capture 时会 graph break 导致 crash。
**已在 2P2D 实验中确认**，不可开启。

#### 7. enable_mixed_chunk（与 EAGLE 不兼容）

```python
# server_args.py L2423-2428
if self.enable_mixed_chunk:
    self.enable_mixed_chunk = False
    logger.warning("Mixed chunked prefill is disabled because of using eagle speculative decoding.")
```

EAGLE 开启时自动禁用 mixed_chunk，无法启用。

### 优化建议汇总（按优先级）

| 优先级 | 改动 | 预期收益 | 风险 |
|--------|------|----------|------|
| **P0** | `SGLANG_ENABLE_SPEC_V2=true` | 5-15% 吞吐提升（overlap scheduling） | 低：2P2D 实验已验证可用 |
| **P0** | `--max-running-requests 128` | 更高并发，更好 batching | 低：需确认 CUDA graph OOM |
| **P1** | `--chunked-prefill-size 16384` | 50% fewer prefill rounds | 中：需降 mem_fraction |
| **P1** | `--max-prefill-tokens 32768` | 更好 prefill batching | 低 |
| **P1** | `SGLANG_DG_CACHE_DIR=/mnt/deep_gemm_cache` | 重启不重新编译 | 无 |
| **P1** | `NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4` | 确保 NCCL 利用全部 NIC | 无 |
| **P2** | `--num-continuous-decode-steps 2` | 减少 decode 调度开销 | 低：TTFT 略增 |
| **P2** | `SGLANG_JIT_DEEPGEMM_PRECOMPILE=true` | 启动时编译，运行时更快 | 启动慢 5-10min |

### 优化后 start-head.sh（建议版本）

```bash
#!/bin/bash
set -euo pipefail

MODEL_PATH="/mnt/GLM-5-FP8"
DIST_INIT_ADDR="${DIST_INIT_ADDR:-10.0.0.39:20000}"
NNODES=2
NODE_RANK=0
TP=16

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
  --mem-fraction-static 0.88 \
  --max-running-requests 128 \
  --chunked-prefill-size 16384 \
  --max-prefill-tokens 32768 \
  --num-continuous-decode-steps 2 \
  --enable-metrics \
  --host 0.0.0.0 \
  --port 8000
```

### 优化后 Docker 环境变量（建议版本）

```yaml
environment:
  - CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  - NCCL_SOCKET_IFNAME=eth0
  - GLOO_SOCKET_IFNAME=eth0
  - NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4
  - SGLANG_ENABLE_SPEC_V2=true
  - SGLANG_DG_CACHE_DIR=/mnt/deep_gemm_cache
  - SGLANG_ENABLE_JIT_DEEPGEMM=true
  - SGLANG_JIT_DEEPGEMM_PRECOMPILE=false
  - SGLANG_JIT_DEEPGEMM_FAST_WARMUP=true
  - SGLANG_WARMUP_TIMEOUT=1800
```

### 预期效果

| 指标 | 当前 Reference | 优化后预期 | 原因 |
|------|---------------|-----------|------|
| max_running_requests | 48 | 128 | 显式设置 |
| overlap_schedule | OFF | ON | SPEC_V2=true |
| prefill rounds (65k) | 8 | 4 | chunk 8192→16384 |
| DeepGEMM 重启编译 | 5-10min | 0 (cached) | 持久缓存目录 |
| 单实例吞吐 (65k) | ~33.9 tok/s | ~40-45 tok/s (预估) | 叠加所有优化 |
| DP=3 总吞吐 | ~100 tok/s | ~120-135 tok/s | 线性扩展 |

### 需要通过 A/B 实验验证的项

1. **mem_fraction_static 0.88 vs 0.9**：chunk 16384 需更多 activation memory，0.9 可能 OOM
2. **max_running_requests 128 vs 64**：EAGLE + CUDA graph capture 在高 max_bs 下可能 OOM
3. **num_continuous_decode_steps 2 vs 1**：确认 TTFT 影响在可接受范围
4. **NCCL_IB_HCA 设置 vs 不设置**：对比 TP allreduce 性能

### 2P2D vs DP 对比（结论）

```
┌────────────┬──────────────────────────────┬──────────────────────────────┐
│            │ 2P2D (PD Disaggregation)      │ DP=N (Data Parallelism)      │
├────────────┼──────────────────────────────┼──────────────────────────────┤
│ 架构       │ 2 prefill nodes + 2 decode    │ N × (2 nodes TP=16)          │
│ EAGLE      │ 不可用（KV 层数不匹配）       │ 可用（同实例 prefill+decode） │
│ TTFT       │ 0.35s (mooncake 修复后)       │ 取决于 prefill 计算           │
│ 65k 吞吐   │ = 2 node baseline (33.9)     │ = N × baseline (~33.9 × N)   │
│ decode 利用 │ 99% 空闲（prefill-heavy）     │ 100% 利用                    │
│ 适用场景    │ 在线交互（TTFT 优先）         │ 批量推理（吞吐优先）          │
│ 扩展性      │ 有限（prefill 是瓶颈）        │ 线性扩展                     │
└────────────┴──────────────────────────────┴──────────────────────────────┘
```
