# DP Attention 启用后 KV Cache 分配与请求路由分析

## 1. KV Cache 分配：每个 DP rank 独立，互不共享

DP Attention 下，每个 DP rank **独立**从自己所在 GPU 的可用显存中 profiling 并分配 KV cache。

- `max_total_num_tokens`：**没有**除以 `dp_size`，每个 rank 拿到的是该 GPU 的全部可用显存对应的 token 容量
- `max_running_requests`：**除以** `dp_size`（`max_num_reqs // self.dp_size`），每个 rank 同时服务的请求数只有原来的 1/dp_size
- `req_to_token_pool`：per-rank 独立
- `RadixCache`：per-rank 独立，各 rank 的 radix tree 之间**没有任何共享或通信**

### 代码依据

`model_runner_kv_cache_mixin.py` L654：
```python
max_num_reqs = min(max_num_reqs // self.dp_size, estimated)
```

`model_runner_kv_cache_mixin.py` L84, 98, 106：
```python
max_running_requests = server_args.max_running_requests // (
    self.dp_size if server_args.enable_dp_attention else 1
)
```

## 2. 请求路由：无缓存感知的负载均衡

`DataParallelController` 提供四种路由策略（`data_parallel_controller.py` L48-73）：

| 策略 | 分发逻辑 | 缓存感知 |
|------|---------|---------|
| `round_robin` | 轮询，0→1→2→...→7→0 | ❌ |
| `total_requests` | 选当前请求数最少的 rank | ❌ |
| `total_tokens` | 选当前 token 数最少的 rank | ❌ |
| `follow_bootstrap_room` | 按 `req.bootstrap_room % dp_size`（仅 disaggregation） | ❌ |

**所有策略都不看 radix cache 里有没有匹配的 prefix。** 路由决策发生在 scheduler 之前，scheduler 收到请求后才做 `longest_prefix_match`，此时 rank 已经定了。

### 代码依据

`data_parallel_controller.py` L533-576：
```python
def round_robin_scheduler(self, req: Req):
    # 纯轮询，不看缓存
    self.workers[self.round_robin_counter].send_pyobj(req)
    self.round_robin_counter = (self.round_robin_counter + 1) % len(self.workers)

def total_requests_scheduler(self, req: Req):
    target_worker = self.dp_budget.dispatch(LoadBalanceMethod.TOTAL_REQUESTS)
    self.workers[target_worker].send_pyobj(req)

def total_tokens_scheduler(self, req: Req):
    target_worker = self.dp_budget.dispatch(LoadBalanceMethod.TOTAL_TOKENS)
    self.workers[target_worker].send_pyobj(req)
```

## 3. 为什么 DP=8 Eviction Rate 高

### 根本原因：8 个独立的 Radix Cache + 无缓存感知路由 = 缓存碎片化

假设请求都有 4k 的 system prompt + 变化的 user query：

**DP=1（1 个 radix cache）：**
```
请求 A 进来 → cache 存 4k prefix → 命中
请求 B 进来 → prefix match 命中，复用 4k → cache 只多存 query 部分
请求 C 进来 → prefix match 命中，复用 4k → cache 只多存 query 部分
```
3 个请求只占 4k + 3 × query_size 的缓存。

**DP=8（8 个独立 radix cache，round_robin 路由）：**
```
请求 A → rank 0 → rank 0 cache 存 4k prefix
请求 B → rank 1 → rank 1 cache 存 4k prefix（rank 0 有了，但 rank 1 看不到）
请求 C → rank 2 → rank 2 cache 存 4k prefix
请求 D → rank 3 → rank 3 cache 存 4k prefix
...
请求 I → rank 0 → rank 0 命中！但请求 J → rank 1 → rank 1 又要重新存
```
8 个请求可能占 8 × 4k 的 prefix 存储，**缓存利用率只有 DP=1 的 1/8**。

两个叠加效应：
1. **prefix 重复存储**：同一个 system prompt 在 8 个 rank 里各存一份，浪费了 7/8 的 prefix 缓存空间
2. **每个 rank 的有效缓存更小**：虽然 `max_total_num_tokens` 没变，但 `max_running_requests` 除以了 8，每个 rank 同时处理的请求更少，可用缓存更紧张，更容易触发 eviction

## 4. DP Attention 提高吞吐的原理

核心：**Attention 分布式并行，MLP 聚合保持计算效率。**

### 计算流程对比

**DP=1 TP=8：**
```
所有 8 个 GPU 作为一个 TP 组，每个 step：
  Attention: 8 个 GPU 共同处理全部请求的 attention（每个 GPU 算 1/8 的 head）
  MLP:      8 个 GPU 共同处理全部请求的 MLP（每个 GPU 算 1/8 的 FFN）
```

**DP=4（等效 TP=2 for attention, TP=8 for MLP）：**
```
4 组各 2 个 GPU，每个 step：
  Attention: 4 组各自独立、并行地处理 1/4 请求的 attention
             ┃组0: 请求 0-N/4  ┃组1: 请求 N/4-N/2  ┃组2: ...  ┃组3: ...
  ──────── all_gather 同步 ────────
  MLP:      8 个 GPU 共同处理全部请求的 MLP（和 DP=1 完全一样）
```

### 为什么比 DP=1 快

**1. Attention 是 memory-bandwidth bound**

Decode 阶段的 attention 瓶颈是读 KV cache。每个 step 每个请求都要读自己的全部 KV cache，这是纯内存带宽操作，GPU 的计算单元大量空闲。

DP=4 把请求分成 4 份，每组 GPU 只读 1/4 请求的 KV cache → 每组 GPU 的内存带宽需求降为 1/4 → attention 阶段快 4 倍。4 组并行 → **attention 吞吐提升约 4 倍。**

**2. MLP 仍然是 compute-bound，大 batch 更高效**

MLP 是矩阵乘法，compute-bound，需要大 batch 才能打满 GPU 算力。如果 DP=4 也让 MLP 各自独立算 1/4，那每组只有小 batch，算力利用率暴跌。

所以 DP Attention 的关键设计是：**attention 各算各的，但 MLP 通过 all_gather 把所有 DP rank 的 token 聚合起来一起算**。这样 MLP 的 batch size 和 DP=1 一样大，计算效率不损失。

**3. 总效果**

```
DP=1 TP=8:
  Step 时间 ≈ max(Attention_time_full_batch, MLP_time_full_batch)
             ≈ Attention_time_full_batch  (attention 是瓶颈)

DP=4 TP=2(attn):
  Step 时间 ≈ max(Attention_time_1/4_batch, MLP_time_full_batch)
             ≈ MLP_time_full_batch  (MLP 成了瓶颈，但 MLP 比 attention 快)
```

## 5. 代码佐证：单层 DecoderLayer 的完整数据流

### 5.1 Attention 输出不做 all-reduce（reduce_results=False）

`deepseek_v2.py` L1641-1642：
```python
self.self_attn = DeepseekV2AttentionMLA(
    ...
    reduce_results=False,   # attention 输出不 all-reduce
    ...
)
```

`linear.py` L1515-1518：
```python
if self.reduce_results and self.tp_size > 1 and not skip_all_reduce:
    output = tensor_model_parallel_all_reduce(output_parallel)
else:
    output = output_parallel    # DP attention 走这个分支，直接输出，不通信
```

### 5.2 DecoderLayer forward：Attention → prepare_mlp → MLP

`deepseek_v2.py` L1757-1776：
```python
def forward(self, ...):
    # ① Attention（各 DP rank 独立计算，不通信）
    hidden_states = self.self_attn(positions, hidden_states, forward_batch, ...)

    # ② prepare_mlp：从 TP_ATTN_FULL 模式 → FULL 模式
    hidden_states, residual = self.layer_communicator.prepare_mlp(
        hidden_states, residual, forward_batch
    )

    # ③ MLP（全量 token 一起算）
    hidden_states = self.mlp(hidden_states, forward_batch, ...)
```

### 5.3 prepare_mlp：dp_gather_partial 聚合全量 token

`communicator.py` L940-955：
```python
if context.attn_dp_size != 1:
    use_layer_norm_before_gather = context.attn_tp_size == 1
    if use_layer_norm_before_gather and hidden_states.shape[0] != 0:
        hidden_states, residual = layernorm(hidden_states, residual)

    # dp_gather_partial：把各 DP rank 的 hidden_states 拼成一个大的 global tensor
    hidden_states, local_hidden_states = (
        get_global_dp_buffer(),
        hidden_states,
    )
    dp_gather_partial(hidden_states, local_hidden_states, forward_batch)
```

### 5.4 postprocess：dp_scatter 拆回各 DP rank

`dp_attention.py` L530-545：
```python
def dp_scatter(local_tokens, global_tokens, forward_batch):
    local_start_pos, local_num_tokens = get_dp_local_info(forward_batch)
    local_tokens.fill_(0)
    memcpy_triton(local_tokens, global_tokens, 0, local_start_pos, local_num_tokens, True)
```

### 5.5 ScatterMode 定义：描述数据在不同阶段的分布

`communicator.py` L182-188：
```python
"""
Suppose we have TP=4, DP=2, enable-dp-attention, and the system handles seq a,b,c,d
Model input/output: [ab, ab, cd, cd] for four ranks respectively
SCATTERED: [a, b, c, d]           -- 每个 rank 只有 1/4 数据
TP_ATTN_FULL: [ab, ab, cd, cd]    -- 同一 attn TP 组内数据相同，DP 间不同
FULL: [abcd, abcd, abcd, abcd]    -- 所有 rank 拥有全量数据
"""
```

## 6. Mermaid 流程图

```mermaid
flowchart TB
    subgraph REQ["请求路由阶段 (DataParallelController)"]
        direction LR
        R0["请求进入<br/>Tokenizer"] --> RR["路由策略<br/>round_robin /<br/>total_requests /<br/>total_tokens"]
        RR -->|无缓存感知| D0["DP Rank 0"]
        RR -->|无缓存感知| D1["DP Rank 1"]
        RR -->|无缓存感知| D2["DP Rank 2"]
        RR -->|无缓存感知| D3["DP Rank 3"]
        NOTE0["❌ 不查看 Radix Cache<br/>❌ 不做 prefix 匹配<br/>纯粹负载均衡"]:::note
    end

    subgraph INIT["KV Cache 初始化 (per DP Rank, 互不共享)"]
        direction LR
        subgraph K0["DP Rank 0"]
            KV0["Radix Tree 0<br/>TokenPool 0<br/>ReqToToken 0"]
        end
        subgraph K1["DP Rank 1"]
            KV1["Radix Tree 1<br/>TokenPool 1<br/>ReqToToken 1"]
        end
        subgraph K2["DP Rank 2"]
            KV2["Radix Tree 2<br/>TokenPool 2<br/>ReqToToken 2"]
        end
        subgraph K3["DP Rank 3"]
            KV3["Radix Tree 3<br/>TokenPool 3<br/>ReqToToken 3"]
        end
        NOTE1["max_total_num_tokens: 不除以 dp_size<br/>max_running_requests: ÷ dp_size<br/>❌ 4个 Radix Tree 之间无任何通信"]:::note
    end

    subgraph LAYER["单层 DecoderLayer Forward (DP=4, TP=8, attn_tp_size=2)"]
        direction TB

        subgraph STEP1["① prepare_attn: 数据从 SCATTERED → TP_ATTN_FULL"]
            direction LR
            PA0["DP0(GPU0,1):<br/>tp all-gather<br/>hidden_states<br/>[a]→[ab]"]
            PA1["DP1(GPU2,3):<br/>tp all-gather<br/>hidden_states<br/>[c]→[cd]"]
            PA2["DP2(GPU4,5):<br/>tp all-gather<br/>hidden_states<br/>[e]→[ef]"]
            PA3["DP3(GPU6,7):<br/>tp all-gather<br/>hidden_states<br/>[g]→[gh]"]
            NOTE_PA["attn_tp_group 内 all-gather<br/>a,b=同一attn_tp组的两个rank各自数据<br/>all-gather后组内数据一致"]:::note
        end

        subgraph STEP2["② Attention: 各 DP rank 独立计算 (reduce_results=False)"]
            direction TB
            subgraph ATT0["DP0: 处理请求 0~N/4"]
                direction TB
                QKV0["Q/K/V 投影<br/>Q: 按 attn_tp_size 切 head<br/>K,V: 按 attn_tp_size 切 head (MHA)<br/>或完整 compressed latent (MLA)"]
                READ0["读本地 KV Cache<br/>👉 仅读 DP0 的 TokenPool<br/>👉 仅匹配 DP0 的 Radix Tree<br/>👉 longest_prefix_match 在本地 radix tree 上做"]
                COMPUTE0["Attention 计算<br/>每个 attn_tp_rank 算 1/attn_tp_size 的 head"]
                OPROJ0["o_proj (RowParallelLinear)<br/>reduce_results=False<br/>❌ 不做 all_reduce<br/>输出: TP_ATTN_FULL 模式"]
            end
            subgraph ATT1["DP1: 处理请求 N/4~N/2"]
                direction TB
                READ1["读本地 KV Cache<br/>👉 仅读 DP1 的 TokenPool<br/>❌ 不读 DP0/DP2/DP3 的 Cache"]
                COMPUTE1["Attention + o_proj<br/>(同 DP0，独立计算)"]
            end
            subgraph ATT2["DP2: 处理请求 N/2~3N/4"]
                READ2["读本地 KV Cache<br/>❌ 不读其他 DP 的 Cache"]
                COMPUTE2["Attention + o_proj"]
            end
            subgraph ATT3["DP3: 处理请求 3N/4~N"]
                READ3["读本地 KV Cache<br/>❌ 不读其他 DP 的 Cache"]
                COMPUTE3["Attention + o_proj"]
            end
            NOTE_ATTN["🔑 关键：Attention 阶段无跨 DP 通信<br/>🔑 每个 DP rank 只读自己的 KV Cache<br/>🔑 KV Cache 读写都是纯本地操作<br/>🔑 ❌ 没有任何跨 DP 的 KV Cache 同步"]:::note
        end

        subgraph STEP3["③ prepare_mlp: dp_gather_partial (TP_ATTN_FULL → FULL)"]
            direction TB
            GATHER["dp_gather_partial<br/>all_gather across 全 TP group (8 GPU)"]
            BEFORE["Before: [ab, ab, cd, cd, ef, ef, gh, gh]<br/>每个 rank 只有自己 DP 组的数据"]
            AFTER["After:  [abcdefgh, abcdefgh, ..., abcdefgh]<br/>每个 rank 拥有全量 token 的 hidden_states"]
            LAYERNORM["layernorm (可选，在 gather 前做更高效)"]
            NOTE_GATHER["🔑 这是唯一跨 DP 通信点<br/>用 all_gather 或 all_reduce 实现<br/>通信内容: hidden_states (激活值)<br/>❌ 不是 KV Cache"]:::note
        end

        subgraph STEP4["④ MLP: 全量 token 一起计算"]
            direction TB
            MLP_FULL["MLP (Dense 或 MoE)<br/>输入: FULL 模式，全量 token<br/>TP 切分权重矩阵，大 batch 高算力利用率<br/>RowParallelLinear: all_reduce 在 TP 内做"]
            NOTE_MLP["MLP 阶段: token 数 = 所有 DP rank 的 token 总和<br/>等价于 DP=1 的 batch size<br/>计算效率不损失"]:::note
        end

        subgraph STEP5["⑤ postprocess: dp_scatter (FULL → SCATTERED)"]
            direction TB
            SCATTER["dp_scatter<br/>每个 DP rank 从 global tensor 取回自己的那一段"]
            BEFORE_S["Before: [abcdefgh, abcdefgh, ...]<br/>全量数据"]
            AFTER_S["After:  [a, b, c, d, e, f, g, h]<br/>每个 rank 只有自己的部分"]
            NOTE_SCATTER["回到下一个 layer 的输入格式<br/>循环: SCATTERED → TP_ATTN_FULL → Attention → ..."]:::note
        end
    end

    subgraph KVCACHE_DETAIL["KV Cache 存储细节"]
        direction TB
        subgraph MHA_DETAIL["标准 MHA 模型"]
            direction LR
            MH0["attn_tp_rank 0:<br/>存 num_kv_heads/attn_tp_size 个 head<br/>× head_dim × layers"]
            MH1["attn_tp_rank 1:<br/>存另外 num_kv_heads/attn_tp_size 个 head<br/>× head_dim × layers"]
            NOTE_MH["attn_tp 组内: KV 按 head 切分<br/>不同 attn_tp_rank 存不同 head 的 KV<br/>DP 间: 完全独立，无同步"]:::note
        end
        subgraph MLA_DETAIL["MLA 模型 (DeepSeek V2/V3)"]
            direction LR
            ML0["attn_tp_rank 0:<br/>存完整 compressed KV latent<br/>(kv_lora_rank + qk_rope_head_dim)<br/>× layers"]
            ML1["attn_tp_rank 1:<br/>存完整 compressed KV latent<br/>(kv_lora_rank + qk_rope_head_dim)<br/>× layers"]
            NOTE_ML["attn_tp 组内: KV latent 完整复制（冗余）<br/>kv_b_proj 按 attn_tp_size 切 head<br/>DP 间: 完全独立，无同步"]:::note
        end
    end

    subgraph CROSS_DP["❌ 跨 DP 的 KV Cache 同步: 不存在"]
        direction TB
        NO_SYNC0["Radix Tree: 各 DP rank 独立，无跨 DP prefix 查找"]
        NO_SYNC1["TokenPool: 各 DP rank 独立分配/释放，无跨 DP 共享"]
        NO_SYNC2["dp_gather / dp_scatter: 仅同步 hidden_states (激活值)"]
        NO_SYNC3["KV Cache 读写: 纯本地操作，无任何通信原语"]
        NOTE_FINAL["这解释了 DP=8 eviction rate 高:<br/>相同 prefix 在 8 个 rank 各存一份<br/>每个 rank 的 Radix Tree 独立 eviction<br/>缓存碎片化 = 有效容量 ≈ 1/dp_size"]:::note
    end

    REQ --> INIT --> LAYER --> KVCACHE_DETAIL --> CROSS_DP

    STEP1 --> STEP2 --> STEP3 --> STEP4 --> STEP5
```

## 7. 数据流总结表

以 DP=4, TP=8, attn_tp_size=2 为例，总请求含 seq a~h：

| 阶段 | 数据模式 | TP 行为 | KV Cache | 跨DP通信 |
|------|---------|---------|----------|---------|
| prepare_attn | SCATTERED→TP_ATTN_FULL | attn_tp_group 内 all-gather | — | ❌ |
| Attention | TP_ATTN_FULL `[ab,cd,ef,gh]` | 按 head 切分，reduce_results=False | **各 DP rank 只读写本地 KV Cache** | ❌ |
| prepare_mlp | TP_ATTN_FULL→FULL | 全 TP group all-gather | — | ✅ `dp_gather_partial` |
| MLP | FULL `[abcdefgh]` | 权重切分，all_reduce 聚合 | — | ❌ (TP 内部) |
| postprocess | FULL→SCATTERED | dp_scatter 取回本地段 | — | ✅ `dp_scatter` |

**KV Cache 全程不跨 DP。** `dp_gather`/`dp_scatter` 同步的只是 hidden_states 激活值，KV Cache 的读写、prefix 匹配、eviction 全部在本地完成，没有任何跨 DP 的同步原语。
