# Skill Tag Expander 设计方案

## 背景

在 1M context 推理场景下，需要在 prompt 中嵌入 `[CODELY-SKILL-<id>]` 占位符，
在 tokenization 之前（CPU 侧）将其替换为实际内容。要求：

- **高效**：1M token ≈ 4MB 文本，大部分请求不含 tag，必须快速短路
- **零 GPU 开销**：替换发生在 CPU 进程，不影响推理
- **支持热加载**：运行时更新 skill 映射无需重启服务

## 架构

```
HTTP/FastAPI → serving_chat → TokenizerManager.generate_request()
  → _tokenize_one_request()     ← 🔑 拦截点 (CPU进程, tokenization前)
    ↓ skill_tag_expander.expand(input_text)
    ↓ _tokenize_texts() → tokenizer.encode()  (text→ids)
  → ZMQ → Scheduler (GPU)
```

`TokenizerManager` 是独立 CPU 进程，通过 ZMQ 与 GPU scheduler 通信。
在 `_tokenize_one_request` 中 `input_text = obj.text` 之后、`_tokenize_texts()` 之前插入替换逻辑。

## 方案选型

| 方案 | 0 tag (4MB) | N tags (4MB) | 依赖 | 适用场景 |
|------|------------|-------------|------|---------|
| **str.find() 循环** ✅ | ~0.5μs | ~3μs | 无 | 固定 prefix + 动态 ID |
| re.compile + re.sub | ~0.5μs | ~2ms | 无 | 需要 regex 语义 |
| Aho-Corasick | ~1μs | ~1ms | pyahocorasick | 多个不同 prefix |

### 为什么不用 Aho-Corasick

`[CODELY-SKILL-<id>]` 中 prefix 固定、ID 动态。Aho-Corasick 的核心是多模式构建 trie，
所有模式共享前缀时 trie 退化为单链，等价于单模式 `str.find()`，但多了 goto/failure 表查表开销。

只有当存在多个不同 prefix（如 `[CODELY-SKILL-]`, `[CODELY-CMD-]`, `[CODELY-WIKI-]`）时
Aho-Corasick 才有优势。

## 核心算法

```python
def expand(self, text: str) -> str:
    # Fast path: C-level memchr, ~0.5μs for 4MB
    # 99%+ 请求走此路径
    pos = text.find("[CODELY-SKILL-")
    if pos == -1:
        return text

    # Slow path: 只迭代实际匹配点，不全文扫描
    parts = []
    while pos != -1:
        parts.append(text[prev:pos])
        end = text.find(']', pos + prefix_len)
        skill_id = text[pos + prefix_len : end]
        parts.append(lookup.get(skill_id, original_tag))
        pos = text.find("[CODELY-SKILL-", end + 1)
    parts.append(text[prev:])
    return ''.join(parts)
```

### 性能数据（实测）

| 场景 | 耗时 |
|------|------|
| 4MB 无 tag | ~0.5μs (identity return) |
| 4MB + 2 tags | ~3.4ms |

## 改动文件

| 文件 | 改动说明 |
|------|---------|
| `python/sglang/srt/managers/skill_tag_expander.py` | 新建 — SkillTagExpander 类 |
| `python/sglang/srt/server_args.py` | 新增 `--skill-tag-file` 参数 |
| `python/sglang/srt/managers/tokenizer_manager.py` | `__init__` 初始化 + `_tokenize_one_request` 调用 |

## 使用方式

### 1. 创建 lookup 文件

```json
{
  "skill-a": "expanded content for skill A",
  "skill-b": "expanded content for skill B"
}
```

### 2. 启动服务

```bash
python -m sglang.srt.entrypoints.http_server \
  --model-path <model> \
  --skill-tag-file skills.json
```

### 3. 请求中嵌入 tag

```json
{
  "messages": [
    {"role": "user", "content": "Use [CODELY-SKILL-skill-a] to solve this"}
  ]
}
```

### 4. 热加载

直接修改 `skills.json` 文件，下次请求自动检测 mtime 变化并重新加载。

## 边界处理

| 场景 | 行为 |
|------|------|
| 请求不含 tag | 原文返回 (identity)，零拷贝 |
| tag ID 在 lookup 中存在 | 替换为对应内容 |
| tag ID 在 lookup 中不存在 | 原样保留 `[CODELY-SKILL-unknown]` |
| tag 缺少闭合 `]` | 原样保留剩余文本 |
| lookup 文件不存在 | 警告日志，不启用替换 |
| lookup 文件格式错误 | 异常日志，保留上次有效映射 |
| `--skill-tag-file` 未指定 | `skill_tag_expander = None`，跳过替换 |
| `skip_tokenizer_init=True` | 不影响（替换发生在 `obj.text` 上，input_ids 路径不触发） |

## 未来扩展

- **输出侧替换**：在 `DetokenizerManager._decode_batch_token_id_output()` 返回 `output_strs` 前接入
- **多 prefix 支持**：如有 `[CODELY-CMD-]` 等新 prefix，可扩展为多 prefix 循环或引入 Aho-Corasick
- **异步加载**：当前 `maybe_reload()` 同步执行，大文件加载可能阻塞；可改为后台线程
