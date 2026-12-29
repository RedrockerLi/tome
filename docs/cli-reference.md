# CLI 与开发参考

统一入口命令：`tome`（定义于 `pyproject.toml` 的 `[project.scripts]`，实现位于 `src/tome/cli.py`）。

---

## 1. 子命令一览

| 命令 | 用途 |
| --- | --- |
| `tome init` | 初始化工作区目录、`.env` 并下载/校验本地 Embedding 模型 |
| `tome kb-init` | 初始化一个新的学科知识库目录与 `profile.yaml` |
| `tome build` | 增量构建或全量重建指定知识库的 SQLite FTS5 + 向量索引 |
| `tome search` | 执行混合检索或纯词法检索，验证召回质量 |
| `tome solve` | 对单块题目执行预检索 + Tool Calling 求解 |
| `tome bench` | 执行并发 Benchmark 评测与报告生成 |
| `tome config` | 查看或原子修改 `config.yaml` 与 `kb/<name>/profile.yaml` |

---

## 2. 各命令参数速查

### `tome init`
```text
tome init [--skip-model] [--mirror URL] [--no-sha256] [--force]
```

### `tome kb-init`
```text
tome kb-init <name> [--domain DESC]
```

### `tome build`
```text
tome build --kb <name> [--full] [--embedding-backend {llama_cpp,openai_api}]
```

### `tome search`
```text
tome search --kb <name> <query> [--top-k 5] [--collection all] [--lexical-only] [--embedding-backend {llama_cpp,openai_api}] [--json]
```

### `tome solve`
```text
tome solve --kb <name> [<question> | --file PATH] [--llm PROFILE] [--embedding-backend {llama_cpp,openai_api}] [--stream | --no-stream] [--time-budget SEC] [--wrapup-reserve SEC]
```

### `tome bench`
```text
tome bench --kb <name> --dataset PATH [--llm PROFILE] [--embedding-backend {llama_cpp,openai_api}] [--suites A,B] [--tags X,Y] [--limit N] [--concurrency 4] [--max-retries 2] [--retry-backoff 2.0] [--resume DIR] [--dry-run] [--stream | --no-stream] [--time-budget SEC] [--wrapup-reserve SEC]
```

### `tome config`
```text
tome config show [--kb NAME] [--key DOTTED_KEY]
tome config set <key> <value> [--kb NAME]
tome config toggle-tool <tool_name> {on,off,true,false,auto}
tome config use-llm <profile_name>
```

---

## 3. 典型使用流程

```bash
# 首次环境初始化
tome init

# 新建知识库并放入文档
tome kb-init operating_systems --domain "操作系统"
# 将课件、笔记、教材、公式卡放入 kb/operating_systems/sources/<collection>/

# 建库与检索验证
tome build --kb operating_systems --full
tome search --kb operating_systems "虚拟内存 多级页表" --top-k 5

# 配置 LLM 并跑评测冒烟
tome config set llm_profiles.openai-default.model qwen4-35b-a3b
tome config set llm_profiles.openai-default.max_tokens 16384
tome bench --kb operating_systems --dataset kb/operating_systems/benchmarks/os_bench.jsonl --dry-run
tome bench --kb operating_systems --dataset kb/operating_systems/benchmarks/os_bench.jsonl --limit 5 --concurrency 2
```

---

## 4. 源码模块与测试

| 路径 | 职责 |
| --- | --- |
| `src/tome/config.py` | 全局/KB 配置加载、环境变量解析、原子 YAML 读写 |
| `src/tome/models.py` | 公共 dataclass 模型 |
| `src/tome/question.py` | 单块题目解析与不定项答案规范化 |
| `src/tome/llm/client.py` | OpenAI-compatible 同步/SSE 客户端与错误分类 |
| `src/tome/embeddings/` | `EmbeddingBackend`、`llama_cpp`、`openai_api`、`downloader` |
| `src/tome/kb/` | `tokenizer`、`chunkers`、`store`、`builder`、`retriever` |
| `src/tome/tools/` | `registry`、`knowledge`、`calculator` |
| `src/tome/agent/` | `prompts`、`solver` |
| `src/tome/benchmark/` | `schema`、`grading`、`metrics`、`runner` |
| `src/tome/cli.py` | `tome` 命令行调度 |

运行离线单元测试（全部基于 Mock，不依赖外部网络或 API Key）：

```bash
python3 -m pytest -v
```
