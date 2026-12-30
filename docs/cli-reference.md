# CLI 与开发参考

统一入口命令：`tome`（定义于 `pyproject.toml` 的 `[project.scripts]`，实现位于 `src/tome/cli.py`）。

---

## 1. 子命令一览

| 命令 | 用途 |
| --- | --- |
| `tome init` | 初始化工作区目录、`.env` 并下载/校验本地 Embedding 模型 |
| `tome doctor` | 执行考前离线就绪检查（配置、本地服务权重、端口、知识库对齐、RapidOCR 与离线地址） |
| `tome kb-init` | 初始化一个新的学科知识库目录与 `profile.yaml` |
| `tome build` | 增量构建或全量重建指定知识库的 SQLite FTS5 + 向量索引 |
| `tome search` | 执行混合检索或纯词法检索，验证召回质量 |
| `tome solve` | 对单块题目执行预检索 + Tool Calling 求解 |
| `tome exam` | 启动本机考场流水线 Web 工作台（OCR、人工核对、自动切后端与逐题求解） |
| `tome bench` | 执行并发 Benchmark 评测与报告生成 |
| `tome config` | 查看或原子修改 `config.yaml` 与 `kb/<name>/profile.yaml` |

---

## 2. 各命令参数速查

### `tome init`
```text
tome init [--skip-model] [--skip-ocr] [--mirror URL] [--pip-index URL] [--no-sha256] [--force]
```

### `tome doctor`
```text
tome doctor [--kb NAME] [--web-port 8765] [--json]
```

全离线考前就绪体检，不发起外网请求，不触发模型下载。无 `error` 项时退出码为 `0`（允许存在 `warn`），存在任意 `error` 项时退出码为 `1`。传入 `--json` 输出机器可读 JSON 报告（含 `ok`、`summary`、`checks`）。

检查范围：
- `config.yaml` 存在且可正常解析；
- 本地服务可执行文件（如 `llama-server`）及启动命令中的 `.gguf` / `--mmproj` 权重文件路径存在；
- 本地服务端口及 Web 工作台端口（默认 `8765`，可通过 `--web-port` 指定）占用状态；
- 传入 `--kb <name>` 时，校验 `kb/<name>/profile.yaml` 与 `kb/<name>/index/manifest.json` 存在，且 `manifest.json` 中的 `embedding_model` 与当前激活的 `models.embedding` Profile 一致；
- 本地离线 RapidOCR 依赖及权重文件就绪；
- 激活模型角色（`solver_text`、`vision`、`embedding`）的 `base_url` 指向本机回环地址（`localhost` / `127.0.0.1` / `::1` / `0.0.0.0`），确保考场离线环境安全。

### `tome kb-init`
```text
tome kb-init <name> [--domain DESC]
```

### `tome build`
```text
tome build --kb <name> [--full] [--embedding PROFILE]
```

### `tome search`
```text
tome search --kb <name> <query> [--top-k 5] [--collection all] [--lexical-only] [--embedding PROFILE] [--json]
```

### `tome solve`
```text
tome solve --kb <name> [<question> | --file PATH] [--llm PROFILE] [--embedding PROFILE] [--stream | --no-stream] [--time-budget SEC] [--wrapup-reserve SEC]
```

### `tome exam`
```text
tome exam --kb <name> [--llm PROFILE] [--ocr {vlm,cpu}] [--embedding PROFILE] [--host 127.0.0.1] [--port 8765] [--resume DIR] [--no-browser] [--stream | --no-stream] [--time-budget SEC] [--wrapup-reserve SEC]
```

### `tome bench`
```text
tome bench --kb <name> --dataset PATH [--llm PROFILE] [--embedding PROFILE] [--suites A,B] [--tags X,Y] [--limit N] [--concurrency 1] [--max-retries 2] [--retry-backoff 2.0] [--resume DIR] [--dry-run] [--stream | --no-stream] [--time-budget SEC] [--wrapup-reserve SEC]
```

### `tome config`
```text
tome config show [--kb NAME] [--key DOTTED_KEY]
tome config set <key> <value> [--kb NAME]
tome config toggle-tool --kb NAME <tool_name> {on,off,true,false,auto}
tome config use-llm <profile_name>
tome config use-model {solver_text,vision,embedding} <profile_name>
```

---

## 3. 典型使用流程

```bash
# 首次环境初始化
tome init

# 新建知识库并放入文档
tome kb-init gpu_exam --domain "GPU 架构与编程"
# 将课件、笔记、教材、公式卡放入 kb/gpu_exam/sources/<collection>/

# 建库与检索验证
tome build --kb gpu_exam --full
tome search --kb gpu_exam "共享内存 Bank Conflict" --top-k 5

# 考前离线就绪检查与启动工作台
tome doctor --kb gpu_exam
tome exam --kb gpu_exam

# 配置模型并跑评测冒烟
tome config set models.profiles.qwen4-text.model qwen4-35b-a3b
tome config set models.profiles.qwen4-text.max_tokens 16384
tome bench --kb gpu_exam --dataset kb/gpu_exam/benchmarks/gpu_603.jsonl --dry-run
tome bench --kb gpu_exam --dataset kb/gpu_exam/benchmarks/gpu_603.jsonl --limit 5 --concurrency 2
```

---

## 4. 源码模块与测试

| 路径 | 职责 |
| --- | --- |
| `src/tome/config.py` | 全局/KB 配置加载、环境变量解析、原子 YAML 读写 |
| `src/tome/doctor.py` | 考前离线就绪检查引擎（供 `tome doctor` 与 Web `/api/doctor` 调用） |
| `src/tome/models.py` | 公共 dataclass 模型 |
| `src/tome/question.py` | 单块题目解析与不定项答案规范化 |
| `src/tome/llm/client.py` | OpenAI-compatible 同步/SSE 客户端与错误分类 |
| `src/tome/embeddings/` | 统一 OpenAI-compatible 向量后端（支持绑定本地 `ServiceManager`）与模型下载校验器 |
| `src/tome/kb/` | `tokenizer`、`chunkers`、`store`、`builder`、`retriever` |
| `src/tome/tools/` | `registry`、`knowledge`、`python_calc`、`_python_worker` |
| `src/tome/agent/` | `prompts`、`solver` |
| `src/tome/benchmark/` | `schema`、`grading`、`metrics`、`runner` |
| `src/tome/services/` | 模型服务进程托管（启动命令、健康检查、独占 GPU 切换与退出清理） |
| `src/tome/ocr/` | 可拔插 OCR 后端（`VlmOcrBackend`、`RapidOcrBackend`）、图片预处理与通用规则拆分器 |
| `src/tome/exam/` | 考场流水线状态机、连续题流管理、会话落盘恢复与结果导出 |
| `src/tome/web/` | FastAPI 路由、SSE 事件流与本地单页工作台前端 |
| `src/tome/cli.py` | `tome` 命令行调度 |

运行离线单元测试（全部基于 Mock，不依赖外部网络或 API Key）：

```bash
python3 -m pytest -v
```
