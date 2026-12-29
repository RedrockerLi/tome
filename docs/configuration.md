# 配置指南

`tome` 使用三层配置体系：

| 文件 | 作用范围 | 是否入库 |
| --- | --- | --- |
| `.env` | 敏感凭据（API Key） | 否（已忽略） |
| `config.yaml` | 全局配置：LLM profile 列表、Embedding 后端、工具开关、模型下载信息、运行目录 | 是 |
| `kb/<name>/profile.yaml` | 单学科知识库配置：集合与切分器、检索参数、提示词、同义词 | 否（`/kb/` 已整体忽略） |

---

## 1. `.env` 凭据配置

运行 `tome init` 时，若 `.env` 不存在，会从 `.env.example` 自动复制生成。

```env
OPENAI_API_KEY=sk-your-llm-key
EMBEDDING_API_KEY=sk-your-embedding-key
```

**凭据读取规则**：
- LLM profile 按 `api_key_env` 指定的环境变量名读取 Key；若未设置且 `api_key_env` 不是 `OPENAI_API_KEY`，则自动回退读取 `OPENAI_API_KEY`。
- 在线 Embedding 后端（`openai_api`）按 `embedding.openai_api.api_key_env` 读取 Key，未设置时回退读取 `OPENAI_API_KEY`。
- 所有运行产物（`meta.json`、`summary.json`、`report.md`）均不包含 API Key。

---

## 2. 全局配置：`config.yaml`

### 完整示例

```yaml
default_llm: openai-default

llm_profiles:
  openai-default:
    base_url: http://localhost:8800/v1
    model: qwen4-35b-a3b
    api_key_env: OPENAI_API_KEY
    timeout_sec: 120
    temperature: 0.0
    max_tokens: 32768
    extra_body: {}

  backup-api:
    base_url: https://api.openai.com/v1
    model: gpt-4o
    api_key_env: OPENAI_API_KEY
    timeout_sec: 120
    temperature: 0.0
    max_tokens: 16384
    extra_body: {}

embedding:
  backend: llama_cpp
  llama_cpp:
    server_bin: llama-server
    model_path: models/embeddings/Qwen3-Embedding-0.6B-Q8_0.gguf
    repo: Qwen/Qwen3-Embedding-0.6B-GGUF
    filename: Qwen3-Embedding-0.6B-Q8_0.gguf
    revision: main
    size_bytes: 639150592
    sha256: "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439"
    mirrors:
      - https://hf-mirror.com
      - https://huggingface.co
    threads: 12
    batch_size: 8
    max_batch_chars: 4500
    gpu_layers: 0
    ctx_size: 8192
  openai_api:
    base_url: https://api.openai.com/v1
    model: text-embedding-3-small
    api_key_env: EMBEDDING_API_KEY
    batch_size: 32
    timeout_sec: 60

tools:
  search_knowledge:
    enabled: true
    default_top_k: 5
    max_top_k: 12
  calculator:
    enabled: false

runtime:
  kb_root: kb
  runs_dir: runs
```

### 字段说明

#### 顶层与 `llm_profiles.<name>`

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `default_llm` | string | 首个 profile 名 | 未传 `--llm` 时使用的默认 profile 名称 |
| `base_url` | string | `https://api.openai.com/v1` | OpenAI-compatible API 根地址（末尾带 `/chat/completions` 或 `/models` 会自动剥离） |
| `model` | string | `""`（必填） | 请求的模型名称 |
| `api_key_env` | string | `OPENAI_API_KEY` | 从环境变量读取 Key 的变量名 |
| `timeout_sec` | float | `120.0` | 单次请求超时时间（秒） |
| `temperature` | float | `0.0` | 采样温度 |
| `max_tokens` | int | `4096` | 单次响应最大输出 token（思考模型同时包含思维链与正文） |
| `max_retries` | int | `5` | 单次 LLM 请求遇到可重试错误时的自动重试次数 |
| `retry_backoff_sec` | float | `2.0` | 单次请求重试的指数退避基数（秒）；`429`/`503` 自动抬高基数至 `max(base * 2.5, 5.0)` |
| `retry_max_backoff_sec` | float | `60.0` | 单次请求指数退避上限（秒） |
| `extra_body` | object | `{}` | 直接合并进请求 JSON 顶层的扩展字段（如 `chat_template_kwargs`、`top_p`） |

**`max_tokens` 与思考模式建议**：
- 推理模型同时把思维链与最终答案计入 `max_tokens`。对于 128K 上下文窗口，推荐设为 `16384` 或 `32768`，同时预留输入（系统提示、预检索上下文、题面与多轮工具结果）空间；`max_tokens` 填满上下文窗口会触发服务端 `输入 + 输出 > 上下文上限` 的 HTTP 400 报错。
- 思考模式常配合长输出超时使用（如 `timeout_sec: 240`），若服务端支持开关思考，可在 `extra_body` 中传入平台对应参数。

#### `embedding`

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `backend` | string | `llama_cpp` | 可选 `llama_cpp` 或 `openai_api` |
| `llama_cpp.server_bin` | string | `llama-server` | `llama-server` 可执行文件名或绝对路径 |
| `llama_cpp.model_path` | string | `""` | GGUF 权重文件路径（相对路径基于项目根目录解析） |
| `llama_cpp.repo` | string | `""` | 下载仓库 ID（供 `tome init` 使用） |
| `llama_cpp.filename` | string | 目标文件名 | 仓库中的权重文件名 |
| `llama_cpp.revision` | string | `main` | 仓库分支或标签 |
| `llama_cpp.size_bytes` | int | `0` | 精确字节校验值（`0` 表示不校验） |
| `llama_cpp.sha256` | string | `""` | SHA256 校验值（留空表示不校验） |
| `llama_cpp.mirrors` | string[] | `["https://hf-mirror.com", "https://huggingface.co"]` | 下载镜像顺序，失败时依次回退 |
| `llama_cpp.threads` | int | `8` | CPU 推理线程数（`gpu_layers == 0` 时生效） |
| `llama_cpp.batch_size` | int | `8` | 单批最大文本条数 |
| `llama_cpp.max_batch_chars` | int | `4500` | 单批最大字符总量（防止超长 batch 溢出） |
| `llama_cpp.gpu_layers` | int | `0` | 卸载到 GPU 的层数（`0` 为纯 CPU） |
| `llama_cpp.ctx_size` | int | `8192` | `llama-server` 上下文/batch 大小 |
| `openai_api.base_url` | string | `https://api.openai.com/v1` | 在线 Embedding 接口根地址 |
| `openai_api.model` | string | `text-embedding-3-small` | 在线向量模型名 |
| `openai_api.api_key_env` | string | `EMBEDDING_API_KEY` | 在线 Embedding API Key 环境变量名 |
| `openai_api.batch_size` | int | `32` | 每次请求包含的最大文本条数 |
| `openai_api.timeout_sec` | float | `60.0` | 请求超时时间（秒） |

#### `tools`

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `tools.search_knowledge.enabled` | bool | `true` | 是否向模型开放 `search_knowledge` 工具 |
| `tools.search_knowledge.default_top_k` | int | `5` | 工具默认返回条数 |
| `tools.search_knowledge.max_top_k` | int | `12` | 工具允许请求的最大返回条数 |
| `tools.calculator.enabled` | bool \| `"auto"` | `false` | `false` 关闭、`true` 始终开放、`"auto"` 按题面计算特征自动门控开放 `calculate` |
| `tools.calculator.max_calls` | int | `2` | 单题 `calculate` 最大调用次数（`<= 0` 表示不限） |
| `tools.calculator.max_steps` | int | `24` | 单次 `steps` 批量计算允许的最大表达式步数 |
| `tools.calculator.gate_extra_keywords` | string[] | `[]` | `auto` 门控模式下的可选额外触发关键词 |

#### `runtime`

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `kb_root` | string | `kb` | 知识库根目录 |
| `runs_dir` | string | `runs` | Benchmark 与考场会话运行产物根目录 |

#### `services`、`ocr` 与 `exam`（考场工作台配置）

`services.<name>` 定义由 `tome exam` 按需托管的本地进程，与 `llm_profiles.<name>.base_url`（例如本地网关）解耦：

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `services.<name>.start_command` | string \| string[] | `""` | 启动命令（兼容 `systemd-run --user --scope ... -- llama-server ...`） |
| `services.<name>.stop_command` | string \| string[] | `""` | 可选自定义停止命令；留空则向托管进程组发送 `SIGTERM`/`SIGKILL` |
| `services.<name>.health_url` | string | `""` | 直连健康检查地址（如 `http://127.0.0.1:3033/health`）；已在线的外部服务自动复用且退出时不关闭 |
| `services.<name>.startup_timeout_sec` | float | `180` | 启动等待健康就绪的超时秒数 |
| `services.<name>.shutdown_timeout_sec` | float | `20` | 停止服务等待退出的超时秒数 |
| `services.<name>.exclusive_gpu` | bool | `true` | 为 `true` 时，切换启动前自动停止其他由 `tome` 托管的独占 GPU 服务 |
| `ocr.default_backend` | string | `"cpu"` | 默认 OCR 后端：`cpu`（RapidOCR 极速建流）或 `vlm`（整页视觉模型） |
| `ocr.max_image_side` | int | `2048` | OCR 预处理图片长边缩放上限（像素） |
| `ocr.vlm.*` | object | — | VLM 接口参数（`base_url`、`model`、`api_key_env`、`service`、`timeout_sec`（默认 `240`）、`temperature`、`max_tokens`、`extra_body`），同时用于整页 VLM OCR 与框选局部精识 |
| `ocr.cpu.engine` / `ocr.cpu.package` | string | `"rapidocr"` | CPU OCR 实现引擎与 `tome init` 安装包名（支持 `rapidocr` v3 与 `rapidocr_onnxruntime`） |
| `exam.host` / `exam.port` | string / int | `"127.0.0.1"` / `8765` | 本机 Web 工作台监听地址与端口 |
| `exam.solver_service` | string | `"solver_llm"` | 纯文本推理服务名（对应 `services.<name>`） |
| `exam.solver_vlm_service` | string | `"solver_vlm"` | 多模态推理服务名（含 `--mmproj`，供附图求解与局部 VLM 精识使用） |
| `exam.solver_vision_mode` | string | `"auto"` | 看图求解调度策略：`auto`（无图用纯文本，有附图或局部精识自动切至多模态）、`always`（全程多模态）、`off`（仅纯文本） |
| `exam.auto_switch_after_ocr` | bool | `true` | 批量 OCR 清空后是否自动切换并预热推理后端 |
| `exam.concurrency` | int | `1` | 考场队列求解并发度 |

---

## 3. 知识库配置：`kb/<name>/profile.yaml`

执行 `tome kb-init operating_systems --domain "操作系统"` 后自动生成模板文件，并创建 `sources/`、`index/`、`benchmarks/` 目录。

### 完整示例

```yaml
name: operating_systems
domain: 操作系统（进程管理 / 内存管理 / 文件系统 / I/O 与死锁）
query_instruction: "Instruct: Given an exam question, retrieve the most relevant lecture slides, notes, textbooks, and method cards.\nQuery: "

collections:
  slides:
    chunker: page
    chunk_size: 1400
    overlap: 120
    neighbor_window: 1
    weight: 1.05
    description: 课程课件逐页内容
  notes:
    chunker: record
    neighbor_window: 0
    weight: 1.08
    description: 复习笔记与考点总结
  textbooks:
    chunker: sliding
    chunk_size: 900
    overlap: 120
    neighbor_window: 1
    weight: 0.95
    description: 参考教材正文
  methods:
    chunker: section
    heading_level: 2
    max_section_chars: 3000
    neighbor_window: 0
    weight: 1.15
    description: 公式卡与算法推演步骤卡

retrieval:
  prefetch_enabled: true
  per_option_prefetch: true
  prefetch_top_k: 8
  prefetch_char_budget: 6000
  per_snippet_chars: 1000
  rrf_k: 40
  dense_weight: 1.15
  lexical_weight: 1.0

agent:
  max_tool_rounds: 4
  time_budget_sec: 200.0
  wrapup_reserve_sec: 40.0
  choice_system_prompt: ""
  open_system_prompt: ""

synonyms:
  - [virtual memory, 虚拟内存, 虚存]
  - [page fault, 缺页, 缺页中断]
  - [deadlock, 死锁]
  - [semaphore, 信号量]
```

### 字段说明

#### 顶层字段

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `name` | string | 目录名 | 知识库标识名 |
| `domain` | string | `name` | 学科描述，自动注入系统提示词与 `search_knowledge` 描述 |
| `query_instruction` | string | `""` | 仅在编码**查询**时前置的指令文本（文档切片编码不加前缀） |

#### `collections.<collection_name>`

键名与 `kb/<name>/sources/<collection_name>/` 子目录名对应。未在 `collections` 中显式声明的子目录仍会被自动识别，按扩展名推断切分器并使用下列默认值：

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `chunker` | string \| null | `null` | `sliding` / `section` / `page` / `record`；留空按扩展名自动选择 |
| `chunk_size` | int | `900` | `sliding` / `page` 切片目标字符数 |
| `overlap` | int | `120` | 相邻切片重叠字符数 |
| `heading_level` | int | `2` | `section` 切分使用的 Markdown 标题级别（`1`–`6`） |
| `max_section_chars` | int | `3000` | `section` 单卡超长时的再切分阈值 |
| `neighbor_window` | int | `0` | 检索命中时附加的同文档前后邻块数（`seq ± N`） |
| `weight` | float | `1.0` | RRF 融合时的集合权重乘数 |
| `description` | string | `""` | 注入 `search_knowledge` 工具描述，帮助模型选择过滤集合 |

#### `retrieval`

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `prefetch_enabled` | bool | `true` | 解题前是否执行默认预检索 |
| `per_option_prefetch` | bool | `true` | 选择题预检索时是否为实质性选项构造子查询 |
| `prefetch_top_k` | int | `8` | 预检索最终保留的最大片段数 |
| `prefetch_char_budget` | int | `6000` | 预检索拼入提示词的总字符预算 |
| `tool_char_budget` | int | `4000` | 单次 `search_knowledge` 工具调用返回正文的总字符预算（最小 `500`） |
| `per_snippet_chars` | int | `1000` | 单个检索片段最大字符数（预检索与工具返回共用） |
| `rrf_k` | float | `40` | RRF 平滑常数 `1 / (rrf_k + rank)` |
| `dense_weight` | float | `1.15` | 向量检索分支权重 |
| `lexical_weight` | float | `1.0` | SQLite FTS5 BM25 词法分支权重 |

#### `agent` 与 `synonyms`

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `agent.max_tool_rounds` | int | `4` | 允许工具调用的最大轮次；超限后发起 1 次无工具收尾调用 |
| `agent.time_budget_sec` | float | `200.0` | 单题总时间预算（秒）；`<= 0` 或 `null` 时关闭预算控制 |
| `agent.wrapup_reserve_sec` | float | `40.0` | 为收尾抢答预留的时间（秒）；Phase 1 软预算为 `max(0, time_budget_sec - wrapup_reserve_sec)`，进入 Phase 2 后不设硬截止 |
| `agent.choice_system_prompt` | string | `""` | 自定义选择题系统提示词（留空使用内置模板） |
| `agent.open_system_prompt` | string | `""` | 自定义非选择题系统提示词（留空使用内置模板） |
| `synonyms` | list | `[]` | 可选同义词组列表，支持字符串数组或空格分隔字符串，仅用于查询扩展 |
| `ocr_replacements` | list | `[]` | 可选学科 OCR 笔误替换表（每项为 `{from: "...", to: "..."}` 或二元列表），仅作用于该知识库的考场 OCR 输出 |

---

## 4. 使用 `tome config` 修改配置

所有写入操作均采用临时文件 + `os.replace` 原子落盘。

```bash
# 查看配置
tome config show
tome config show --key llm_profiles
tome config show --kb operating_systems
tome config show --key tools

# 设置点分键（不传 --kb 修改 config.yaml，传 --kb 修改对应 profile.yaml）
tome config set llm_profiles.openai-default.max_tokens 16384
tome config set retrieval.prefetch_top_k 10 --kb operating_systems
tome config set tools.calculator.enabled true

# 开关工具（修改全局 config.yaml 中的 tools.<tool_name>.enabled）
tome config toggle-tool calculator on
tome config toggle-tool calculator auto
tome config toggle-tool calculator off

# 切换默认 LLM profile
tome config use-llm backup-api
```

**`tome config set` 值类型自动推断规则**：
- `true` / `on` / `yes` -> `bool(True)`；`false` / `off` / `no` -> `bool(False)`
- `null` / `none` -> `None`
- 整数 / 浮点数 -> `int` / `float`
- `[...]` / `{...}` -> 通过 `json.loads` 解析为列表或字典
- 其余 -> 保留为 `str`
