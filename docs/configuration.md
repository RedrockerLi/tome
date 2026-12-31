# 配置指南

`tome` 使用三层配置体系：

| 文件 | 作用范围 | 是否入库 |
| --- | --- | --- |
| `.env` | 敏感凭据（API Key） | 否（已忽略，仓库仅提供 `.env.example`） |
| `config.yaml` | 全局配置：统一模型 Profile 与角色绑定、本地服务命令、OCR/工作台偏好、默认下载清单 | 否（已忽略，仓库仅提供 `config.example.yaml`） |
| `kb/<name>/profile.yaml` | 单学科知识库配置：集合与切分器、工具开关与门控词、检索参数、提示词、同义词 | 否（`/kb/` 已整体忽略） |

---

## 1. `.env` 凭据配置

运行 `tome init` 时，若 `.env` 不存在，会从 `.env.example` 自动复制生成。

```env
OPENAI_API_KEY=sk-your-llm-key
EMBEDDING_API_KEY=sk-your-embedding-key
```

**凭据读取规则**：
- 各模型 Profile 按 `api_key_env` 指定的环境变量名读取 Key；若未设置且 `api_key_env` 非空且不是 `OPENAI_API_KEY`，则回退读取 `OPENAI_API_KEY`；若 `api_key_env` 留空则不附带 `Authorization` 请求头（适用于免鉴权本地服务）。
- 所有运行产物（`meta.json`、`summary.json`、`report.md`）与 Web 设置接口均不输出 API Key 明文。

---

## 2. 全局配置：`config.yaml`

仓库仅版本化模板文件 `config.example.yaml`，本机真实配置 `config.yaml` 已加入 `.gitignore`。首次使用前运行 `tome init` 或执行 `cp config.example.yaml config.yaml` 生成本地配置；若缺少 `config.yaml`，加载全局配置时会直接报错并提示复制模板。

### 完整示例

```yaml
models:
  solver_text: qwen4-text
  vision: qwen4-vision
  embedding: qwen3-embedding
  profiles:
    qwen4-text:
      kind: chat
      base_url: http://localhost:8800/v1
      model: qwen4-35b-a3b
      api_key_env: OPENAI_API_KEY
      service: solver_llm
      timeout_sec: 120
      temperature: 0.0
      max_tokens: 32768
      max_retries: 5
      extra_body: {}

    qwen4-vision:
      kind: chat
      base_url: http://localhost:8800/v1
      model: qwen4-35b-a3b
      api_key_env: OPENAI_API_KEY
      service: solver_vlm
      timeout_sec: 240
      temperature: 0.0
      max_tokens: 32768
      max_retries: 5
      extra_body: {}

    qwen3-embedding:
      kind: embedding
      base_url: http://127.0.0.1:3034/v1
      model: qwen3-embedding-0.6b
      api_key_env: ""
      service: embedding_local
      batch_size: 8
      max_batch_chars: 4500
      timeout_sec: 180
      max_retries: 3

services:
  solver_vlm:
    start_command: "llama-server ... --mmproj ... --port 3033"
    stop_command: ""
    health_url: http://127.0.0.1:3033/health
    startup_timeout_sec: 180
    shutdown_timeout_sec: 20
    exclusive_gpu: true
  solver_llm:
    start_command: "llama-server ... --no-mmproj --port 3033"
    stop_command: ""
    health_url: http://127.0.0.1:3033/health
    startup_timeout_sec: 180
    shutdown_timeout_sec: 20
    exclusive_gpu: true
  embedding_local:
    start_command: "llama-server -m models/embeddings/Qwen3-Embedding-0.6B-Q8_0.gguf --alias qwen3-embedding-0.6b --embedding --pooling last --no-webui -c 8192 -b 8192 -ub 8192 -np 1 -ngl 0 -t 12 -tb 12 --host 127.0.0.1 --port 3034"
    stop_command: ""
    health_url: http://127.0.0.1:3034/health
    startup_timeout_sec: 90
    shutdown_timeout_sec: 15
    exclusive_gpu: false

runtime:
  kb_root: kb
  runs_dir: runs

ocr:
  default_backend: cpu
  max_image_side: 2048
  cpu:
    engine: rapidocr
    package: rapidocr

exam:
  host: 127.0.0.1
  port: 8765
  auto_switch_after_ocr: true
  concurrency: 1

downloads:
  embedding:
    model_path: models/embeddings/Qwen3-Embedding-0.6B-Q8_0.gguf
    repo: Qwen/Qwen3-Embedding-0.6B-GGUF
    filename: Qwen3-Embedding-0.6B-Q8_0.gguf
    revision: main
    size_bytes: 639150592
    sha256: "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439"
    mirrors:
      - https://hf-mirror.com
      - https://huggingface.co
```

### 字段说明

#### `models`（角色绑定与模型 Profile 池）

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `models.solver_text` | string | 首个 `chat` profile | 纯文本解题使用的 Profile 名（未传 `--llm` 时生效） |
| `models.vision` | string | `""` | 多模态解题与 VLM 识图/框选精识使用的 Profile 名；留空时复用 `solver_text` |
| `models.embedding` | string | 首个 `embedding` profile | 知识库建库与检索使用的 Profile 名（未传 `--embedding` 时生效） |
| `profiles.<name>.kind` | string | `"chat"` | `chat`（对话/视觉）或 `embedding`（向量） |
| `profiles.<name>.base_url` | string | — | OpenAI-compatible 接口根地址（直连本地端口、本地网关或云端 API 均可） |
| `profiles.<name>.model` | string | `""`（必填） | 请求体中的模型名称 |
| `profiles.<name>.api_key_env` | string | `""` | 凭据环境变量名；本地免鉴权服务可留空 |
| `profiles.<name>.service` | string | `""` | 可选绑定的本地服务名（对应 `services.<name>`）；调用前自动确保该服务就绪，留空表示外部服务 |
| `profiles.<name>.timeout_sec` | float | `120.0` / `180.0` | 单次请求超时时间（秒） |
| `profiles.<name>.max_retries` | int | `5` / `3` | 可重试错误自动重试次数 |
| `profiles.<name>.temperature` | float | `0.0` | 仅 `chat`：采样温度 |
| `profiles.<name>.max_tokens` | int | `4096` | 仅 `chat`：单次响应最大输出 token（思考模型同时包含思维链与正文） |
| `profiles.<name>.extra_body` | object | `{}` | 仅 `chat`：合并进请求 JSON 顶层的扩展字段（如 `chat_template_kwargs`） |
| `profiles.<name>.batch_size` | int | `8` | 仅 `embedding`：单批最大文本条数 |
| `profiles.<name>.max_batch_chars` | int | `4500` | 仅 `embedding`：单批最大字符总量 |

**`max_tokens` 与思考模式建议**：
- 推理模型同时把思维链与最终答案计入 `max_tokens`。对于 128K 上下文窗口，推荐设为 `16384` 或 `32768`，同时预留输入空间。

#### `services`（本地模型服务托管）

`services.<name>` 与模型调用接口完全解耦，所有需要本机托管的进程（`solver_llm`、`solver_vlm`、`embedding_local` 等）统一在此定义：

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `services.<name>.start_command` | string \| string[] | `""` | 启动命令（默认以项目根目录作为 `cwd`，兼容 `systemd-run --user --scope ... -- llama-server ...`） |
| `services.<name>.stop_command` | string \| string[] | `""` | 可选自定义停止命令；留空则向托管进程组发送 `SIGTERM`/`SIGKILL` |
| `services.<name>.health_url` | string | `""` | 健康检查地址；已在线的外部服务自动复用且退出时不关闭 |
| `services.<name>.startup_timeout_sec` | float | `180` | 启动等待健康就绪的超时秒数 |
| `services.<name>.shutdown_timeout_sec` | float | `20` | 停止服务等待退出的超时秒数 |
| `services.<name>.exclusive_gpu` | bool | `true` | 为 `true` 时，切换启动前自动停止其他由 `tome` 托管的独占 GPU 服务；纯 CPU Embedding 设为 `false` |

#### `runtime`、`ocr`、`exam` 与 `downloads`

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `runtime.kb_root` / `runtime.runs_dir` | string | `kb` / `runs` | 知识库与运行产物根目录 |
| `ocr.default_backend` | string | `"cpu"` | 默认批量 OCR 引擎：`cpu`（RapidOCR）或 `vlm`（调用 `models.vision` 整页识图） |
| `ocr.max_image_side` | int | `2048` | 图片预处理长边缩放上限（像素） |
| `ocr.cpu.engine` / `ocr.cpu.package` | string | `"rapidocr"` | CPU OCR 引擎与 `tome init` 安装包名 |
| `exam.host` / `exam.port` | string / int | `"127.0.0.1"` / `8765` | 本机 Web 工作台监听地址与端口 |
| `exam.auto_switch_after_ocr` | bool | `true` | 批量 OCR 清空后是否自动预热推理服务 |
| `exam.concurrency` | int | `1` | 考场队列求解并发度 |
| `downloads.embedding.*` | object | — | 供 `tome init` 下载并校验默认本地 GGUF 权重（`model_path`、`repo`、`filename`、`revision`、`size_bytes`、`sha256`、`mirrors`） |

---

## 3. 知识库配置：`kb/<name>/profile.yaml`

执行 `tome kb-init gpu_exam --domain "GPU 架构与编程"` 后自动生成模板文件，并创建 `sources/`、`index/`、`benchmarks/` 目录。

### 完整示例

```yaml
name: gpu_exam
domain: GPU 架构与编程（CUDA / Triton / OpenCL / CANN / 具身智能）
query_instruction: "Instruct: Given an exam question, retrieve the most relevant lecture slides, notes, textbooks, and method cards.\nQuery: "

collections:
  slides:
    chunker: record
    neighbor_window: 1
    weight: 1.05
    description: 课程课件逐页内容（含页码顺序）
  notes:
    chunker: record
    neighbor_window: 0
    weight: 1.08
    description: 课程复习笔记与考点总结
  textbooks:
    chunker: record
    neighbor_window: 1
    weight: 0.95
    description: 参考教材与官方文档（CUDA / PMPP / V100 / CANN 等）
  methods:
    chunker: section
    heading_level: 2
    max_section_chars: 3000
    neighbor_window: 0
    weight: 1.15
    description: 专项计算公式卡、代码推理方法卡与高频易错辨析卡

tools:
  search_knowledge:
    enabled: true
    default_top_k: 5
    max_top_k: 12
    max_output_chars: 4000
    prefetch_enabled: true
    per_option_prefetch: true
    prefetch_top_k: 8
    prefetch_char_budget: 6000
    per_snippet_chars: 1000
    rrf_k: 40
    dense_weight: 1.15
    lexical_weight: 1.0
  python_calc:
    enabled: false
    max_calls: 2
    timeout_sec: 5.0
    memory_limit_mb: 1024
    max_output_chars: 2000
    python_executable: ""
    libraries: [numpy, sympy, mpmath, networkx]
    custom_injections: []

agent:
  max_tool_rounds: 4
  time_budget_sec: 200.0
  wrapup_reserve_sec: 40.0
  choice_system_prompt: ""
  open_system_prompt: ""

synonyms:
  - [warp, warps, 线程束]
  - [occupancy, 占用率, 驻留率]
  - [sharedmemory, 共享内存, 共享存储器]
  - [bankconflict, bank冲突, 存储体冲突]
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

#### `tools`（按学科隔离的工具与计算器门控配置）

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `tools.search_knowledge.enabled` | bool | `true` | 是否向模型开放 `search_knowledge` 工具 |
| `tools.search_knowledge.default_top_k` | int | `5` | 工具默认返回条数 |
| `tools.search_knowledge.max_top_k` | int | `12` | 工具允许请求的最大返回条数 |
| `tools.search_knowledge.max_output_chars` | int | `4000` | 单次 `search_knowledge` 返回正文的总字符上限（`200`–`32000`） |
| `tools.search_knowledge.prefetch_enabled` | bool | `true` | 解题前是否执行默认预检索 |
| `tools.search_knowledge.per_option_prefetch` | bool | `true` | 选择题预检索时是否为实质性选项构造子查询 |
| `tools.search_knowledge.prefetch_top_k` | int | `8` | 预检索最终保留的最大片段数（`1`–`50`） |
| `tools.search_knowledge.prefetch_char_budget` | int | `6000` | 预检索拼入提示词的总字符预算（最小 `200`） |
| `tools.search_knowledge.per_snippet_chars` | int | `1000` | 单个检索片段最大字符数（预检索与主动调用共用，最小 `100`） |
| `tools.search_knowledge.rrf_k` | int | `40` | RRF 平滑常数 `1 / (rrf_k + rank)`（最小 `1`） |
| `tools.search_knowledge.dense_weight` | float | `1.15` | 向量检索分支权重（`>= 0`） |
| `tools.search_knowledge.lexical_weight` | float | `1.0` | SQLite FTS5 BM25 词法分支权重（`>= 0`） |
| `tools.python_calc.enabled` | bool | `false` | 是否向模型开放 `python_calc` 工具 |
| `tools.python_calc.max_calls` | int | `2` | 单题 `python_calc` 最大成功调用次数（`<= 0` 表示不限；失败调用不消耗成功配额） |
| `tools.python_calc.timeout_sec` | float | `5.0` | 单次子进程执行硬超时秒数（`1.0`–`30.0`） |
| `tools.python_calc.memory_limit_mb` | int | `1024` | 子进程 `RLIMIT_AS` 内存上限 MB（`256`–`4096`） |
| `tools.python_calc.max_output_chars` | int | `2000` | 单次输出字符截断上限（`200`–`8000`） |
| `tools.python_calc.python_executable` | string | `""` | 执行沙箱子进程的 Python 解释器路径；留空使用当前 `tome` 运行环境 |
| `tools.python_calc.libraries` | string[] | `["numpy", "sympy", "mpmath", "networkx"]` | 预注入的第三方计算库列表（支持 `numpy`/`sympy`/`mpmath`/`networkx`/`scipy`） |
| `tools.python_calc.custom_injections` | object[] | `[]` | 自定义预注入模块/函数列表，每项为 `{kind: "module"\|"symbol", target, alias, hint}`；保存与执行时均强制通过危险模块黑名单与标识符校验 |

#### `agent` 与 `synonyms`

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `agent.max_tool_rounds` | int | `4` | 允许工具调用的最大轮次；超限后发起 1 次无工具收尾调用 |
| `agent.time_budget_sec` | float | `200.0` | 单题总时间预算（秒）；`<= 0` 或 `null` 时关闭预算控制 |
| `agent.wrapup_reserve_sec` | float | `40.0` | 为收尾抢答预留的时间（秒）；Phase 1 软预算为 `max(0, time_budget_sec - wrapup_reserve_sec)`，进入 Phase 2 后不设硬截止 |
| `agent.choice_system_prompt` | string | `""` | 附加到内置选择题系统提示词的学科补充要求（不覆盖核心数据边界、工具插槽与尾随 JSON 规范） |
| `agent.open_system_prompt` | string | `""` | 附加到内置非选择题系统提示词的学科补充要求（不覆盖核心数据边界、工具插槽与作答规范） |
| `synonyms` | list | `[]` | 可选同义词组列表，支持字符串数组或空格分隔字符串，仅用于查询扩展 |
| `ocr_replacements` | list | `[]` | 可选学科 OCR 笔误替换表（每项为 `{from: "...", to: "..."}` 或二元列表），仅作用于该知识库的考场 OCR 输出 |

---

## 4. 使用 `tome config` 修改配置

所有写入操作均采用临时文件 + `os.replace` 原子落盘。

```bash
# 查看配置
tome config show
tome config show --key models
tome config show --kb gpu_exam
tome config show --kb gpu_exam --key tools

# 设置点分键（不传 --kb 修改 config.yaml，传 --kb 修改对应 profile.yaml）
tome config set models.profiles.qwen4-text.max_tokens 16384
tome config set tools.search_knowledge.prefetch_top_k 10 --kb gpu_exam
tome config set tools.python_calc.enabled true --kb gpu_exam

# 开关工具（修改指定学科 kb/<name>/profile.yaml 中的 tools.<tool_name>.enabled）
tome config toggle-tool --kb gpu_exam python_calc on
tome config toggle-tool --kb gpu_exam python_calc off

# 切换角色绑定的模型 profile
tome config use-llm qwen4-text
tome config use-model vision qwen4-vision
tome config use-model embedding qwen3-embedding
```

**`tome config set` 值类型自动推断规则**：
- `true` / `on` / `yes` -> `bool(True)`；`false` / `off` / `no` -> `bool(False)`
- `null` / `none` -> `None`
- 整数 / 浮点数 -> `int` / `float`
- `[...]` / `{...}` -> 通过 `json.loads` 解析为列表或字典
- 其余 -> 保留为 `str`
