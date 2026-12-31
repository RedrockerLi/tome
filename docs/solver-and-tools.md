# 解题引擎与工具系统

`TomeSolver` 负责将单块题目文本送入统一的「预检索 + 多轮 Tool Calling + 答案规范化」流程，单题 CLI（`tome solve`）与批量评测（`tome bench`）共用同一实现。

---

## 1. 单块题目解析与答案规范化

### 单块输入
题目始终作为**一个完整文本块**输入（背景材料、代码段、题干与选项放在同一字符串中），框架不做「公共材料 / 题干」拆分。

### 选择题识别规则
- 自动剥离开头题型标记（如 `（单选题）`、`[多选]`、`(不定项)`）；
- 识别末尾连续选项 `A`–`H`（支持 `A.`、`A、`、`A:`、`(A)`、`[A]` 等多行或行内格式）；
- **所有选择题统一按不定项选择处理**，由模型自行识别正向/反向设问；末尾 JSON 中 `true` 始终表示应入选、`false` 表示不选，`answer` 与所有 `true` 项严格一致。

### 答案规范化
选择题模型输出通过 `normalize_choice_answer(raw_text, labels)` 处理：
1. 优先解析回答末尾的独立 JSON 代码块（`{"judgments": {"A": true, ...}, "answer": "AC"}`），其中 `true` 表示应入选；校验 `answer` 合法性并与逐项 `judgments` 交叉核对；若 `answer` 缺失但 `judgments` 完整，按值为 `true` 的项推导出规范答案；若两者冲突，保留提取结果并写入人工复核提示（同时交叉核对正文逐项判断是否与 `answer` 一致）；
2. 未附带末尾 JSON 代码块时，回退至末行 `最终答案 <字母>`（兼容 `答案：`、`正确选项：` 与纯字母末行）；若正文逐项判断完整且既不匹配 `true` 集合也不匹配 `false` 集合，则清空 `pick` 并报冲突警告；
3. 若同一选项自相矛盾或未提取出有效字母，则清空 `pick` 并写入 `warning`（Benchmark 中记为 `unparsed_pick`）。

---

## 2. 解题执行流程（`TomeSolver`）

```text
1. parse_question(question_text)
2. 计算 Phase-1 软截止时间 soft_deadline（当 agent.time_budget_sec > 0 时为 t0 + max(0, time_budget_sec - wrapup_reserve_sec)）
3. 若 tools.search_knowledge.prefetch_enabled == true：
     执行 1 次 batched HybridRetriever.prefetch() -> 拼入用户消息
4. 根据当前知识库 kb/<name>/profile.yaml 中的 tools 配置构建 ToolRegistry（按开关与门控规则动态注册工具）
5. Phase 1（受 soft_deadline 约束）：
     - 预检索完成或每轮工具调用前后若已达到 soft_deadline，直接进入 Phase 2 收尾
     - 最多循环 agent.max_tool_rounds 轮，每次调用向 OpenAICompatClient.chat_completions() 传入 deadline=soft_deadline
     - 若 SSE 流在 soft_deadline 被软截断，或退避/冷却/连接耗尽软预算抛出 DeadlineExceededError：
       保留已生成的完整思维链与部分草稿（丢弃未完整生成的 tool_calls），直接进入 Phase 2 收尾
     - 若无 tool_calls 且未截断：结束循环，取最终正文
6. Phase 2（收尾抢答，不设硬截止）：
     - 若触发原因是 time_budget：若有已生成的思维链或草稿，以 role="assistant" 完整附入（使用 content 字段），再追加 role="user" 收尾提示词要求基于已有思考尽快作答；否则合并或追加无草稿收尾提示词
     - 若触发原因是 max_tool_rounds：追加轮次上限收尾提示
     - 携带相同的 tools 定义与 tool_choice="none"（无工具时传 tools=None），以 deadline=None 发起 1 次最终调用（保持前缀以复用 KV cache，等待模型返回完整答案）
7. 选择题执行 normalize_choice_answer()，返回 SolveResult
```

`SolveResult` 包含：`status`、`answer`、`pick`、`reasoning`、`warning`、`prefetch_sources`、`tool_sources`、`tool_calls`、`tool_rounds`、`usage`、`elapsed_sec`、`error`、`wrapup_reason`（`""` / `"max_tool_rounds"` / `"time_budget"`）、`python_calc_exposed`，以及用于考场复核风险评估的诊断信号字段。

---

## 3. 内置工具

### `search_knowledge`
- 开关与参数：统一收口于 `tools.search_knowledge`，涵盖主动调用（`enabled`、`default_top_k`、`max_top_k`、`max_output_chars`）、题前自动预检（`prefetch_enabled`、`per_option_prefetch`、`prefetch_top_k`、`prefetch_char_budget`）以及预检与主动调用共用的混合检索参数（`per_snippet_chars`、`rrf_k`、`dense_weight`、`lexical_weight`）。
- 参数：
  - `query`（必填，string）：检索查询（概念、公式、API、条款或单个选项）
  - `top_k`（可选，integer）：返回条数，范围 `1..max_top_k`（默认 `default_top_k`）
  - `collection`（可选，string）：动态枚举 `["all", ...当前知识库实际存在的集合]`
- 特性：当前知识库的集合名称、条目数与 `profile.yaml` 中的 `description` 会自动注入工具描述；自动跳过预检索或前序工具调用中已返回过的 `chunk_id`（并在返回中附 `skipped_duplicates`、`skipped_titles` 与提示），按 `tools.search_knowledge.max_output_chars`（默认 `4000`，范围 `200`–`32000`）限制单次工具返回的正文总长度（超限置 `truncated_by_budget: true`）；所有新命中的来源都会追加到 `tool_sources`。

### `python_calc`
- 开关：`tools.python_calc.enabled`（布尔值，默认 `false`），单题成功配额 `tools.python_calc.max_calls`（默认 `2`，失败调用不计入成功配额并另设失败上限 `max(4, max_calls * 2)`），超时 `timeout_sec`（默认 `5.0`）、内存上限 `memory_limit_mb`（默认 `1024`）、输出上限 `max_output_chars`（默认 `2000`），可选执行环境 `python_executable`（留空使用当前运行时），预注入第三方计算库 `tools.python_calc.libraries`（默认 `["numpy", "sympy", "mpmath", "networkx"]`），以及自定义注入列表 `tools.python_calc.custom_injections`（支持模块与指定函数/符号）。
- 在 Web 设置页独立的「工具配置」标签页中，各工具以与「本地服务」一致的卡片模型管理；`python_calc` 卡片内支持选择/探测 Python 执行环境、一键快速选择基础计算库、浏览模块导出符号并逐项检验自定义注入项是否可用或被安全拦截。
- 通过命令行按学科一键切换（写入 `kb/<name>/profile.yaml`）：
  ```bash
  tome config toggle-tool --kb gpu_exam python_calc on
  tome config toggle-tool --kb gpu_exam python_calc off
  ```
- **单题配额与 KV Cache 保持**：单题调用达到 `max_calls` 上限时，工具返回配额耗尽错误提示，请求前缀中的 `tools` 列表保持不变以复用 KV cache。
- **受控预注入执行与白名单 `import` 绑定**：在独立子进程（`<python_executable> -E _python_worker.py`，启动时剔除脚本目录与空 CWD 项）中执行完整标准 Python 3 代码（`**` 为幂，`^` 为按位异或），唯一入参为 `code`：
  - **白名单 `import` 容错绑定**：AST 层仅允许引用当前已预注入模块/符号（常驻标准库、已启用基础库、自定义注入项）的 `import` / `from ... import ...`，并改写为对预加载对象字典的只读查找；不暴露 `__import__`，拒绝相对导入、通配符导入以及任意未授权/系统模块导入。
  - **始终预注入标准库与别名**：`math`、`cmath`、`fractions`、`decimal`、`statistics`、`itertools`、`functools`、`collections`、`heapq`、`bisect`、`operator`、`struct`、`re`、`json`，以及 `pi`、`e`、`ceil`、`floor`、`sqrt`、`log`、`log2`、`log10`、`gcd`、`lcm`、`comb`、`perm`、`Fraction`、`Decimal`、`Counter` 等直出名称。
  - **始终预注入领域 helper**：IEEE binary32 舍入（`f32`、`fadd_rn`、`fsub_rn`、`fmul_rn`、`fdiv_rn`、`fma_rn`、`ulp32`）与位运算（`popc`、`ffs`、`bit_and`、`bit_or`、`bit_xor`、`shl`、`shr`）。
  - **按设置预注入第三方库与自定义项**：仅预注入 `tools.python_calc.libraries` 中启用的库（`numpy` → `np`/`numpy`，`sympy` → `sp`/`sympy`，`mpmath` → `mp`/`mpmath`，`networkx` → `nx`/`networkx`，`scipy` → `scipy` 及其常用子模块）与 `custom_injections` 中的模块/函数，并在工具描述与 `ToolSpec.prompt_hint` 中同步关键库/自定义别名提示（系统提示词仅从 `ToolRegistry.prompt_hints()` 动态汇总，不硬编码工具详情）。
  - **四层隔离**：危险模块硬黑名单、静态 AST 拦截 dunder 反射/危险内置/I/O 属性/非白名单导入、受限 `__builtins__`（禁 `open`/`exec`/`eval`/`getattr` 等）、加载预注入项后立即挂载 `sys.addaudithook` 阻断进程派生/网络/写入与越界读文件，配合 `RLIMIT_AS`/`RLIMIT_CPU`/`RLIMIT_FSIZE=0` 及进程组超时强杀；通过独立 POSIX 管道传回 JSON 结果（支持 `print(...)`、末尾表达式与 `result = ...`）。

---

## 4. 扩展自定义工具

在 `src/tome/tools/registry.py` 中使用 `ToolSpec` 与 `ToolRegistry` 注册任意工具：

```python
from tome.tools import ToolRegistry, ToolSpec

registry = ToolRegistry()
registry.register(
    ToolSpec(
        name="my_tool",
        description="Describe when the model should call this tool.",
        parameters={
            "type": "object",
            "properties": {
                "arg": {"type": "string", "description": "Input value."},
            },
            "required": ["arg"],
        },
        handler=lambda arg: {"output": arg},
        prompt_hint="Optional short hint injected into the system prompt's tool section.",
    )
)
```

`ToolRegistry.prompt_hints()` 收集所有已注册工具的非空 `prompt_hint`，由 `build_system_prompt()` 动态插入 `【可用工具】` 段落；未设置 `prompt_hint` 的工具仍通过 OpenAI tool schema 和通用工具引导生效。`registry.execute(name, arguments_json)` 捕获参数 JSON 错误与处理器异常，始终返回合法 JSON 字符串，不会中断推理循环。

---

## 5. LLM 客户端与流式/思考兼容

`OpenAICompatClient`（`src/tome/llm/client.py`）支持任意 OpenAI-compatible `/chat/completions` 接口：
- **默认 SSE 流式与可选非流式**：`OpenAICompatClient` 与 `TomeSolver` 默认使用 SSE 流式（`stream=True`），也可通过 `stream=False` 或 CLI `--no-stream` 切换为非流式；流式请求携带 `Accept: text/event-stream` 与 `Cache-Control: no-cache`，按 `index` 自动累积分片 `delta.tool_calls`（`id`、`name`、`arguments`），并通过 `on_delta` 回调实时输出 `content` 与 `reasoning`；当流式请求收到 HTTP 200 `application/json` 响应时自动回退为 JSON 解析；
- **请求级重试、退避与共享冷却门**：单次请求默认最多重试 `max_retries=5` 次，采用带抖动指数退避（基数 `retry_backoff_sec=2.0`、上限 `retry_max_backoff_sec=60.0`）；遇 `429`/`503` 自动抬高退避基数并遵循 `Retry-After`（秒数或 HTTP 日期）；客户端内维护线程安全的共享冷却时间窗，避免并发或连续题目在上游冷却期间快速连环失败；传输层错误重试时携带 `Connection: close` 重建连接；
- **回环代理绕过与连接池**：对 `localhost`、`127.0.0.1`、`::1` 及 `*.localhost` 地址自动设置 `trust_env=False`，绕过系统 HTTP 代理变量；内置连接池限制 `max_connections=32`、`max_keepalive_connections=16`、`keepalive_expiry=30.0`；
- **SSE 错误与截断检测**：自动解包 SSE 包装的错误响应体并折叠换行；流内 `error` 对象按状态码区分可重试与不可重试；流在未收到 `finish_reason` 且未收到 `[DONE]` 时提前结束会判定为 `RetryableAPIError` 并触发重试；
- **思考内容分离**：同时兼容 `reasoning_content` / `reasoning` 字段以及正文中的 `<think>...</think>` 标签，剥离后存入 `ChatResponse.reasoning`；
- **异常分类**：
  - `DeadlineExceededError`（`RetryableAPIError` 子类）：Phase 1 软预算在请求前、冷却等待、重试退避或超时时耗尽，不触发内部重试
  - `RetryableAPIError`：超时、传输错误、HTTP `408` / `425` / `429` / `500` / `502` / `503` / `504`、流提前截断及可重试流内错误（保留 `retry_after` 秒数）
  - `NonRetryableAPIError`：缺少 API Key、缺少模型名、无效 `base_url`、其他 4xx 错误及 4xx 非重试流内错误码
- **可选 `deadline` 参数与 SSE 软截断**：传入单调时钟 `deadline` 时，客户端动态收紧单次请求超时、阻止越界冷却/退避等待；流式读取使用逐行检查配合真实时钟看门狗 Timer 打断阻塞读取，命中后完整保留已收到的 `reasoning`（含未闭合 `<think>` 标签）与 `content`，丢弃未完成的 `tool_calls`，返回 `ChatResponse(..., finish_reason="time_budget", truncated_by_deadline=True)`。

---

## 6. 单题求解命令行

```bash
# 直接传入题目文本
tome solve --kb gpu_exam "关于 CUDA 共享内存 Bank Conflict，下列正确的是？\nA. 同址广播不产生冲突\nB. 任意步长均无冲突"

# 从文件读取完整题目，默认流式输出并指定模型 profile
tome solve --kb gpu_exam --file question.txt --llm qwen4-text

# 关闭流式输出或临时指定时间预算
tome solve --kb gpu_exam --file question.txt --llm qwen4-text --no-stream --time-budget 180
```

标准输出打印最终答案；标准错误打印工具调用轨迹、`status`、`pick`、`tool_rounds`、`tool_calls`、`tokens`、`elapsed` 与引用来源列表。
