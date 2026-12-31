# Benchmark 评测与数据格式

评测控制代码位于 `src/tome/benchmark/`（`schema.py`、`grading.py`、`metrics.py`、`runner.py`），统一通过 `tome bench` 执行。

---

## 1. JSONL 题库格式

评测集为 UTF-8（兼容 BOM）`.jsonl` 文件，每行一条 JSON 对象，建议存放在 `kb/<name>/benchmarks/`。

### 字段规范

| 字段 | 必填 | 类型 | 默认值 | 校验规则 |
| --- | --- | --- | --- | --- |
| `id` | 是 | string | — | 非空且数据集内唯一 |
| `question` | 是 | string | — | 非空；包含背景材料、代码与题干的完整单块文本 |
| `answer` | 是 | string | — | 非空；选择题为 `A`–`H` 字母集合（自动去重排序，且不得超出选项数量） |
| `options` | 选择题必填 | string[] | `[]` | 2–8 个非空字符串（不要依赖顺序提示，格式统一渲染为 `A. ...`） |
| `kind` | 否 | string | 含 `options` 时为 `"choice"`，否则 `"open"` | `"choice"` 或 `"open"` |
| `suite` | 否 | string | `"default"` | 任意分组名，无固定枚举 |
| `points` | 否 | number | `1.0` | 必须为正数（拒绝布尔值） |
| `tags` | 否 | string[] | `[]` | 用于 `--tags` 过滤与分标签统计 |
| `meta` | 否 | object | `{}` | 任意扩展信息（如来源编号、解析） |

### 示例

最小选择题：

```json
{"id": "gpu-01", "question": "下列关于 CUDA 共享内存 Bank Conflict 的说法正确的是？", "options": ["同周期内同一 Warp 访问同一 Bank 的同一 32 位字地址会触发广播且不产生冲突", "任意步长访问均无冲突", "共享内存无法由线程块内线程共享", "填充 2 列 tile[32][34] 可完全消除列访问冲突"], "answer": "A"}
```

多选/不定项 + 完整字段：

```json
{"id": "gpu-02", "suite": "midterm", "kind": "choice", "points": 2.0, "tags": ["共享内存", "异步传输"], "question": "关于 CUDA 异步拷贝 cudaMemcpyAsync 与页锁定内存，说法正确的有？", "options": ["使用 cudaHostAlloc 分配页锁定内存配合非默认流可实现异步 DMA", "使用 malloc 分配的可分页内存通常退化为同步阻塞", "核函数启动相对主机端是异步的", "cudaMemcpyAsync 返回后主机无需同步即可读取最终结果"], "answer": "ABC", "meta": {"source": "2026模拟卷"}}
```

开放题（暂不自动判分，报告中标记 `needs_manual_grade`）：

```json
{"id": "gpu-open-01", "suite": "essay", "kind": "open", "points": 5.0, "tags": ["SIMT"], "question": "简述传统栈式 SIMT 架构与 Volta 独立线程调度（ITS）在自旋锁场景下的行为差异。", "answer": "传统栈式 SIMT 受 LIFO 约束，若自旋线程位于栈顶且获锁线程压在栈下会永久死锁；Volta ITS 为每线程维护独立 PC 与状态，可时间交错调度至获锁线程完成解锁。"}
```

---

## 2. 运行命令与参数

```bash
# 1. 干跑校验（校验数据集、索引、工具开关与 API Key 是否存在，不调用 LLM）
tome bench --kb gpu_exam --dataset kb/gpu_exam/benchmarks/gpu_603.jsonl --dry-run

# 2. 小样本冒烟
tome bench --kb gpu_exam --dataset kb/gpu_exam/benchmarks/gpu_603.jsonl --limit 5 --concurrency 2

# 3. 按分组/标签并发评测
tome bench --kb gpu_exam \
  --dataset kb/gpu_exam/benchmarks/gpu_603.jsonl \
  --llm qwen4-text \
  --suites midterm,final \
  --tags 共享内存,全局内存 \
  --concurrency 4 \
  --max-retries 2

# 4. 断点续跑（跳过已完成题目，自动重跑 retryable_error 并覆盖旧错误行）
tome bench --kb gpu_exam \
  --dataset kb/gpu_exam/benchmarks/gpu_603.jsonl \
  --resume runs/gpu_exam_20261227_210000
```

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--kb` | 知识库名称（必填） | — |
| `--dataset` | JSONL 评测集路径（必填） | — |
| `--llm` | 指定 `config.yaml` 中的 Chat 模型 Profile | `models.solver_text` |
| `--embedding` | 临时指定 `config.yaml` 中的 Embedding 模型 Profile | `models.embedding` |
| `--suites` | 逗号分隔的 `suite` 过滤 | 全部 |
| `--tags` | 逗号分隔的 `tags` 过滤（命中任一标签即保留） | 全部 |
| `--limit` | 截取过滤后的前 `N` 题 | 全部 |
| `--concurrency` | 并发线程数 | `1` |
| `--max-retries` | 仅对 `retryable_error` 自动重试的最大次数 | `2` |
| `--retry-backoff` | 重试 `retryable_error` 前的指数退避基数（秒，上限 `30.0`） | `2.0` |
| `--resume` | 指定运行目录断点续跑（若目录不存在则自动创建并按新任务启动）；跳过已完成项，自动重跑 `retryable_error` 并覆盖 `results.jsonl` 中对应的旧错误行 | 无 |
| `--dry-run` | 仅校验环境与题库，不执行求解 | `false` |
| `--stream` / `--no-stream` | 是否启用 SSE 流式响应 | `true` |
| `--time-budget` | 覆盖 `agent.time_budget_sec`（单题软预算，单位秒，`0` 为关闭） | `profile.yaml` 配置 |
| `--wrapup-reserve` | 覆盖 `agent.wrapup_reserve_sec`（收尾抢答预留时间，单位秒） | `profile.yaml` 配置 |

---

## 3. 判分、错误分类与扩展

默认判分器 `ChoiceExactGrader` 对选择题执行字母集合精确匹配（完全一致得分，多选/漏选/错选均为 `0` 分）。

错误类型（`error_type`）：

| 值 | 含义 | 是否自动重试 |
| --- | --- | --- |
| `""` | 回答正确 | — |
| `wrong_choice` | 有效解析出选项字母，但与标准答案不一致 | 否 |
| `unparsed_pick` | 模型正常结束，但未提取出唯一有效选项集合（含自相矛盾或截断） | 否 |
| `retryable_error` | `RetryableAPIError`、超时、连接错误、临时 I/O 错误 | 是 |
| `non_retryable_error` | HTTP 4xx（除 408/425/429）、鉴权失败、配置错误等 | 否 |
| `needs_manual_grade` | `kind == "open"` 的非选择题，等待人工或自定义判分器评测 | 否 |

**扩展主观题判分器**：实现 `src/tome/benchmark/grading.py` 中的 `Grader` 协议（`grade(item, result, *, error="", error_exc=None) -> dict`），在调用 `run_benchmark(..., grader=...)` 时传入即可。

---

## 4. 输出产物

每次非干跑运行在 `runs/<kb>_<YYYYMMDD_HHMMSS>/` 下生成 4 个文件：

| 文件 | 内容 |
| --- | --- |
| `meta.json` | 脱敏运行元数据（KB 名、数据集路径、LLM profile/model/base_url、Embedding 模型、集合统计、工具开关、并发与重试参数；不含 API Key） |
| `results.jsonl` | 线程安全逐条追加的每题明细（`id`、`suite`、`kind`、`tags`、`status`、`pick`、`gold`、`pred`、`correct`、`score`、`max_score`、`error_type`、`warning`、`answer_preview`、`tool_rounds`、`tool_calls`、`prefetch_sources`、`tool_sources`、`usage`、`elapsed_sec`、`attempts`、`error`） |
| `summary.json` | 聚合指标：`overall`、`by_suite`、`by_kind`、`by_tag`、`errors`、`tools`（触发率/均次/按工具/轮次分布）、`latency`（avg/p50/p95）、`tokens` |
| `report.md` | 适合直接阅读与归档的 Markdown 评测报告 |
