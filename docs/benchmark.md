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
{"id": "os-01", "question": "下列关于缺页中断的说法正确的是？", "options": ["由硬件和操作系统协同处理", "属于正常返回不重新执行指令", "必然导致进程终止", "只有单级页表会产生缺页"], "answer": "A"}
```

多选/不定项 + 完整字段：

```json
{"id": "os-02", "suite": "midterm", "kind": "choice", "points": 2.0, "tags": ["内存管理", "分页"], "question": "某系统采用 32 位虚拟地址、4 KiB 页面、每页表项 4 B。\n\n关于二级页表说法正确的有？", "options": ["页内偏移占 12 位", "一级页表与二级页表各占 10 位", "单个二级页表大小恰好为 4 KiB", "所有进程必须始终驻留全部二级页表"], "answer": "ABC", "meta": {"source": "2024期中"}}
```

开放题（暂不自动判分，报告中标记 `needs_manual_grade`）：

```json
{"id": "os-open-01", "suite": "essay", "kind": "open", "points": 5.0, "tags": ["死锁"], "question": "简述银行家算法与死锁检测算法的区别。", "answer": "银行家算法在分配前进行安全性预判以避免进入不安全状态；死锁检测允许分配并定期检查资源分配图是否存在环或可简化序列。"}
```

---

## 2. 运行命令与参数

```bash
# 1. 干跑校验（校验数据集、索引、工具开关与 API Key 是否存在，不调用 LLM）
tome bench --kb operating_systems --dataset kb/operating_systems/benchmarks/os_bench.jsonl --dry-run

# 2. 小样本冒烟
tome bench --kb operating_systems --dataset kb/operating_systems/benchmarks/os_bench.jsonl --limit 5 --concurrency 2

# 3. 按分组/标签并发评测
tome bench --kb operating_systems \
  --dataset kb/operating_systems/benchmarks/os_bench.jsonl \
  --llm openai-default \
  --suites midterm,final \
  --tags 内存管理,分页 \
  --concurrency 4 \
  --max-retries 2

# 4. 断点续跑（跳过已完成题目，自动重跑 retryable_error 并覆盖旧错误行）
tome bench --kb operating_systems \
  --dataset kb/operating_systems/benchmarks/os_bench.jsonl \
  --resume runs/operating_systems_20261227_210000
```

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--kb` | 知识库名称（必填） | — |
| `--dataset` | JSONL 评测集路径（必填） | — |
| `--llm` | 指定 `config.yaml` 中的 LLM profile | `default_llm` |
| `--embedding-backend` | 临时覆盖 Embedding 后端（`llama_cpp` / `openai_api`） | `config.yaml` 配置 |
| `--suites` | 逗号分隔的 `suite` 过滤 | 全部 |
| `--tags` | 逗号分隔的 `tags` 过滤（命中任一标签即保留） | 全部 |
| `--limit` | 截取过滤后的前 `N` 题 | 全部 |
| `--concurrency` | 并发线程数 | `4` |
| `--max-retries` | 仅对 `retryable_error` 自动重试的最大次数 | `2` |
| `--retry-backoff` | 重试 `retryable_error` 前的指数退避基数（秒，上限 `30.0`） | `2.0` |
| `--resume` | 指定已有运行目录断点续跑，跳过已完成项，自动重跑 `retryable_error` 并覆盖 `results.jsonl` 中对应的旧错误行 | 无 |
| `--dry-run` | 仅校验环境与题库，不执行求解 | `false` |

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
