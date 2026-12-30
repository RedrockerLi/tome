# tome

领域无关的通用 LLM + RAG 做题与评测框架，提供文档入库、SQLite FTS5 + NumPy 向量混合检索、OpenAI-compatible Tool Calling 推理以及并发 Benchmark 评测。

## 架构概览

```text
文档 (PDF / EPUB / MD / TXT / JSONL)
  └─▶ 动态 Collection + 通用切分器 (sliding / section / page / record)
        └─▶ 内容哈希增量比对 ─▶ SQLite FTS5 (BM25) + NumPy vectors.npz (float16)

单块题目文本
  └─▶ 题目解析（选择题统一不定项）
        └─▶ 批量预检索 prefetch（主查询 + 实质性选项子查询，RRF 融合 + 邻块扩展）
              └─▶ LLM + Tool Calling（search_knowledge / 可开关 python_calc）
                    └─▶ 答案规范化与 Benchmark 确定性判分
```
## 安装与初始化

### 1. 安装包

```bash
# 常规安装（自动安装 pyproject.toml 中的核心依赖）
pip install -e .

# 安装含考场 Web 工作台的可选依赖
pip install -e ".[exam]"

# 如需使用离线 CPU RapidOCR
pip install -e ".[exam,cpu-ocr]"

# 复用已装齐依赖的环境，不下载额外包
python3 -m pip install --no-build-isolation --no-deps -e .
```

### 2. 初始化工作区与模型

```bash
tome init
```

`tome init` 执行以下操作：
- 若 `config.yaml` 不存在，从 `config.example.yaml` 复制生成 `config.yaml`（已有 `config.yaml` 保持不变）；
- 创建 `kb/`、`runs/`、`models/embeddings/` 目录；
- 若 `.env` 不存在，从 `.env.example` 复制生成 `.env`（已有 `.env` 保持不变）；
- 检查 `llama-server` 是否可用，并按 `config.yaml` 中 `downloads.embedding` 的镜像源自动下载并校验 `Qwen3-Embedding-0.6B-Q8_0.gguf`（支持 HTTP 206 断点续传与 SHA256 校验；本地已有合法文件则直接跳过）；
- 检查、安装并预热本地离线 CPU OCR 依赖 `rapidocr`（ONNX Runtime + 本地权重；已安装则校验本地权重后跳过）。

常用选项：
- `--skip-model`：跳过 Embedding 模型下载；
- `--skip-ocr`：跳过 CPU OCR 依赖安装；
- `--mirror <URL>`：指定 Embedding 下载优先镜像源；
- `--pip-index <URL>`：指定 CPU OCR 安装使用的 pip 镜像源；
- `--no-sha256`：跳过 SHA256 校验（仍校验字节大小）；
- `--force`：强制重新下载/重新安装。

### 3. 配置模型与本地服务

仓库仅提供通用模板 `config.example.yaml`，本机真实配置 `config.yaml` 已加入 `.gitignore`。可通过 `tome init` 自动生成或手动执行 `cp config.example.yaml config.yaml`，再按本机模型路径与端口修改。

`config.yaml` 使用统一的两层结构：
- `models`：定义纯文本解题（`solver_text`）、多模态（`vision`）和向量检索（`embedding`）三个角色及其 Profile（`base_url`、`model`、`api_key_env`、可选绑定本地服务 `service`）；
- `services`：统一托管本机模型进程（如 `solver_llm`、`solver_vlm`、`embedding_local`）。

在 `.env` 中填入对应环境变量（变量名与 Profile 中 `api_key_env` 对应）：

```env
OPENAI_API_KEY=your_llm_api_key
EMBEDDING_API_KEY=your_embedding_api_key
```

改用在线 Embedding 接口时，将对应 Profile 的 `service` 置空并设置 `base_url` / `model` / `api_key_env` 即可，或在 Web 工作台「⚙ 设置 → 模型配置」中直接修改：

```bash
tome config set models.profiles.qwen3-embedding.service ""
tome config set models.profiles.qwen3-embedding.base_url https://api.openai.com/v1
tome config set models.profiles.qwen3-embedding.model text-embedding-3-small
tome config set models.profiles.qwen3-embedding.api_key_env EMBEDDING_API_KEY
```

## 知识库构建与检索

### 1. 初始化新学科知识库

```bash
tome kb-init gpu_exam --domain "GPU 架构与编程"
```

将源文档放入 `kb/<name>/sources/`（支持 `.md`、`.txt`、`.pdf`、`.epub`、`.jsonl`）。一级子目录名即 Collection 名；根目录文件默认归入 `general`。

### 2. 切分器与 `profile.yaml`

在 `kb/<name>/profile.yaml` 的 `collections` 中可为任意集合配置切分器、邻块窗口、检索权重与说明（集合说明会自动注入 `search_knowledge` 工具定义）：

| 切分器 | 适用内容 | 说明 |
| --- | --- | --- |
| `sliding` | 长文本、教材 Markdown/TXT/EPUB | 按段落或句界滑窗切分（`chunk_size`、`overlap`） |
| `section` | 公式卡、方法卡、条目手册 | 按 Markdown 标题层级（默认 `##`）完整切卡，支持 `## id \| 标题` |
| `page` | 课件 PDF 或 `---` 分页文档 | 按页切分，保留同一 `doc_id` 与页序 `seq` |
| `record` | 预处理 JSONL 记录 | 每行一条 JSON，保留原始 `id` / `doc_id` / `seq` |

`record` JSONL 单行格式示例：

```json
{"id": "s1", "doc_id": "ch1", "seq": 1, "title": "标题", "body": "正文内容", "source": "来源说明", "meta": {}}
```

`profile.yaml` 中工具、检索与 Agent 的主要配置项（按学科隔离）：
- `tools`：`search_knowledge`（`enabled`、`default_top_k`、`max_top_k`）、`python_calc`（`enabled: off|auto|always`、`max_calls`、`timeout_sec`、`memory_limit_mb`、`max_output_chars`、`libraries`、`gate_extra_keywords`）
- `retrieval`：`prefetch_enabled`、`per_option_prefetch`、`prefetch_top_k`、`prefetch_char_budget`、`per_snippet_chars`、`rrf_k`、`dense_weight`、`lexical_weight`
- `agent`：`max_tool_rounds`（默认 `4`）、`choice_system_prompt`、`open_system_prompt`
- `synonyms`：可选同义词组列表，仅用于查询扩展

### 3. 构建与增量更新索引

```bash
# 增量构建（按内容哈希复用未变更向量，仅嵌入新增或修改的切片）
tome build --kb gpu_exam

# 强制全量重建
tome build --kb gpu_exam --full

# 临时指定 Embedding Profile
tome build --kb gpu_exam --embedding qwen3-embedding
```

产物位于 `kb/<name>/index/`：`kb.sqlite3`（正文与 FTS5 索引）、`vectors.npz`（L2 归一化 `float16` 矩阵）、`manifest.json`。

### 4. 检索验证

```bash
tome search --kb gpu_exam "共享内存 Bank Conflict 填充" --top-k 5
tome search --kb gpu_exam "理论占用率 Occupancy 寄存器受限" --collection methods --top-k 3
tome search --kb gpu_exam "关键词" --lexical-only --json
```

## 单题求解与工具配置

### 单题求解

题目按单块完整文本传入，背景材料、代码与题干保持在同一块内；选择题统一按不定项处理，末行规范为 `最终答案 <字母>`。

```bash
# 直接传题目文本
tome solve --kb gpu_exam "关于 CUDA 共享内存 Bank Conflict 的说法，下列正确的是？\nA. ...\nB. ..."

# 从文件读取题目并指定模型 profile（默认启用流式输出，可传 --no-stream 关闭）
tome solve --kb gpu_exam --file question.txt --llm qwen4-text
```

### 命令行修改配置

```bash
# 查看全局或指定知识库配置
tome config show
tome config show --kb gpu_exam
tome config show --key models

# 修改任意点分配置键（自动推断 bool / int / float / JSON / str）
tome config set retrieval.prefetch_top_k 10 --kb gpu_exam
tome config set models.profiles.qwen4-text.model gpt-4o-mini

# 开关工具（修改指定知识库的 kb/<name>/profile.yaml）
tome config toggle-tool --kb gpu_exam python_calc auto
tome config toggle-tool --kb gpu_exam python_calc off

# 切换角色绑定的模型 profile
tome config use-llm qwen4-text
tome config use-model vision qwen4-vision
tome config use-model embedding qwen3-embedding
```

## 考场流水线工作台（`tome exam`）

面向多页试卷拍照的场景，提供本机 Web 工作台（`http://127.0.0.1:8765`），将「批量传图排序 → CPU 秒扫建流（或整页 VLM）→ 连续题流人工核对（共享材料绑定/前向连带解绑、原图交互框选附图、局部 VLM 精识）→ 自动按需调度多模态/纯文本推理后端 → 逐题干净推理」串成重叠流水线：

```bash
# 考前离线就绪体检（核对配置、本地模型权重、端口、知识库向量对齐与 RapidOCR）
tome doctor --kb gpu_exam

# 启动考场工作台（默认使用 config.yaml 中的 ocr.default_backend 与 exam 配置）
tome exam --kb gpu_exam

# 指定 OCR 引擎或从历史会话目录断点续跑
tome exam --kb gpu_exam --ocr cpu --port 8765
tome exam --kb gpu_exam --resume runs/exam_gpu_exam_20261229_150000
```

完整操作流程、框选附图、Web 设置热刷新与风险题复核说明见 [考场 Web 工作台指南](docs/exam-workbench.md)。

核心特性：
- **CPU 极速建流 + 局部 VLM 精识**：默认使用离线 CPU `rapidocr`（约 2 秒/页，不占 GPU，自动剥离页眉页脚、识别共享材料标题与全局考生须知并自动无缝拼接跨页连续选项）；也支持切换整页 VLM OCR。遇到图示、复杂矩阵或被识别歪的代码段时，可在右侧原图对照区直接拖拽画框，一键**附加为卡片附图**或调用本地 VLM **局部精识**填入。
- **统一模型配置与按需服务托管**：解题纯文本（`solver_text`）、多模态与识图（`vision`）、向量检索（`embedding`）全部按统一的 `models.profiles` 调用，绑定本地 `service` 时由 `services` 自动托管启停、健康检查与独占 GPU 切换。顶栏点击服务徽标可实时查看后台日志，点击 `⚙ 设置` 可在网页端直接编辑模型配置、本地服务命令、工具与知识库检索参数并热生效。
- **连续题流、全局约定与共享材料单源同步**：支持「全卷通用」全局约定卡片（如考生须知/硬件默认参数）自动注入每道题且不占用局部材料绑定；支持跨页向上合并、光标拆分、材料/题目互转、前向连带解绑与一键撤销；修改共享材料文字或增删附图后未开算题目自动同步，已算完题目标黄提示并可一键重算本组过期题。
- **逐题干净上下文与落盘导出**：每题独立拼装「全局约定 + 共享材料 + 题干选项 + 附图」调用 `TomeSolver.solve()`，全程落盘至 `runs/exam_<kb>_<timestamp>/`（含 `images/`、`crops/`、`ocr/`、`logs/`），支持 `--resume` 恢复及导出答案表（`.txt`/`.md`）与标准 `benchmark.jsonl`。

## Benchmark 规范与批量评测

评测控制程序位于 `src/tome/benchmark/`（`schema.py`、`grading.py`、`metrics.py`、`runner.py`），评测集数据为 UTF-8 `.jsonl` 文件，可放在 `kb/<name>/benchmarks/` 下。

### 1. 新建 Benchmark JSONL

每行一条 JSON 对象。选择题最小示例：

```json
{"id": "q1", "question": "完整题目文本（含背景材料或代码）", "options": ["选项A", "选项B", "选项C", "选项D"], "answer": "AC"}
```

完整字段说明：

| 字段 | 必填 | 类型 | 说明 |
| --- | --- | --- | --- |
| `id` | 是 | string | 题目唯一标识 |
| `question` | 是 | string | 完整题目文本 |
| `answer` | 是 | string | 标准答案；选择题为选项字母（自动去重排序，如 `"CA"` -> `"AC"`） |
| `options` | 选择题必填 | string[] | 2–8 个非空选项文本 |
| `kind` | 否 | string | `"choice"`（默认，含选项时）或 `"open"` |
| `suite` | 否 | string | 分组名，默认 `"default"`，不限制枚举值 |
| `points` | 否 | number | 正数分值，默认 `1.0` |
| `tags` | 否 | string[] | 标签列表，用于筛选和分组统计 |
| `meta` | 否 | object | 任意扩展元信息 |

### 2. 运行 Benchmark

```bash
# 仅校验题库、索引与配置（不调用 LLM）
tome bench --kb gpu_exam --dataset kb/gpu_exam/benchmarks/gpu_603.jsonl --dry-run

# 并发运行（支持按 suite / tag / limit 过滤与可重试错误自动重试）
tome bench --kb gpu_exam \
  --dataset kb/gpu_exam/benchmarks/gpu_603.jsonl \
  --llm qwen4-text \
  --suites midterm,final \
  --tags 共享内存 \
  --limit 50 \
  --concurrency 4 \
  --max-retries 2

# 断点续跑
tome bench --kb gpu_exam \
  --dataset kb/gpu_exam/benchmarks/gpu_603.jsonl \
  --resume runs/gpu_exam_20261227_210000
```

每次运行结果写入 `runs/<kb>_<timestamp>/`：
- `meta.json`：运行参数与模型信息（不含 API Key）
- `results.jsonl`：逐题作答、工具调用轨迹、来源、Token 用量与判分结果
- `summary.json`：总准确率、得分率、按 `suite`/`kind`/`tag` 分组、延迟分位、工具调用分布与错误分类
- `report.md`：可读 Markdown 评测报告

## 测试与 CI

```bash
python3 -m pytest -v
```

仓库在 `.github/workflows/ci.yml` 中配置了 GitHub Actions 工作流，在向 `main` 分支推送或提交 Pull Request 时自动安装依赖并运行 `pytest`。

## 文档导航

详细说明按主题拆分在 `docs/` 下：
- [配置指南](docs/configuration.md)：`.env`、`config.yaml`、`kb/<name>/profile.yaml` 全部字段与 `tome config` 命令
- [知识库建库与混合检索](docs/knowledge-base.md)：动态 Collection、4 种切分器、增量/全量建库、BM25 + 向量 RRF 与批量 `prefetch`
- [解题引擎与工具系统](docs/solver-and-tools.md)：单块题面解析、不定项校验、`TomeSolver` 循环、`search_knowledge` 与安全计算器扩展
- [考场 Web 工作台指南](docs/exam-workbench.md)：`tome exam` 全流程、考前 `tome doctor` 体检、跨页拼接、材料绑定、图示框选、服务调度、Web 设置热刷新与风险题复核
- [Benchmark 评测与数据格式](docs/benchmark.md)：JSONL Schema、并发/重试/续跑参数、错误分类与报告产物
- [CLI 与开发参考](docs/cli-reference.md)：全部子命令速查、典型流程与源码模块索引

## 许可证

本项目基于 [MIT License](LICENSE) 开源。
