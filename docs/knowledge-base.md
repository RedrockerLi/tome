# 知识库建库与混合检索

`tome` 将每门学科/考试的数据完全隔离在 `kb/<name>/` 下，框架核心不包含任何学科硬编码。

---

## 1. 目录结构与动态 Collection

```text
kb/gpu_exam/
├── profile.yaml         # 集合配置、检索权重、工具开关与同义词
├── sources/
│   ├── slides/          # Collection: slides
│   ├── notes/           # Collection: notes
│   ├── textbooks/       # Collection: textbooks
│   ├── methods/         # Collection: methods
│   └── extra.md         # 根目录文件自动归入 Collection: general
├── index/
│   ├── kb.sqlite3       # 文档主表 + FTS5 虚拟表 + 元信息表
│   ├── vectors.npz      # L2 归一化 float16 向量矩阵
│   └── manifest.json    # 模型 ID、集合计数与 chunk_id 顺序索引
└── benchmarks/          # 评测集 JSONL
```

- **动态 Collection**：`sources/` 下的一级子目录名即 Collection 名，子目录可继续嵌套；隐藏文件/目录（以 `.` 开头）会被跳过。
- **自动注入工具定义**：建库完成后，实际存在的 Collection 列表及 `profile.yaml` 中配置的 `description` 会自动写入 `search_knowledge` 的 JSON Schema。

---

## 2. 支持的文件格式与 4 种切分器

支持扩展名：`.md`、`.txt`、`.pdf`、`.epub`、`.jsonl`。若 `profile.yaml` 未为某个 Collection 指定 `chunker`，按扩展名自动推断：`.jsonl` -> `record`，`.pdf` -> `page`，其余 -> `sliding`。

### `sliding`（长文本滑窗）
适用于教材正文、长篇笔记、EPUB 电子书。按 `chunk_size` 与 `overlap` 滑动切分，优先在换行、`。` 或 `. ` 边界截断，并赋予连续 `seq = 1, 2, 3, ...`。

### `section`（按标题切卡）
适用于公式卡、方法卡、定理表、法条条目。按 Markdown 标题层级（`heading_level`，默认 `2` 即 `##`）拆分为完整独立卡片；推荐 `neighbor_window: 0` 防止相邻不相关卡片混入上下文。

支持 `## <id> | <标题>` 格式：

```markdown
# GPU 架构与编程计算方法卡

## occupancy | SM 理论占用率计算

分别按线程上限、块数上限、寄存器总量与共享内存总量求单 SM 可驻留最大块数，取四者最小值作为实际驻留块数；
理论占用率 = (驻留块数 × 每块 Warp 数) / SM 最大 Warp 数。

## bank_conflict | 32-Bank 步长冲突路数

32-bit 模式下线程 t 访问 `sdata[t * s]` 落入 Bank `(t * s) mod 32`，冲突路数等于 `gcd(s, 32)`。
```

若单张卡片超过 `max_section_chars`，自动按滑窗再切分为 `(1/N)`、`(2/N)` 子片，共享同一 `doc_id`。

### `page`（按页切分）
适用于课件 PDF 或用独立行 `---` 分页的 Markdown/TXT。PDF 使用 `pymupdf` 逐页提取文本，保留 `seq = 页码` 与同一 `doc_id`；单页超过 `chunk_size` 时在该页内再切分。

### `record`（预处理 JSONL）
适用于已结构化的切片数据。每行一条 JSON 对象：

```json
{"id": "gpu-ch5-12", "doc_id": "gpu_slides_ch5", "seq": 12, "title": "共享内存 Bank 填充", "body": "将 tile[32][32] 扩展为 tile[32][33] 可使列访问步长为 33，因 gcd(33, 32) = 1 而消除 32-way Bank Conflict。", "source": "第5章课件 P12", "meta": {"chapter": 5}}
```

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `body`（或 `content`） / `title` | 至少一项非空 | 文档正文与标题 |
| `id` | 否 | 全局唯一切片 ID（缺省自动生成） |
| `doc_id` | 否 | 所属逻辑文档 ID，用于邻块扩展（缺省 `<collection>:<stem>`） |
| `seq` | 否 | 切片在 `doc_id` 内的整数序号（缺省行号） |
| `source` | 否 | 引用来源显示文本（缺省文件名） |
| `meta` | 否 | 任意扩展元数据对象 |

---

## 3. 建库与增量更新

```bash
# 增量构建（默认）：按内容哈希复用已有向量，仅嵌入新增或变更块
tome build --kb gpu_exam

# 强制全量重建
tome build --kb gpu_exam --full

# 临时指定 config.yaml 中的 Embedding Profile
tome build --kb gpu_exam --embedding qwen3-embedding
```

**增量机制**：
- 每条切片的嵌入文本为 `f"{title}\n{body}"[:1200]`，哈希值为其 `sha256`。
- 只要 `manifest.json` 记录的 `embedding_model` 与当前后端 `model_id` 一致，未变更哈希的切片直接复用原向量；同一批建库内的重复哈希也只向量化一次。
- 索引落盘采用临时文件 + `os.replace` 原子替换，中断不会破坏已有索引。
- 若切换了 Embedding 模型，`tome build` 会自动触发全量重建。

---

## 4. 混合检索、邻块扩展与批量预检索

### 分词与 SQLite FTS5
- 英文、下划线标识符与数字按小写原词提取（NFKC 归一化）；
- 中文连续文本按 2-gram 切分（单字词段保留单字）；
- 查询时附加 `profile.yaml` 中命中的 `synonyms` 同义词词元；
- 通过 FTS5 `bm25(chunks_fts, 2.0, 1.0)` 排序（标题权重 2.0，正文权重 1.0）。

### RRF 融合排序
`HybridRetriever.retrieve(query, top_k=5, collection="all")` 同时执行词法与向量检索（各取 `max(40, top_k * 4)` 候选），按以下公式融合：

```text
score(d) = (lexical_weight * col_weight) / (rrf_k + rank_lex)
         + (dense_weight   * col_weight) / (rrf_k + rank_dense)
```

`collection` 非 `"all"` 时，词法 SQL 与向量行掩码都会**先过滤再取 Top K**，避免大集合淹没小集合。

### 通用邻块扩展
命中块所属集合配置了 `neighbor_window > 0` 时，自动按 `WHERE doc_id = ? AND seq BETWEEN seq-N AND seq+N AND seq != seq` 拉取相邻切片作为补充上下文。

### 批量预检索（`prefetch`）
1. 主查询使用整块题干文本；
2. 当 `is_choice=True` 且 `per_option_prefetch=true` 时，对有效词元数 `>= 2` 的每个选项构造子查询（词元 `>= 3` 直接查选项文本，否则拼 `stem[:160] + "\n" + opt.text`）；
3. **单次 `embed_batch`** 批量编码全部未缓存查询；
4. 按 RRF 汇总去重（保留主查询 Top 2 与各选项 Top 1 的优先席位），受 `prefetch_top_k`、`prefetch_char_budget` 与 `per_snippet_chars` 限制拼装 `[1] 【collection · title】 ...` 上下文。

---

## 5. 命令行检索验证

```bash
# 全库混合检索
tome search --kb gpu_exam "共享内存 Bank Conflict 填充" --top-k 5

# 限定单个集合检索
tome search --kb gpu_exam "理论占用率 Occupancy 寄存器受限" --collection methods --top-k 3

# 纯词法检索（不启动 Embedding 模型）+ JSON 输出
tome search --kb gpu_exam "控制流发散 SIMT 栈" --lexical-only --json
```
