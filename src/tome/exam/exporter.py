"""Prompt composition and exam result export helpers (answer sheet + benchmark JSONL)."""

from __future__ import annotations

import json
from typing import Iterable

from tome.question import parse_question

from .models import ContextBlock, QuestionItem, StreamEntry


def compose_question_prompt(
    item: QuestionItem,
    contexts: dict[str, ContextBlock],
    stream_order: Iterable[StreamEntry] | None = None,
) -> str:
    """Compose a clean single-block prompt for TomeSolver (global notes + shared context + question)."""
    parts: list[str] = []

    # Collect global instruction blocks (e.g. exam-wide defaults/constants) in stream order.
    global_blocks: list[ContextBlock] = []
    seen_globals: set[str] = set()
    if stream_order is not None:
        for entry in stream_order:
            if entry.kind == "context" and entry.id in contexts and entry.id not in seen_globals:
                c = contexts[entry.id]
                if c.is_global and c.id != item.context_id and c.content.strip():
                    global_blocks.append(c)
                    seen_globals.add(c.id)
    for cid, c in contexts.items():
        if c.is_global and cid != item.context_id and cid not in seen_globals and c.content.strip():
            global_blocks.append(c)
            seen_globals.add(cid)
    if global_blocks:
        g_text = "\n\n".join(c.content.strip() for c in global_blocks)
        parts.append(f"【试卷通用约定】\n{g_text}")

    if item.context_id:
        ctx = contexts.get(item.context_id)
        if ctx is not None and ctx.content.strip():
            parts.append(f"【共享材料】\n{ctx.content.strip()}")

    q_text = (item.text or "").strip()
    if q_text:
        parts.append(q_text)

    eff_crops = item.effective_crops(contexts)
    if eff_crops:
        parts.append(f"（本题附带 {len(eff_crops)} 张原图局部截图，请结合附图内容作答。）")

    return "\n\n".join(parts).strip()


def _ordered_questions(
    stream_order: Iterable[StreamEntry],
    items: dict[str, QuestionItem],
) -> list[QuestionItem]:
    seen: set[str] = set()
    ordered: list[QuestionItem] = []
    for entry in stream_order:
        if entry.kind == "question" and entry.id in items and entry.id not in seen:
            ordered.append(items[entry.id])
            seen.add(entry.id)
    for item_id, item in items.items():
        if item_id not in seen:
            ordered.append(item)
    return ordered


def _risk_flag_labels(item: QuestionItem) -> list[str]:
    labels: list[str] = []
    seen: set[str] = set()
    for flag in item.risk_flags:
        lbl = str(flag.get("label") or "").strip()
        if lbl and lbl not in seen:
            labels.append(lbl)
            seen.add(lbl)
    return labels


def _format_risk_tag(item: QuestionItem) -> str:
    if not item.needs_review:
        return ""
    labels = _risk_flag_labels(item)
    return f"[需复核: {', '.join(labels)}]" if labels else "[需复核]"


def _risk_summary_stats(ordered: list[QuestionItem]) -> tuple[list[QuestionItem], int, int]:
    flagged = [it for it in ordered if it.needs_review]
    high = sum(1 for it in flagged if it.risk_level == "high")
    medium = sum(1 for it in flagged if it.risk_level == "medium")
    return flagged, high, medium


def export_answers_text(
    stream_order: Iterable[StreamEntry],
    items: dict[str, QuestionItem],
    contexts: dict[str, ContextBlock],
) -> str:
    """Export a compact plain-text answer key suitable for quick exam verification."""
    ordered = _ordered_questions(stream_order, items)
    flagged, high, medium = _risk_summary_stats(ordered)
    lines: list[str] = []
    if flagged:
        ids_str = ", ".join(it.id for it in flagged)
        lines.append(
            f"# 风险复核提示: 共 {len(flagged)} 题需人工复核（高风险 {high} / 中风险 {medium}）: {ids_str}"
        )
        lines.append("")
    for idx, item in enumerate(ordered, 1):
        tag = f" ({item.label})" if item.label else ""
        risk_tag = _format_risk_tag(item)
        risk_mark = f" {risk_tag}" if risk_tag else ""
        if item.status == "done" and item.result is not None:
            ans = item.result.pick or (item.result.answer.splitlines()[-1][:60] if item.result.answer else "-")
            stale_mark = " [材料已变更]" if item.is_stale(contexts) else ""
            warn_mark = f" [警告: {item.result.warning}]" if item.result.warning else ""
            lines.append(f"{idx}. {item.id}{tag}: {ans}{stale_mark}{warn_mark}{risk_mark}")
        else:
            lines.append(f"{idx}. {item.id}{tag}: ({item.status}){risk_mark}")
    return "\n".join(lines) + ("\n" if lines else "")


def export_answers_markdown(
    kb_name: str,
    stream_order: Iterable[StreamEntry],
    items: dict[str, QuestionItem],
    contexts: dict[str, ContextBlock],
) -> str:
    """Export a readable Markdown answer sheet with table summary and per-question explanations."""
    ordered = _ordered_questions(stream_order, items)
    flagged, high, medium = _risk_summary_stats(ordered)
    lines = [
        f"# 考场答题卡（{kb_name}）",
        "",
    ]
    if flagged:
        ids_str = "、".join(f"`{it.id}`" for it in flagged)
        lines.extend(
            [
                f"> **风险复核提示**：共 **{len(flagged)}** 道题需人工复核（高风险 {high} 题，中风险 {medium} 题）：{ids_str}",
                "",
            ]
        )
    lines.extend(
        [
            "| 序号 | ID | 原题号 | 共享材料 | 状态 | 最终答案 | 备注 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for idx, item in enumerate(ordered, 1):
        ctx_col = item.context_id or "-"
        risk_tag = _format_risk_tag(item)
        if item.status == "done" and item.result is not None:
            pick = item.result.pick or "-"
            notes: list[str] = []
            if item.is_stale(contexts):
                notes.append("材料已变更")
            if risk_tag:
                notes.append(risk_tag)
            if item.result.warning:
                notes.append(item.result.warning)
            note_str = "；".join(notes) or "-"
            status_str = "完成"
        else:
            pick = "-"
            notes = []
            if risk_tag:
                notes.append(risk_tag)
            if item.result and item.result.error:
                notes.append(item.result.error)
            note_str = "；".join(notes) or "-"
            status_str = item.status
        lines.append(
            f"| {idx} | {item.id} | {item.label or '-'} | {ctx_col} | {status_str} | **{pick}** | {note_str} |"
        )

    lines.append("")
    lines.append("## 逐题解析")
    lines.append("")
    for idx, item in enumerate(ordered, 1):
        title_suffix = f"（原题号 {item.label}）" if item.label else ""
        lines.append(f"### {idx}. {item.id}{title_suffix}")
        if item.context_id and item.context_id in contexts:
            lines.append(f"- 绑定材料：`{item.context_id}`")
        if item.needs_review:
            level_zh = "高风险" if item.risk_level == "high" else "中风险"
            risk_tag = _format_risk_tag(item)
            lines.append(f"- **风险提示**：{risk_tag}（{level_zh}，风险分 {item.risk_score}）")
            for flag in item.risk_flags:
                fl = str(flag.get("label") or "").strip()
                fd = str(flag.get("detail") or "").strip()
                if fl or fd:
                    lines.append(f"  - {fl}：{fd}" if (fl and fd) else f"  - {fl or fd}")
        if item.result is not None and item.result.answer:
            lines.append("")
            lines.append(item.result.answer.strip())
        elif item.result is not None and item.result.error:
            lines.append(f"- 错误：`{item.result.error}`")
        else:
            lines.append(f"- 状态：`{item.status}`")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def export_benchmark_jsonl(
    stream_order: Iterable[StreamEntry],
    items: dict[str, QuestionItem],
    contexts: dict[str, ContextBlock],
    *,
    suite: str = "exam",
) -> str:
    """Export solved items into valid tome benchmark JSONL format."""
    rows: list[str] = []
    for item in _ordered_questions(stream_order, items):
        if item.status != "done" or item.result is None:
            continue
        composed = compose_question_prompt(item, contexts)
        if not composed:
            continue
        parsed = parse_question(composed)
        if parsed.is_choice and 2 <= len(parsed.options) <= 8 and item.result.pick:
            row = {
                "id": item.id,
                "question": parsed.stem,
                "options": [opt.text for opt in parsed.options],
                "answer": item.result.pick,
                "kind": "choice",
                "suite": suite,
                "meta": {
                    "label": item.label,
                    "context_id": item.context_id,
                    "source_image_ids": list(item.source_image_ids),
                    "stale": item.is_stale(contexts),
                },
            }
        else:
            answer = item.result.pick or item.result.answer.strip()
            if not answer:
                continue
            row = {
                "id": item.id,
                "question": composed,
                "answer": answer,
                "kind": "open",
                "suite": suite,
                "meta": {
                    "label": item.label,
                    "context_id": item.context_id,
                    "source_image_ids": list(item.source_image_ids),
                },
            }
        rows.append(json.dumps(row, ensure_ascii=False))
    return "\n".join(rows) + ("\n" if rows else "")
