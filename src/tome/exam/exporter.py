"""Prompt composition and exam result export helpers (answer sheet + benchmark JSONL)."""

from __future__ import annotations

import json
from typing import Iterable

from tome.question import parse_question

from .models import ContextBlock, QuestionItem, StreamEntry


def compose_question_prompt(
    item: QuestionItem,
    contexts: dict[str, ContextBlock],
) -> str:
    """Compose a clean single-block prompt for TomeSolver (optional shared context + question)."""
    q_text = (item.text or "").strip()
    if item.context_id:
        ctx = contexts.get(item.context_id)
        if ctx is not None and ctx.content.strip():
            return f"【共享材料】\n{ctx.content.strip()}\n\n{q_text}".strip()
    return q_text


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


def export_answers_text(
    stream_order: Iterable[StreamEntry],
    items: dict[str, QuestionItem],
    contexts: dict[str, ContextBlock],
) -> str:
    """Export a compact plain-text answer key suitable for quick exam verification."""
    lines: list[str] = []
    for idx, item in enumerate(_ordered_questions(stream_order, items), 1):
        tag = f" ({item.label})" if item.label else ""
        if item.status == "done" and item.result is not None:
            ans = item.result.pick or (item.result.answer.splitlines()[-1][:60] if item.result.answer else "-")
            stale_mark = " [材料已变更]" if item.is_stale(contexts) else ""
            warn_mark = f" [警告: {item.result.warning}]" if item.result.warning else ""
            lines.append(f"{idx}. {item.id}{tag}: {ans}{stale_mark}{warn_mark}")
        else:
            lines.append(f"{idx}. {item.id}{tag}: ({item.status})")
    return "\n".join(lines) + ("\n" if lines else "")


def export_answers_markdown(
    kb_name: str,
    stream_order: Iterable[StreamEntry],
    items: dict[str, QuestionItem],
    contexts: dict[str, ContextBlock],
) -> str:
    """Export a readable Markdown answer sheet with table summary and per-question explanations."""
    ordered = _ordered_questions(stream_order, items)
    lines = [
        f"# 考场答题卡（{kb_name}）",
        "",
        "| 序号 | ID | 原题号 | 共享材料 | 状态 | 最终答案 | 备注 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for idx, item in enumerate(ordered, 1):
        ctx_col = item.context_id or "-"
        if item.status == "done" and item.result is not None:
            pick = item.result.pick or "-"
            notes: list[str] = []
            if item.is_stale(contexts):
                notes.append("材料已变更")
            if item.result.warning:
                notes.append(item.result.warning)
            note_str = "；".join(notes) or "-"
            status_str = "完成"
        else:
            pick = "-"
            note_str = item.result.error if (item.result and item.result.error) else "-"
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
