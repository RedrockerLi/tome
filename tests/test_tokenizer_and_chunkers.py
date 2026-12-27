"""Tests for generic bilingual tokenizer and the four document chunkers."""

from __future__ import annotations

import json
from pathlib import Path

from tome.config import CollectionConfig
from tome.kb.chunkers import (
    chunk_page,
    chunk_record,
    chunk_section,
    chunk_sliding,
    ingest_file,
)
from tome.kb.tokenizer import (
    build_fts5_query,
    expand_with_synonyms,
    tokenize,
    tokenize_to_fts,
)


def test_tokenizer_and_fts_query() -> None:
    toks = tokenize("进程调度算法中的 Round-Robin 与 时间片 10ms")
    assert "round" in toks
    assert "robin" in toks
    assert "进程" in toks
    assert "调度" in toks
    assert "10ms" in toks or "10" in toks

    q = build_fts5_query(toks)
    assert "OR" in q
    assert '"round"' in q
    assert tokenize_to_fts("Virtual Memory 虚拟内存")

    syns = expand_with_synonyms("virtual memory paging", [["virtual memory", "虚拟内存", "虚存"]])
    assert "虚拟" in syns
    assert "虚存" in syns


def test_chunk_sliding(tmp_path: Path) -> None:
    p = tmp_path / "chapter1.md"
    body = ("这是测试段落，用于验证滑动窗口切分与重叠逻辑是否正常保留上下文。" * 12)
    p.write_text(body, encoding="utf-8")
    chunks = chunk_sliding(p, "textbooks", chunk_size=180, overlap=40)
    assert len(chunks) >= 2
    assert all(c.collection == "textbooks" for c in chunks)
    assert [c.seq for c in chunks] == list(range(1, len(chunks) + 1))


def test_chunk_section_cards(tmp_path: Path) -> None:
    p = tmp_path / "formulas.md"
    p.write_text(
        "# Formula Sheet\n\nIntro note.\n\n"
        "## ohms | Ohm's Law\n\nVoltage equals current times resistance: V = I * R.\n\n"
        "## power | Electrical Power\n\nPower equals voltage times current: P = V * I.\n",
        encoding="utf-8",
    )
    chunks = chunk_section(p, "formulas", heading_level=2)
    assert len(chunks) == 2
    assert chunks[0].chunk_id == "formulas:formulas:ohms"
    assert chunks[0].seq == 0
    assert "V = I * R" in chunks[0].body
    assert chunks[1].chunk_id == "formulas:formulas:power"


def test_chunk_page_markdown(tmp_path: Path) -> None:
    p = tmp_path / "slides.md"
    p.write_text("Slide 1 content about TCP handshake.\n---\nSlide 2 content about flow control.", encoding="utf-8")
    chunks = chunk_page(p, "slides")
    assert len(chunks) == 2
    assert chunks[0].seq == 1
    assert chunks[1].seq == 2
    assert chunks[0].doc_id == chunks[1].doc_id


def test_chunk_record_jsonl_and_dispatch(tmp_path: Path) -> None:
    p = tmp_path / "items.jsonl"
    rows = [
        {"id": "rec-1", "doc_id": "d1", "seq": 1, "title": "Entry 1", "body": "First body text.", "source": "s1"},
        {"id": "rec-2", "doc_id": "d1", "seq": 2, "title": "Entry 2", "body": "Second body text.", "source": "s2"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    chunks = ingest_file(p, "notes", CollectionConfig(name="notes"))
    assert len(chunks) == 2
    assert chunks[0].chunk_id == "rec-1"
    assert chunks[1].seq == 2
