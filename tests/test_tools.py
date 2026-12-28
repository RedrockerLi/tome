"""Tests for ToolRegistry, dynamic search_knowledge schema, and safe AST calculator."""

from __future__ import annotations

import json

import pytest

from tome.config import CollectionConfig, KBProfile
from tome.models import DocumentChunk, RetrievalHit
from tome.tools.calculator import create_calculator_tool, safe_calculate
from tome.tools.knowledge import create_search_knowledge_tool
from tome.tools.registry import ToolRegistry, ToolSpec


def test_safe_calculate_valid() -> None:
    assert safe_calculate("ceil(1000 / 256) * 256")["result"] == 1024
    assert safe_calculate("gcd(32, 33)")["result"] == 1
    assert safe_calculate("2^10")["result"] == 1024
    assert safe_calculate("log2(64)")["result"] == 6
    assert safe_calculate("comb(5, 2)")["result"] == 10
    assert safe_calculate("17 // 5 + 17 % 5")["result"] == 5


@pytest.mark.parametrize(
    "bad_expr",
    [
        "__import__('os').system('echo hi')",
        "open('/etc/passwd')",
        "2 ** 5000",
        "x + 1",
        "(1).bit_length()",
        "lambda x: x",
    ],
)
def test_safe_calculate_blocks_unsafe(bad_expr: str) -> None:
    with pytest.raises(Exception):
        safe_calculate(bad_expr)


def test_tool_registry_execution_and_errors() -> None:
    reg = ToolRegistry()
    reg.register(create_calculator_tool())
    reg.register(
        ToolSpec(
            name="echo",
            description="echo tool",
            parameters={"type": "object", "properties": {"msg": {"type": "string"}}},
            handler=lambda msg: {"echo": msg},
        )
    )
    schemas = reg.openai_tools()
    assert len(schemas) == 2

    out, ok = reg.execute("calculate", '{"expression": "floor(7 / 2)"}')
    assert ok is True
    assert json.loads(out)["result"] == 3

    out2, ok2 = reg.execute("calculate", '{"expression": "1 / 0"}')
    assert ok2 is False
    assert "error" in json.loads(out2)

    out3, ok3 = reg.execute("missing_tool", "{}")
    assert ok3 is False
    assert "Unknown tool" in json.loads(out3)["error"]


class _FakeStore:
    def list_collections(self) -> dict[str, int]:
        return {"notes": 4}


class _FakeRetriever:
    def __init__(self, hits: list[RetrievalHit]) -> None:
        self.store = _FakeStore()
        self._hits = hits

    def retrieve(self, query: str, *, top_k: int = 5, collection: str = "all") -> list[RetrievalHit]:
        return self._hits[:top_k]


def _make_hit(cid: str, title: str, body: str) -> RetrievalHit:
    chunk = DocumentChunk(
        chunk_id=cid,
        content_hash=cid,
        collection="notes",
        doc_id=f"doc-{cid}",
        seq=0,
        title=title,
        body=body,
        source="test.md",
    )
    return RetrievalHit(chunk=chunk, score=1.0, via="hybrid")


def test_search_knowledge_deduplicates_across_calls_and_seen_ids(tmp_path) -> None:
    hits = [
        _make_hit("c1", "Tile Conv", "Output tile and halo rules."),
        _make_hit("c2", "Warp Div", "Control divergence across warps."),
        _make_hit("c3", "Bank Conf", "Shared memory bank conflicts."),
    ]
    profile = KBProfile(
        name="demo",
        domain="Demo",
        kb_dir=tmp_path,
        profile_path=tmp_path / "profile.yaml",
        collections={"notes": CollectionConfig(name="notes")},
        retrieval={"per_snippet_chars": 1000, "tool_char_budget": 4000},
    )
    sources: list[dict[str, object]] = []
    seen = {"c1"}
    tool = create_search_knowledge_tool(
        _FakeRetriever(hits),  # type: ignore[arg-type]
        profile,
        sources,  # type: ignore[arg-type]
        seen_chunk_ids=seen,
    )

    first = tool.handler(query="conv", top_k=2, collection="all")
    assert [r["chunk_id"] for r in first["results"]] == ["c2", "c3"]
    assert first["skipped_duplicates"] == 1
    assert first["skipped_titles"] == ["Tile Conv"]
    assert "Skipped 1 duplicate" in first["note"]
    assert [s["chunk_id"] for s in sources] == ["c2", "c3"]

    second = tool.handler(query="conv again", top_k=2, collection="all")
    assert second["results"] == []
    assert second["skipped_duplicates"] == 3
    assert "note" in second


def test_search_knowledge_enforces_tool_char_budget(tmp_path) -> None:
    hits = [
        _make_hit("c1", "Chunk 1", "A" * 350),
        _make_hit("c2", "Chunk 2", "B" * 350),
        _make_hit("c3", "Chunk 3", "C" * 350),
    ]
    profile = KBProfile(
        name="demo",
        domain="Demo",
        kb_dir=tmp_path,
        profile_path=tmp_path / "profile.yaml",
        collections={"notes": CollectionConfig(name="notes")},
        retrieval={"per_snippet_chars": 1000, "tool_char_budget": 600},
    )
    sources: list[dict[str, object]] = []
    tool = create_search_knowledge_tool(
        _FakeRetriever(hits),  # type: ignore[arg-type]
        profile,
        sources,  # type: ignore[arg-type]
    )

    res = tool.handler(query="chunks", top_k=3, collection="all")
    assert res["truncated_by_budget"] is True
    assert [r["chunk_id"] for r in res["results"]] == ["c1"]
    assert sum(len(r["content"]) for r in res["results"]) <= 600

    # Even if a single chunk exceeds budget, it is clipped to fit.
    big_hits = [_make_hit("big", "Big", "X" * 900)]
    big_tool = create_search_knowledge_tool(
        _FakeRetriever(big_hits),  # type: ignore[arg-type]
        profile,
        [],
    )
    big_res = big_tool.handler(query="big", top_k=1, collection="all")
    assert big_res["truncated_by_budget"] is True
    assert len(big_res["results"]) == 1
    assert len(big_res["results"][0]["content"]) <= 600
    assert big_res["results"][0]["content"].endswith("…")
