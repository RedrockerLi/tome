"""Tests for ToolRegistry, dynamic search_knowledge schema, and safe AST calculator."""

from __future__ import annotations

import json

import pytest

from tome.config import CollectionConfig, KBProfile
from tome.models import DocumentChunk, RetrievalHit
from tome.question import parse_question
from tome.tools.calculator import (
    create_calculator_tool,
    safe_calculate,
    should_enable_calculator,
)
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


def test_safe_calculate_batched_steps_f32_and_bitwise() -> None:
    # Verify exact IEEE binary32 pairwise reduction tree (matching hard-T236).
    res = safe_calculate(
        steps=[
            "s0 = fadd_rn(16777216.0, 1.0)",
            "s1 = fadd_rn(3.0, 1.0)",
            "s2 = fadd_rn(1.0, 1.0)",
            "s3 = fadd_rn(2.0, 2.0)",
            "t0 = fadd_rn(s0, s1)",
            "t1 = fadd_rn(s2, s3)",
            "total = fadd_rn(t0, t1)",
            "out = fadd_rn(total, -16777216.0)",
        ]
    )
    assert res["result"] == 10
    assert res["vars"]["s0"] == 16777216
    assert res["vars"]["out"] == 10
    assert len(res["steps"]) == 8

    # Verify binary32 tie-to-even and ULP helpers.
    assert safe_calculate("fadd_rn(16777216.0, 3.0)")["result"] == 16777220
    assert safe_calculate("ulp32(16777216.0)")["result"] == 2
    assert safe_calculate("fmul_rn(1.5, 2.0)")["result"] == 3
    assert safe_calculate("fma_rn(2.0, 3.0, 4.0)")["result"] == 10

    # Verify bitwise helpers while keeping ^ as exponentiation.
    assert safe_calculate("popc(22)")["result"] == 3  # 0b10110
    assert safe_calculate("ffs(20)")["result"] == 3   # 0b10100 -> bit 2 -> 1-based 3
    assert safe_calculate("ffs(0)")["result"] == 0
    assert safe_calculate("bit_and(shl(1, 7) - 1, 22)")["result"] == 22

    # Disallow reserved names, private names, or exceeding max_steps.
    with pytest.raises(ValueError):
        safe_calculate(steps=["ceil = 1"])
    with pytest.raises(ValueError):
        safe_calculate(steps=["_x = 1"])
    with pytest.raises(ValueError):
        safe_calculate(steps=["1 + 1", "2 + 2", "3 + 3"], max_steps=2)


def test_calculator_tool_quota_enforcement() -> None:
    reg = ToolRegistry()
    reg.register(create_calculator_tool(max_calls=2, max_steps=10))

    out1, ok1 = reg.execute("calculate", '{"steps": ["a = 12 * 3", "a + 4"]}')
    assert ok1 is True
    assert json.loads(out1)["result"] == 40

    out2, ok2 = reg.execute("calculate", '{"expression": "6 * 64"}')
    assert ok2 is True
    assert json.loads(out2)["result"] == 384

    out3, ok3 = reg.execute("calculate", '{"expression": "1 + 1"}')
    assert ok3 is False
    assert "quota (2) reached" in json.loads(out3)["error"]


def test_should_enable_calculator_gating() -> None:
    # Pure concept & version-number questions must NOT expose calculator.
    concept_q = parse_question(
        "Which memory space is read-only and cached in CUDA 12.0 (see Fig. 6.2)?\n"
        "A. Constant memory\nB. Global memory\nC. Local memory\nD. Shared memory"
    )
    on_c, reasons_c = should_enable_calculator(concept_q)
    assert on_c is False
    assert reasons_c == []

    # Graph question without math must NOT expose calculator.
    cfg_q = parse_question(
        "控制流只有 S→A、S→B、A→J、B→J、J→E，E 为唯一出口。S 的直接后支配节点是哪一个？\n"
        "A. A\nB. J\nC. E\nD. B"
    )
    assert should_enable_calculator(cfg_q)[0] is False

    # Code + binary32 rounding question MUST expose calculator.
    fp_q = parse_question(
        "```cpp\nfloat x = __fadd_rn(16777216.0f, 1.0f);\n```\n"
        "已知 16777216 = 2²⁴，按 IEEE binary32 最近偶数舍入，结果是多少？\n"
        "A. 11\nB. 8\nC. 9\nD. 10"
    )
    on_fp, reasons_fp = should_enable_calculator(fp_q)
    assert on_fp is True
    assert "code" in reasons_fp

    # Quantitative multi-number bandwidth question MUST expose calculator.
    bw_q = parse_question(
        "向量长度 12000000，每项读写 12 B，耗时 0.6 ms，有效带宽是多少？\n"
        "A. 120 GB/s\nB. 240 GB/s"
    )
    assert should_enable_calculator(bw_q)[0] is True

    # Custom extra keywords should trigger gating.
    assert should_enable_calculator(concept_q, extra_keywords=["constant memory"])[0] is True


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


def test_safe_calculate_bitwise_compare_logic_and_ternary() -> None:
    # Exact replay of Q16 expressions that previously failed.
    res = safe_calculate(
        steps=[
            "n = 1 << 20",
            "m = n // 32",
            "max_idx = (m - 1) * 32",
            "in_range = 0 <= max_idx < n",
            "flag = 1 if (max_idx < n and n > 0) else 0",
        ]
    )
    assert res["vars"]["n"] == 1048576
    assert res["vars"]["m"] == 32768
    assert res["vars"]["max_idx"] == 1048544
    assert res["vars"]["in_range"] is True
    assert res["vars"]["flag"] == 1
    assert res["result"] == 1

    # Infix bitwise ops, unary ~, not, int(), and ^ remains exponentiation.
    assert safe_calculate("1024 >> 5")["result"] == 32
    assert safe_calculate("0b1101 & 0b0111")["result"] == 5
    assert safe_calculate("0b1001 | 0b0110")["result"] == 15
    assert safe_calculate("~0")["result"] == -1
    assert safe_calculate("not (1 == 2)")["result"] is True
    assert safe_calculate("int(7.9)")["result"] == 7
    assert safe_calculate("2^10")["result"] == 1024

    # Booleans cannot be fed into numeric/bitwise ops.
    with pytest.raises(ValueError):
        safe_calculate("True + 1")

    # Helpful syntax error hint for C-style ternary.
    with pytest.raises(ValueError, match="a if cond else b"):
        safe_calculate("(1 < 2) ? 1 : 0")


def test_calculator_failed_calls_do_not_consume_success_quota() -> None:
    reg = ToolRegistry()
    reg.register(create_calculator_tool(max_calls=2, max_steps=10))

    # Two bad calls must NOT exhaust the 2-success quota.
    out_err1, ok_err1 = reg.execute("calculate", '{"expression": "(1 < 2) ? 1 : 0"}')
    assert ok_err1 is False
    assert "if cond else" in json.loads(out_err1)["error"]

    out_err2, ok_err2 = reg.execute("calculate", '{"expression": "1 / 0"}')
    assert ok_err2 is False

    # Next two valid calls still succeed.
    out_ok1, ok1 = reg.execute("calculate", '{"expression": "1 << 20"}')
    assert ok1 is True
    assert json.loads(out_ok1)["result"] == 1048576

    out_ok2, ok2 = reg.execute("calculate", '{"expression": "1048544 < 1048576"}')
    assert ok2 is True
    assert json.loads(out_ok2)["result"] is True

    # Third valid call hits success quota.
    out_over, ok_over = reg.execute("calculate", '{"expression": "1 + 1"}')
    assert ok_over is False
    assert "quota (2) reached" in json.loads(out_over)["error"]

    # Repeated failures are still bounded by failure limit (max(4, quota*2)).
    reg2 = ToolRegistry()
    reg2.register(create_calculator_tool(max_calls=2, max_steps=10))
    for _ in range(4):
        _, ok = reg2.execute("calculate", '{"expression": "1 / 0"}')
        assert ok is False
    out_flim, ok_flim = reg2.execute("calculate", '{"expression": "1 + 1"}')
    assert ok_flim is False
    assert "failure limit (4) reached" in json.loads(out_flim)["error"]
