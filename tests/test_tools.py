"""Tests for ToolRegistry, dynamic search_knowledge schema, and controlled python_calc sandbox."""

from __future__ import annotations

import json

import pytest

from tome.agent.prompts import build_system_prompt
from tome.config import CollectionConfig, KBProfile
from tome.models import DocumentChunk, RetrievalHit
from tome.question import parse_question
from tome.tools.knowledge import create_search_knowledge_tool
from tome.tools.python_calc import (
    create_python_calc_tool,
    detect_available_libraries,
    list_module_symbols,
    normalize_custom_injections,
    probe_python_environment,
    run_python_calc,
    validate_python_code,
    validate_python_executable,
)
import sys
from tome.tools.registry import ToolRegistry, ToolSpec


def test_python_calc_standard_syntax_and_output_modes() -> None:
    # Trailing expression capture + standard Python ** (power) vs ^ (bitwise XOR).
    assert run_python_calc("ceil(1000 / 256) * 256")["result"] == 1024
    assert run_python_calc("2 ** 10")["result"] == 1024
    assert run_python_calc("0b1010 ^ 0b1100")["result"] == 0b0110
    assert run_python_calc("gcd(32, 33)")["result"] == 1
    assert run_python_calc("log2(64)")["result"] == 6
    assert run_python_calc("comb(5, 2)")["result"] == 10
    assert run_python_calc("17 // 5 + 17 % 5")["result"] == 5

    # Full Python script: loops, comprehensions, def, set ops (CUDA warp bank conflict count).
    script = """
def bank_count(stride):
    return len({(t * stride) % 32 for t in range(32)})

print("s1=", bank_count(1), "s2=", bank_count(2), "s3=", bank_count(3))
bank_count(2)
"""
    res = run_python_calc(script)
    assert res["stdout"].strip() == "s1= 32 s2= 16 s3= 32"
    assert res["result"] == 16

    # Variable snapshot fallback when neither print nor trailing expression is used.
    snap = run_python_calc("n = 1 << 20\nm = n // 32\nmax_idx = (m - 1) * 32")
    assert snap["vars"] == {"n": 1048576, "m": 32768, "max_idx": 1048544}

    # Explicit result variable fallback.
    explicit = run_python_calc("result = Fraction(1, 3) + Fraction(1, 6)")
    assert explicit["result"] == "1/2"

    # Empty no-op script returns note.
    noop = run_python_calc("pass")
    assert "No output produced" in noop["note"]


def test_python_calc_preinjected_ieee_f32_and_bitwise_helpers() -> None:
    res = run_python_calc(
        """
s0 = fadd_rn(16777216.0, 1.0)
s1 = fadd_rn(3.0, 1.0)
s2 = fadd_rn(1.0, 1.0)
s3 = fadd_rn(2.0, 2.0)
t0 = fadd_rn(s0, s1)
t1 = fadd_rn(s2, s3)
total = fadd_rn(t0, t1)
out = fadd_rn(total, -16777216.0)
assert s0 == 16777216.0
assert fadd_rn(16777216.0, 3.0) == 16777220.0
assert ulp32(16777216.0) == 2.0
assert fmul_rn(1.5, 2.0) == 3.0
assert fma_rn(2.0, 3.0, 4.0) == 10.0
assert popc(22) == 3
assert ffs(20) == 3
assert ffs(0) == 0
assert bit_and(shl(1, 7) - 1, 22) == 22
out
"""
    )
    assert res["result"] == 10.0

    # Q16 replay using standard Python syntax.
    q16 = run_python_calc(
        """
n = 1 << 20
m = n // 32
max_idx = (m - 1) * 32
in_range = 0 <= max_idx < n
flag = 1 if (max_idx < n and n > 0) else 0
{"n": n, "m": m, "max_idx": max_idx, "in_range": in_range, "flag": flag}
"""
    )
    assert q16["result"] == {"n": 1048576, "m": 32768, "max_idx": 1048544, "in_range": True, "flag": 1}


def test_python_calc_scientific_libraries_and_toggling() -> None:
    avail = set(detect_available_libraries())

    # Numpy (core dependency): matrix ops, float32, small & large array serialization.
    assert "numpy" in avail
    np_res = run_python_calc(
        """
A = np.array([[1, 2], [3, 4]], dtype=np.float32)
small = (A @ np.eye(2, dtype=np.float32)).astype(int)
det = float(np.linalg.det(A))
big = np.arange(100)
{"small": small, "det": round(det, 4), "big_preview": big}
""",
        libraries=["numpy"],
    )
    assert np_res["result"]["small"] == [[1, 2], [3, 4]]
    assert np_res["result"]["det"] == -2.0
    assert isinstance(np_res["result"]["big_preview"], str)

    # Disabling numpy must prevent np from being injected.
    with pytest.raises(ValueError, match="NameError"):
        run_python_calc("np.array([1, 2])", libraries=[])

    if "sympy" in avail:
        sp_res = run_python_calc(
            "x = sp.Symbol('x')\n{'roots': sp.solve(x**2 - 5*x + 6, x), 'int': sp.integrate(x**2, (x, 0, 3))}",
            libraries=["sympy"],
        )
        assert sp_res["result"] == {"roots": ["2", "3"], "int": "9"}

    if "mpmath" in avail:
        mp_res = run_python_calc("mp.mp.dps = 40\nstr(mp.pi)", libraries=["mpmath"])
        assert mp_res["result"].startswith("3.14159265358979323846264338327950288419")

    if "networkx" in avail:
        nx_res = run_python_calc(
            """
G = nx.DiGraph([('S', 'A'), ('S', 'B'), ('A', 'J'), ('B', 'J'), ('J', 'E')])
pdom = nx.immediate_dominators(G.reverse(), 'E')['S']
pdom
""",
            libraries=["networkx"],
        )
        assert nx_res["result"] == "J"


def test_python_calc_dynamic_tool_schema_and_prompt(tmp_path) -> None:
    profile = KBProfile(
        name="demo",
        domain="Demo",
        kb_dir=tmp_path,
        profile_path=tmp_path / "profile.yaml",
        tools={
            "python_calc": {
                "enabled": True,
                "libraries": ["numpy"],
            }
        },
    )
    q = parse_question("Compute 1+1.\nA. 2\nB. 3")

    tool_np = create_python_calc_tool(libraries=["numpy"])
    assert "whitelisted pre-injected modules/symbols are permitted" in tool_np.description
    assert "np/numpy" in tool_np.description
    assert "访存索引" not in tool_np.description
    assert "控制流支配" not in tool_np.description
    assert "sp/sympy" not in tool_np.description
    assert "nx/networkx" not in tool_np.description
    assert "non-whitelisted/system modules are blocked" in tool_np.parameters["properties"]["code"]["description"]
    assert "trivial one-step arithmetic" in tool_np.description
    assert "第三方库 `np`" in tool_np.prompt_hint
    assert "`sp`" not in tool_np.prompt_hint
    assert "`nx`" not in tool_np.prompt_hint

    reg_np = ToolRegistry()
    reg_np.register(tool_np)
    prompt_np = build_system_prompt(profile, q, reg_np.prompt_hints(), has_tools=True)
    assert "【可用工具】" in prompt_np
    assert "仅允许白名单 import" in prompt_np
    assert "优先调用 `python_calc`" in prompt_np
    assert "简单口算" not in prompt_np
    assert "`np`" in prompt_np
    assert "`sp`" not in prompt_np
    assert "`nx`" not in prompt_np

    # Custom injections appear dynamically in prompt_hint and system prompt.
    tool_custom = create_python_calc_tool(
        libraries=["numpy"],
        custom_injections=[{"kind": "symbol", "target": "statistics.harmonic_mean", "alias": "hmean"}],
    )
    assert "自定义注入 `hmean`" in tool_custom.prompt_hint
    assert "第三方库 `np`" in tool_custom.prompt_hint

    # When user disables all third-party libraries, neither schema nor prompt mentions them.
    tool_none = create_python_calc_tool(libraries=[])
    assert "none enabled" in tool_none.description
    assert "np/numpy" not in tool_none.description
    assert "sp/sympy" not in tool_none.description
    assert "当前未启用第三方科学计算库" in tool_none.prompt_hint

    reg_none = ToolRegistry()
    reg_none.register(tool_none)
    prompt_none = build_system_prompt(profile, q, reg_none.prompt_hints(), has_tools=True)
    assert "当前未启用第三方科学计算库" in prompt_none
    assert "`np`" not in prompt_none
    assert "`sp`" not in prompt_none

    # Custom ToolSpec with/without prompt_hint plugs directly into build_system_prompt.
    reg_hint = ToolRegistry()
    reg_hint.register(
        ToolSpec(
            name="custom_probe",
            description="Inspect custom state.",
            parameters={"type": "object", "properties": {}},
            handler=lambda: {"ok": True},
            prompt_hint="需要查看自定义状态时调用 `custom_probe`。",
        )
    )
    prompt_hint = build_system_prompt(profile, q, reg_hint.prompt_hints(), has_tools=True)
    assert "需要查看自定义状态时调用 `custom_probe`。" in prompt_hint

    reg_no_hint = ToolRegistry()
    reg_no_hint.register(
        ToolSpec(
            name="silent_tool",
            description="No prompt hint.",
            parameters={"type": "object", "properties": {}},
            handler=lambda: {"ok": True},
        )
    )
    assert reg_no_hint.prompt_hints() == []
    prompt_no_hint = build_system_prompt(profile, q, reg_no_hint.prompt_hints(), has_tools=True)
    assert "【可用工具】" in prompt_no_hint
    assert "具体用法与限制见各工具定义" in prompt_no_hint

    prompt_disabled = build_system_prompt(profile, q, (), has_tools=False)
    assert "【可用工具】" not in prompt_disabled


@pytest.mark.parametrize(
    "bad_code",
    [
        "import os",
        "import sys",
        "import subprocess",
        "from os import path",
        "from re import sys",
        "from math import *",
        "from . import something",
        "import numpy as np",
        "().__class__.__bases__[0].__subclasses__()",
        "(lambda: 0).__globals__",
        "open('/etc/passwd').read()",
        "exec('1+1')",
        "eval('1+1')",
        "__import__('os').system('echo hi')",
        "getattr(math, 'pi')",
        "np.load('/etc/passwd')",
        "np.save('x.npy', np.zeros(2))",
        "np.loadtxt('/etc/passwd')",
        "np.memmap('/etc/passwd')",
        "nx.read_edgelist('/etc/passwd')",
    ],
)
def test_python_calc_blocks_imports_and_escapes(bad_code: str) -> None:
    with pytest.raises(ValueError):
        validate_python_code(bad_code, enabled_libraries=["networkx"])


def test_python_calc_whitelist_imports_and_error_lists_globals() -> None:
    # Whitelisted imports bind directly to pre-injected globals without exposing __import__.
    assert run_python_calc("import math\nmath.sqrt(16)", libraries=[])["result"] == 4.0
    assert run_python_calc("from math import sqrt as s\ns(25)", libraries=[])["result"] == 5.0
    if "networkx" in detect_available_libraries():
        res = run_python_calc(
            "import networkx as nx\n"
            "G = nx.DiGraph([('E', 'B1'), ('B1', 'B2'), ('B2', 'B3'), ('B2', 'B4'), ('B3', 'B2'), ('B4', 'B6')])\n"
            "idom = nx.immediate_dominators(G, 'E')\n"
            "idom['B6']",
            libraries=["networkx"],
        )
        assert res["result"] == "B4"
        res2 = run_python_calc(
            "from networkx import immediate_dominators\n"
            "G = nx.DiGraph([('E', 'B1'), ('B1', 'B2')])\n"
            "immediate_dominators(G, 'E')['B2']",
            libraries=["networkx"],
        )
        assert res2["result"] == "B1"

    # Unenabled module import still fails and lists pre-injected globals.
    with pytest.raises(ValueError, match="Import statements are disabled") as exc_info:
        validate_python_code("import numpy as np\nnp.array([1])", enabled_libraries=[])
    msg = str(exc_info.value)
    assert "fadd_rn" in msg

    # Sneaky submodule re-export of blocked stdlib module is blocked at runtime too.
    with pytest.raises(ValueError):
        run_python_calc("from json import os", libraries=[])

    # 1-arg type(x) works; 3-arg dynamic class creation is blocked at runtime.
    assert run_python_calc("type(42)", libraries=[])["result"] == "<class 'int'>"
    with pytest.raises(ValueError, match="Dynamic type creation is disabled"):
        run_python_calc("type('Evil', (), {})", libraries=[])


def test_python_calc_custom_injections_probe_and_inspect() -> None:
    custom = [
        {"kind": "symbol", "target": "statistics.harmonic_mean", "alias": "hmean", "hint": "hmean(data)"},
        {"kind": "module", "target": "colorsys", "alias": "cs", "hint": "RGB/HSV 转换"},
    ]
    norm = normalize_custom_injections(custom)
    assert len(norm) == 2

    res = run_python_calc(
        "round(hmean([40, 60]), 2), round(cs.rgb_to_hsv(1, 0, 0)[0], 2)",
        libraries=[],
        custom_injections=norm,
        python_executable=sys.executable,
    )
    assert res["result"] == [48.0, 0.0]

    # Whitelisted `from` for explicitly injected custom symbol works.
    res_from = run_python_calc(
        "from statistics import harmonic_mean\nround(harmonic_mean([40, 60]), 2)",
        libraries=[],
        custom_injections=norm,
    )
    assert res_from["result"] == 48.0

    # Blacklisted custom injections and invalid executable are rejected.
    with pytest.raises(ValueError):
        normalize_custom_injections([{"kind": "module", "target": "os"}])
    with pytest.raises(ValueError):
        normalize_custom_injections([{"kind": "symbol", "target": "subprocess.Popen"}])
    with pytest.raises(ValueError):
        normalize_custom_injections([{"kind": "symbol", "target": "pickle.loads"}])
    with pytest.raises(ValueError):
        normalize_custom_injections([{"kind": "symbol", "target": "math.__loader__"}])
    with pytest.raises(ValueError):
        validate_python_executable("/nonexistent/path/to/python")

    # Tool description and system prompt include custom injections and key API hints.
    tool = create_python_calc_tool(libraries=["networkx"], custom_injections=norm)
    assert "hmean" in tool.description
    assert "immediate_dominators" in tool.description
    assert "dominance_tree" in tool.description

    # Probe reports ok / missing_module / missing_symbol / blocked accurately.
    probe = probe_python_environment(
        python_executable=sys.executable,
        libraries=["numpy"],
        custom_injections=[
            {"kind": "symbol", "target": "math.gcd", "alias": "g"},
            {"kind": "module", "target": "definitely_no_such_pkg_xyz", "alias": "nope"},
            {"kind": "symbol", "target": "math.no_such_fn_xyz", "alias": "badfn"},
            {"kind": "module", "target": "os", "alias": "os_mod"},
        ],
    )
    assert probe["python_version"]
    statuses = [r["status"] for r in probe["custom_results"]]
    assert statuses == ["ok", "missing_module", "missing_symbol", "blocked"]

    # Module symbol browser returns public symbols and rejects blocked modules.
    sym_res = list_module_symbols("math", python_executable=sys.executable, query="gcd", limit=20)
    assert any(s["name"] == "gcd" for s in sym_res["symbols"])
    with pytest.raises(ValueError):
        list_module_symbols("os", python_executable=sys.executable)


def test_python_calc_timeout_memory_and_truncation() -> None:
    # Syntax error hint for C ternary.
    with pytest.raises(ValueError, match="a if cond else b"):
        run_python_calc("(1 < 2) ? 1 : 0")

    # Infinite loop killed within timeout.
    with pytest.raises(TimeoutError, match="timed out"):
        run_python_calc("while True:\n    pass", timeout_sec=0.8)

    # Memory bomb fails inside worker without harming parent process.
    with pytest.raises((ValueError, RuntimeError)):
        run_python_calc("x = bytearray(2 * 1024 * 1024 * 1024)", memory_limit_mb=512, timeout_sec=3.0)

    # Output truncation flag.
    out = run_python_calc("print('a' * 5000)", max_output_chars=200)
    assert out["truncated"] is True
    assert len(out["stdout"]) <= 200


def test_python_calc_quota_separation() -> None:
    reg = ToolRegistry()
    reg.register(create_python_calc_tool(max_calls=2, libraries=[]))

    # Validation / unenabled import / runtime failures must NOT exhaust success quota.
    out_imp, ok_imp = reg.execute("python_calc", json.dumps({"code": "import os\nos.listdir('.')"}))
    assert ok_imp is False
    assert "disabled" in json.loads(out_imp)["error"]

    out_div, ok_div = reg.execute("python_calc", json.dumps({"code": "1 / 0"}))
    assert ok_div is False

    # Two valid calls still succeed.
    out1, ok1 = reg.execute("python_calc", json.dumps({"code": "a = 12 * 3\na + 4"}))
    assert ok1 is True
    assert json.loads(out1)["result"] == 40

    out2, ok2 = reg.execute("python_calc", json.dumps({"code": "6 * 64"}))
    assert ok2 is True
    assert json.loads(out2)["result"] == 384

    # Third valid call hits success quota.
    out3, ok3 = reg.execute("python_calc", json.dumps({"code": "1 + 1"}))
    assert ok3 is False
    assert "quota (2) reached" in json.loads(out3)["error"]

    # Repeated failures are capped by max(4, quota * 2).
    reg2 = ToolRegistry()
    reg2.register(create_python_calc_tool(max_calls=2, libraries=[]))
    for _ in range(4):
        _, ok = reg2.execute("python_calc", json.dumps({"code": "1 / 0"}))
        assert ok is False
    out_flim, ok_flim = reg2.execute("python_calc", json.dumps({"code": "1 + 1"}))
    assert ok_flim is False
    assert "failure limit (4) reached" in json.loads(out_flim)["error"]


def test_tool_registry_execution_and_errors() -> None:
    reg = ToolRegistry()
    reg.register(create_python_calc_tool(libraries=[]))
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

    out, ok = reg.execute("python_calc", '{"code": "floor(7 / 2)"}')
    assert ok is True
    assert json.loads(out)["result"] == 3

    out2, ok2 = reg.execute("python_calc", '{"code": "1 / 0"}')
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
        tools={"search_knowledge": {"enabled": True, "default_top_k": 5, "max_top_k": 12, "max_output_chars": 4000, "per_snippet_chars": 1000}},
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


def test_search_knowledge_enforces_max_output_chars(tmp_path) -> None:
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
        tools={"search_knowledge": {"enabled": True, "default_top_k": 5, "max_top_k": 12, "max_output_chars": 600, "per_snippet_chars": 1000}},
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

    # tools_cfg override works down to 200 (not silently clamped to 500).
    small_tool = create_search_knowledge_tool(
        _FakeRetriever(big_hits),  # type: ignore[arg-type]
        profile,
        [],
        tools_cfg={"search_knowledge": {"max_output_chars": 300}},
    )
    small_res = small_tool.handler(query="big", top_k=1, collection="all")
    assert small_res["truncated_by_budget"] is True
    assert len(small_res["results"][0]["content"]) <= 300
    assert small_res["results"][0]["content"].endswith("…")
