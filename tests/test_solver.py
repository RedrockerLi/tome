"""End-to-end tests for TomeSolver: direct answer, multi-tool loop, and max_tool_rounds wrap-up."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from tests.helpers import write_minimal_config
from tome.agent.solver import TomeSolver
from tome.config import LLMProfileConfig, init_kb, load_global_config, load_kb_profile, set_yaml_value
from tome.kb.builder import build_kb
from tome.kb.retriever import HybridRetriever
from tome.kb.store import KnowledgeStore
from tome.llm.client import DeadlineExceededError, OpenAICompatClient
from tome.models import ChatResponse, ChatUsage, ToolCall
from tests.test_kb_build_and_retrieve import HashEmbeddingBackend


class FakeLLM:
    def __init__(self, responses: list[ChatResponse | BaseException], *, on_call=None) -> None:
        self._responses = list(responses)
        self._on_call = on_call
        self.calls: list[dict[str, Any]] = []

    def chat_completions(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        stream: bool = True,
        on_delta=None,
        deadline: float | None = None,
    ) -> ChatResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "tools": tools,
                "tool_choice": tool_choice,
                "stream": stream,
                "deadline": deadline,
            }
        )
        if self._on_call is not None:
            self._on_call(len(self.calls))
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _setup_kb(tmp_path: Path, *, calc_enabled: bool = True, max_rounds: int = 4):
    write_minimal_config(tmp_path, solver_text="fake")
    gcfg = load_global_config(root=tmp_path)
    profile = init_kb("math_exam", domain="Discrete Math", global_cfg=gcfg)
    set_yaml_value(profile.profile_path, "tools.python_calc.enabled", calc_enabled)
    set_yaml_value(profile.profile_path, "tools.python_calc.libraries", [])
    set_yaml_value(profile.profile_path, "agent.max_tool_rounds", max_rounds)
    gcfg = load_global_config(root=tmp_path)
    cards = profile.sources_dir / "formulas"
    cards.mkdir(parents=True)
    (cards / "combo.md").write_text(
        "## choose | Binomial Coefficient\n\nC(n, k) = n! / (k! * (n-k)!)\n",
        encoding="utf-8",
    )
    (cards / "perm.md").write_text(
        "## perm | Permutation Formula\n\nP(n, k) = n! / (n-k)! distinct arrangements.\n",
        encoding="utf-8",
    )
    set_yaml_value(profile.profile_path, "tools.search_knowledge.prefetch_top_k", 1)
    emb = HashEmbeddingBackend()
    build_kb("math_exam", gcfg, full=True, embedding_backend=emb)
    reloaded = load_kb_profile("math_exam", global_cfg=gcfg)
    store = KnowledgeStore(reloaded.index_dir)
    retriever = HybridRetriever(reloaded, store, emb)
    return gcfg, reloaded, store, retriever


def test_solver_direct_answer(tmp_path: Path) -> None:
    gcfg, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=False)
    try:
        llm = FakeLLM(
            [
                ChatResponse(
                    content="A 正确，B 错误。\n最终答案 A",
                    usage=ChatUsage(10, 5, 15),
                )
            ]
        )
        solver = TomeSolver(profile, retriever, llm, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res = solver.solve("Which formula is C(n,k)?\nA. n!/(k!(n-k)!)\nB. n^k")
        assert res.status == "done"
        assert res.pick == "A"
        assert res.tool_rounds == 0
        assert res.usage.total_tokens == 15
        assert llm.calls[0]["stream"] is True
        # Calculator must not be exposed when disabled.
        tool_names = [t["function"]["name"] for t in (llm.calls[0]["tools"] or [])]
        assert "search_knowledge" in tool_names
        assert "python_calc" not in tool_names
    finally:
        store.close()


def test_solver_search_and_python_calc_tools(tmp_path: Path) -> None:
    gcfg, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=True)
    try:
        llm = FakeLLM(
            [
                ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="t1",
                            name="search_knowledge",
                            arguments_json=json.dumps({"query": "permutation arrangements", "collection": "formulas"}),
                        ),
                        ToolCall(
                            id="t2",
                            name="python_calc",
                            arguments_json=json.dumps({"code": "comb(5, 2)"}),
                        ),
                    ],
                    usage=ChatUsage(20, 10, 30),
                ),
                ChatResponse(
                    content="A 错误，B 正确（C(5,2)=10）。\n最终答案 B",
                    usage=ChatUsage(30, 12, 42),
                ),
            ]
        )
        solver = TomeSolver(profile, retriever, llm, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res = solver.solve("Compute C(5,2).\nA. 8\nB. 10")
        assert res.pick == "B"
        assert res.tool_rounds == 1
        assert len(res.tool_calls) == 2
        assert res.tool_calls[1].ok is True
        assert "10" in res.tool_calls[1].result_preview
        assert res.usage.total_tokens == 72
        assert res.tool_sources
    finally:
        store.close()


def test_solver_max_tool_rounds_wrapup(tmp_path: Path) -> None:
    gcfg, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=True, max_rounds=2)
    try:
        loop_call = ChatResponse(
            tool_calls=[ToolCall(id="x", name="python_calc", arguments_json='{"code":"1+1"}')],
            usage=ChatUsage(5, 2, 7),
        )
        llm = FakeLLM(
            [
                loop_call,
                loop_call,
                ChatResponse(content="A 正确，B 错误。\n最终答案 A", usage=ChatUsage(8, 4, 12)),
            ]
        )
        solver = TomeSolver(profile, retriever, llm, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res = solver.solve("1+1=?\nA. 2\nB. 3")
        assert res.pick == "A"
        assert res.tool_rounds == 2
        # Final forced wrap-up call keeps tools schema for KV cache while disallowing tool calls.
        assert llm.calls[-1]["tools"] is not None
        assert llm.calls[-1]["tool_choice"] == "none"
    finally:
        store.close()


def test_solver_deduplicates_prefetched_chunks_in_tool_calls(tmp_path: Path) -> None:
    gcfg, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=False)
    try:
        llm = FakeLLM(
            [
                ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="t1",
                            name="search_knowledge",
                            arguments_json=json.dumps({"query": "binomial coefficient", "top_k": 1}),
                        )
                    ],
                    usage=ChatUsage(10, 5, 15),
                ),
                ChatResponse(
                    content="A 正确，B 错误。\n最终答案 A",
                    usage=ChatUsage(12, 4, 16),
                ),
            ]
        )
        solver = TomeSolver(profile, retriever, llm, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res = solver.solve("Which formula is binomial C(n,k)?\nA. n!/(k!(n-k)!)\nB. n^k")
        assert res.pick == "A"
        tool_msg = next(m for m in llm.calls[1]["messages"] if m["role"] == "tool")
        payload = json.loads(tool_msg["content"])
        assert payload["skipped_duplicates"] >= 1
        assert "note" in payload
        prefetch_ids = {s["chunk_id"] for s in res.prefetch_sources}
        returned_ids = {r["chunk_id"] for r in payload["results"]}
        assert not (prefetch_ids & returned_ids)
    finally:
        store.close()


def test_solver_retries_later_round_without_rerunning_round_one(tmp_path: Path) -> None:
    gcfg, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=True)
    calls = {"n": 0}

    def handler(_: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            body = (
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"t1","function":{"name":"python_calc","arguments":"{\\"code\\":\\"2+3\\"}"}}]}}]}\n\n'
                'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})
        if calls["n"] == 2:
            return httpx.Response(503, json={"error": {"message": "temporary upstream 503"}})
        body = (
            'data: {"choices":[{"delta":{"content":"A 正确，B 错误。\\n最终答案 A"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})

    llm_prof = LLMProfileConfig(
        name="test",
        base_url="http://localhost:8800/v1",
        model="m1",
        api_key="sk-test",
        max_retries=2,
        retry_backoff_sec=1.0,
    )
    client = OpenAICompatClient(
        llm_prof,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep_fn=lambda _: None,
        jitter_fn=lambda _: 0.0,
    )
    try:
        solver = TomeSolver(profile, retriever, client, tools_cfg=profile.tools)
        res = solver.solve("2+3=?\nA. 5\nB. 6")
        assert res.pick == "A"
        assert res.tool_rounds == 1
        assert calls["n"] == 3
    finally:
        store.close()


def test_solver_soft_deadline_interrupts_stream_and_passes_full_reasoning_to_unbounded_wrapup(
    tmp_path: Path,
) -> None:
    gcfg, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=True, max_rounds=4)
    clock = {"now": 100.0}
    events: list[dict[str, Any]] = []
    full_reasoning = "R" * 6000 + " final intermediate check: option A holds"
    partial_content = "初步分析 A 看起来正确，B 需再核对"

    def on_call(idx: int) -> None:
        if idx == 1:
            clock["now"] = 260.0  # hits soft_deadline (100 + 200 - 40 = 260)

    try:
        llm = FakeLLM(
            [
                ChatResponse(
                    content=partial_content,
                    reasoning=full_reasoning,
                    tool_calls=[],
                    finish_reason="time_budget",
                    usage=ChatUsage(100, 50, 150),
                    truncated_by_deadline=True,
                ),
                ChatResponse(
                    content="A 正确，B 错误。\n最终答案 A",
                    reasoning="quick wrap-up",
                    usage=ChatUsage(120, 20, 140),
                ),
            ],
            on_call=on_call,
        )
        solver = TomeSolver(
            profile,
            retriever,
            llm,  # type: ignore[arg-type]
            tools_cfg=profile.tools,
            monotonic_fn=lambda: clock["now"],
        )
        res = solver.solve("Test?\nA. yes\nB. no", on_event=events.append)
        assert res.status == "done"
        assert res.pick == "A"
        assert res.wrapup_reason == "time_budget"
        assert res.usage.total_tokens == 290
        assert len(llm.calls) == 2

        # Phase 1 received soft_deadline; Phase 2 has NO deadline (unbounded).
        assert llm.calls[0]["deadline"] == 260.0
        assert llm.calls[1]["deadline"] is None
        assert llm.calls[1]["tools"] == llm.calls[0]["tools"]
        assert llm.calls[1]["tool_choice"] == "none"

        # Full reasoning + partial draft must be sent in assistant content (no truncation).
        wrap_messages = llm.calls[1]["messages"]
        assert wrap_messages[-2]["role"] == "assistant"
        assert full_reasoning in wrap_messages[-2]["content"]
        assert partial_content in wrap_messages[-2]["content"]
        assert wrap_messages[-1]["role"] == "user"
        assert any(ev["event"] == "budget_wrapup" and ev["reason"] == "time_budget" for ev in events)
    finally:
        store.close()


def test_solver_tool_calling_budget_gate_skips_further_rounds(tmp_path: Path) -> None:
    gcfg, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=True, max_rounds=4)
    clock = {"now": 10.0}

    def on_call(idx: int) -> None:
        if idx == 1:
            clock["now"] = 175.0  # exceeds soft_deadline (10 + 160 = 170)

    try:
        llm = FakeLLM(
            [
                ChatResponse(
                    tool_calls=[
                        ToolCall(id="t1", name="python_calc", arguments_json='{"code":"2+2"}')
                    ],
                    usage=ChatUsage(10, 5, 15),
                ),
                ChatResponse(
                    content="A 正确，B 错误。\n最终答案 A",
                    usage=ChatUsage(20, 10, 30),
                ),
            ],
            on_call=on_call,
        )
        solver = TomeSolver(
            profile,
            retriever,
            llm,  # type: ignore[arg-type]
            tools_cfg=profile.tools,
            monotonic_fn=lambda: clock["now"],
        )
        res = solver.solve("2+2=?\nA. 4\nB. 5")
        assert res.pick == "A"
        assert res.tool_rounds == 1
        assert res.wrapup_reason == "time_budget"
        assert len(llm.calls) == 2
        assert llm.calls[0]["deadline"] == 170.0
        assert llm.calls[1]["deadline"] is None
        assert llm.calls[1]["tool_choice"] == "none"
    finally:
        store.close()


def test_solver_phase1_deadline_exceeded_falls_back_to_unbounded_wrapup(tmp_path: Path) -> None:
    gcfg, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=False, max_rounds=3)
    clock = {"now": 0.0}
    try:
        llm = FakeLLM(
            [
                DeadlineExceededError("budget exhausted during retry"),
                ChatResponse(
                    content="A 正确，B 错误。\n最终答案 A",
                    usage=ChatUsage(15, 8, 23),
                ),
            ]
        )
        solver = TomeSolver(
            profile,
            retriever,
            llm,  # type: ignore[arg-type]
            tools_cfg=profile.tools,
            monotonic_fn=lambda: clock["now"],
        )
        res = solver.solve("Pick A?\nA. yes\nB. no")
        assert res.pick == "A"
        assert res.wrapup_reason == "time_budget"
        assert len(llm.calls) == 2
        assert llm.calls[0]["deadline"] == 160.0
        assert llm.calls[1]["deadline"] is None
        # No consecutive user messages when Phase 1 produced no draft on round 1.
        roles = [m["role"] for m in llm.calls[1]["messages"]]
        assert roles == ["system", "user"]
        assert "思考时间预算已到" in llm.calls[1]["messages"][-1]["content"]
    finally:
        store.close()


def test_solver_no_tools_branch_respects_soft_deadline(tmp_path: Path) -> None:
    gcfg, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=False, max_rounds=0)
    clock = {"now": 0.0}
    try:
        llm = FakeLLM(
            [
                ChatResponse(
                    content="draft",
                    reasoning="long thought",
                    finish_reason="time_budget",
                    usage=ChatUsage(10, 5, 15),
                    truncated_by_deadline=True,
                ),
                ChatResponse(
                    content="A 正确，B 错误。\n最终答案 A",
                    usage=ChatUsage(20, 6, 26),
                ),
            ]
        )
        solver = TomeSolver(
            profile,
            retriever,
            llm,  # type: ignore[arg-type]
            tools_cfg=profile.tools,
            monotonic_fn=lambda: clock["now"],
        )
        res = solver.solve("Q?\nA. 1\nB. 2")
        assert res.pick == "A"
        assert res.wrapup_reason == "time_budget"
        assert len(llm.calls) == 2
        assert llm.calls[0]["tools"] is None
        assert llm.calls[0]["deadline"] == 160.0
        assert llm.calls[1]["tools"] is None
        assert llm.calls[1]["deadline"] is None
        assert "long thought" in llm.calls[1]["messages"][-2]["content"]
    finally:
        store.close()


def test_solver_time_budget_disabled_passes_none_deadline(tmp_path: Path) -> None:
    gcfg, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=False, max_rounds=2)
    try:
        llm = FakeLLM([ChatResponse(content="A 正确，B 错误。\n最终答案 A")])
        solver = TomeSolver(profile, retriever, llm, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res = solver.solve("Q?\nA. 1\nB. 2", time_budget_sec=0)
        assert res.pick == "A"
        assert res.wrapup_reason == ""
        assert llm.calls[0]["deadline"] is None
    finally:
        store.close()


def test_solver_python_calc_enabled_toggle_and_quota_preserves_kv_prefix(tmp_path: Path) -> None:
    gcfg, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=False, max_rounds=4)
    try:
        # 1. Disabled: python_calc must NOT be exposed.
        llm_off = FakeLLM([ChatResponse(content="A 正确，B 错误。\n最终答案 A")])
        solver_off = TomeSolver(profile, retriever, llm_off, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res_off = solver_off.solve("Which formula defines C(n,k)?\nA. Binomial\nB. Exponential")
        assert res_off.python_calc_exposed is False
        names_off = [t["function"]["name"] for t in (llm_off.calls[0]["tools"] or [])]
        assert "python_calc" not in names_off

        # 2. Enabled: python_calc always exposed, quota=1 enforced without mutating `tools` prefix.
        set_yaml_value(profile.profile_path, "tools.python_calc.enabled", True)
        set_yaml_value(profile.profile_path, "tools.python_calc.max_calls", 1)
        profile_on = load_kb_profile("math_exam", root=tmp_path, global_cfg=gcfg)

        llm_calc = FakeLLM(
            [
                ChatResponse(
                    tool_calls=[ToolCall("c1", "python_calc", json.dumps({"code": "x = 12000 * 4\nx / 1000"}))],
                    usage=ChatUsage(20, 10, 30),
                ),
                ChatResponse(
                    tool_calls=[ToolCall("c2", "python_calc", json.dumps({"code": "1 + 1"}))],
                    usage=ChatUsage(30, 10, 40),
                ),
                ChatResponse(
                    content="A 正确，B 错误。\n最终答案 A",
                    usage=ChatUsage(40, 10, 50),
                ),
            ]
        )
        solver_on = TomeSolver(profile_on, retriever, llm_calc, tools_cfg=profile_on.tools)  # type: ignore[arg-type]
        res_q = solver_on.solve("数组长度 12000，每项 4 B，总字节数是多少？\nA. 48000 B\nB. 24000 B")
        assert res_q.python_calc_exposed is True
        assert res_q.pick == "A"
        assert len(res_q.tool_calls) == 2
        assert res_q.tool_calls[0].ok is True
        assert res_q.tool_calls[1].ok is False
        assert "quota (1) reached" in res_q.tool_calls[1].result_preview
        # Tools schema must stay identical across rounds to preserve KV cache prefix.
        assert llm_calc.calls[0]["tools"] == llm_calc.calls[1]["tools"] == llm_calc.calls[2]["tools"]
    finally:
        store.close()



def test_solver_multimodal_images_and_budget_wrapup_on_list_content(tmp_path: Path) -> None:
    from PIL import Image

    img_path = tmp_path / "cfg_crop.jpg"
    Image.new("RGB", (320, 180), (240, 240, 240)).save(img_path, format="JPEG")

    gcfg, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=False, max_rounds=2)
    clock = {"now": 10.0}
    try:
        # 1. Normal multimodal solve passes OpenAI image_url parts + visual system prompt hint.
        llm = FakeLLM([ChatResponse(content="结合附图判断 A 正确，B 错误。\n最终答案 A")])
        solver = TomeSolver(profile, retriever, llm, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res = solver.solve("4. 图中回边有哪些？\nA. B7->B4\nB. 无", images=[img_path])
        assert res.pick == "A"
        sys_msg = llm.calls[0]["messages"][0]["content"]
        user_msg = llm.calls[0]["messages"][1]["content"]
        assert "附图" in sys_msg
        assert isinstance(user_msg, list)
        assert user_msg[0]["type"] == "text"
        assert user_msg[1]["type"] == "image_url"
        assert user_msg[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

        # 2. Immediate soft_deadline wrap-up (has_draft=False) on multimodal list content must not crash.
        llm_wrap = FakeLLM([ChatResponse(content="A 正确，B 错误。\n最终答案 A")])
        solver2 = TomeSolver(
            profile,
            retriever,
            llm_wrap,  # type: ignore[arg-type]
            tools_cfg=profile.tools,
            monotonic_fn=lambda: clock["now"],
        )
        res2 = solver2.solve(
            "4. 图中回边有哪些？\nA. B7->B4\nB. 无",
            images=[img_path],
            time_budget_sec=10.0,
            wrapup_reserve_sec=20.0,
        )
        assert res2.pick == "A"
        assert res2.wrapup_reason == "time_budget"
        wrap_user = llm_wrap.calls[0]["messages"][1]["content"]
        assert isinstance(wrap_user, list)
        assert wrap_user[-1]["type"] == "text"
        assert "思考时间预算已到" in wrap_user[-1]["text"]
    finally:
        store.close()


def test_solver_zero_max_tool_rounds_omits_tools_prompt_section(tmp_path: Path) -> None:
    gcfg, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=True, max_rounds=0)
    try:
        llm = FakeLLM([ChatResponse(content="A 正确，B 错误。\n最终答案 A")])
        solver = TomeSolver(profile, retriever, llm, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res = solver.solve("1+1=?\nA. 2\nB. 3")
        assert res.pick == "A"
        assert llm.calls[0]["tools"] is None
        sys_msg = llm.calls[0]["messages"][0]["content"]
        assert "【可用工具】" not in sys_msg
    finally:
        store.close()
