"""End-to-end tests for TomeSolver: direct answer, multi-tool loop, and max_tool_rounds wrap-up."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from tome.agent.solver import TomeSolver
from tome.config import LLMProfileConfig, init_kb, load_global_config, load_kb_profile, set_yaml_value
from tome.kb.builder import build_kb
from tome.kb.retriever import HybridRetriever
from tome.kb.store import KnowledgeStore
from tome.llm.client import OpenAICompatClient
from tome.models import ChatResponse, ChatUsage, ToolCall
from tests.test_kb_build_and_retrieve import HashEmbeddingBackend


class FakeLLM:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat_completions(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        stream: bool = True,
        on_delta=None,
    ) -> ChatResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "tools": tools,
                "tool_choice": tool_choice,
                "stream": stream,
            }
        )
        return self._responses.pop(0)


def _setup_kb(tmp_path: Path, *, calc_enabled: bool = True, max_rounds: int = 4):
    (tmp_path / "config.yaml").write_text(
        "default_llm: fake\n"
        "llm_profiles:\n"
        "  fake:\n"
        "    base_url: https://example.com/v1\n"
        "    model: fake\n"
        "runtime:\n"
        "  kb_root: kb\n"
        "  runs_dir: runs\n",
        encoding="utf-8",
    )
    gcfg = load_global_config(root=tmp_path)
    profile = init_kb("math_exam", domain="Discrete Math", global_cfg=gcfg)
    set_yaml_value(gcfg.config_path, "tools.calculator.enabled", calc_enabled)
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
    set_yaml_value(profile.profile_path, "retrieval.prefetch_top_k", 1)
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
        solver = TomeSolver(profile, retriever, llm, tools_cfg=gcfg.tools)  # type: ignore[arg-type]
        res = solver.solve("Which formula is C(n,k)?\nA. n!/(k!(n-k)!)\nB. n^k")
        assert res.status == "done"
        assert res.pick == "A"
        assert res.tool_rounds == 0
        assert res.usage.total_tokens == 15
        assert llm.calls[0]["stream"] is True
        # Calculator must not be exposed when disabled.
        tool_names = [t["function"]["name"] for t in (llm.calls[0]["tools"] or [])]
        assert "search_knowledge" in tool_names
        assert "calculate" not in tool_names
    finally:
        store.close()


def test_solver_search_and_calculator_tools(tmp_path: Path) -> None:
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
                            name="calculate",
                            arguments_json=json.dumps({"expression": "comb(5, 2)"}),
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
        solver = TomeSolver(profile, retriever, llm, tools_cfg=gcfg.tools)  # type: ignore[arg-type]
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
            tool_calls=[ToolCall(id="x", name="calculate", arguments_json='{"expression":"1+1"}')],
            usage=ChatUsage(5, 2, 7),
        )
        llm = FakeLLM(
            [
                loop_call,
                loop_call,
                ChatResponse(content="A 正确，B 错误。\n最终答案 A", usage=ChatUsage(8, 4, 12)),
            ]
        )
        solver = TomeSolver(profile, retriever, llm, tools_cfg=gcfg.tools)  # type: ignore[arg-type]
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
        solver = TomeSolver(profile, retriever, llm, tools_cfg=gcfg.tools)  # type: ignore[arg-type]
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
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"t1","function":{"name":"calculate","arguments":"{\\"expression\\":\\"2+3\\"}"}}]}}]}\n\n'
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
        solver = TomeSolver(profile, retriever, client, tools_cfg=gcfg.tools)
        res = solver.solve("2+3=?\nA. 5\nB. 6")
        assert res.pick == "A"
        assert res.tool_rounds == 1
        assert calls["n"] == 3
    finally:
        store.close()
