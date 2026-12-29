"""Unit and integration tests for solver risk telemetry, risk engine, and exam model serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.test_solver import FakeLLM, _setup_kb
from tome.agent.solver import TomeSolver
from tome.exam.models import QuestionItem, QuestionResultRecord
from tome.exam.risk import (
    DEFAULT_WEAK_RETRIEVAL_THRESHOLD,
    RiskAssessment,
    RiskFlag,
    assess_question_risk,
    extract_solve_diagnostics,
)
from tome.kb.retriever import HybridRetriever
from tome.models import ChatResponse, ChatUsage, DocumentChunk, RetrievalHit, SolveResult, ToolCall


# ---------------------------------------------------------------------------
# 1. Pure Risk Engine: Clean / Low-Risk & Individual Signals
# ---------------------------------------------------------------------------


def test_clean_solve_result_has_no_risk() -> None:
    res = SolveResult(
        status="done",
        answer="逐项分析完成。\n最终答案 A",
        pick="A",
        wrap_up_triggered=False,
        retrieval_attempted=True,
        retrieval_hit_count=4,
        retrieval_top_score=0.052,
        answer_extraction_method="json",
        tool_error_count=0,
        tool_retry_count=0,
    )
    assessment = assess_question_risk(res)
    assert assessment.needs_review is False
    assert assessment.risk_level == "none"
    assert assessment.risk_score == 0
    assert assessment.flags == []
    assert assessment.to_dict() == {
        "needs_review": False,
        "risk_level": "none",
        "risk_score": 0,
        "flags": [],
    }


def test_clean_open_ended_and_no_retrieval_attempted() -> None:
    res = SolveResult(
        status="done",
        answer="快速排序平均时间复杂度为 O(n log n)。",
        pick="",
        wrap_up_triggered=False,
        retrieval_attempted=False,
        retrieval_hit_count=0,
        retrieval_top_score=None,
        answer_extraction_method="direct",
        tool_error_count=0,
        tool_retry_count=0,
    )
    assessment = assess_question_risk(res)
    assert assessment.needs_review is False
    assert assessment.risk_level == "none"
    assert assessment.flags == []


def test_signal_wrap_up_time_budget_and_max_rounds() -> None:
    # Phase-1 time budget truncation -> high severity
    res_budget = SolveResult(
        status="done",
        answer="A 正确。\n最终答案 A",
        pick="A",
        wrapup_reason="time_budget",
        wrap_up_triggered=True,
        answer_extraction_method="json",
    )
    a_budget = assess_question_risk(res_budget)
    assert a_budget.needs_review is True
    assert a_budget.risk_level == "high"
    assert a_budget.risk_score == 40
    assert len(a_budget.flags) == 1
    assert a_budget.flags[0].code == "wrap_up_truncated"
    assert a_budget.flags[0].label == "超时截断"
    assert a_budget.flags[0].severity == "high"

    # Legacy result with only wrapup_reason="time_budget" still triggers
    res_legacy = SolveResult(
        status="done",
        answer="A 正确。\n最终答案 A",
        pick="A",
        wrapup_reason="time_budget",
        answer_extraction_method="json",
    )
    assert assess_question_risk(res_legacy).risk_level == "high"

    # Max tool rounds wrap-up -> medium severity
    res_rounds = SolveResult(
        status="done",
        answer="A 正确。\n最终答案 A",
        pick="A",
        wrapup_reason="max_tool_rounds",
        wrap_up_triggered=True,
        answer_extraction_method="json",
    )
    a_rounds = assess_question_risk(res_rounds)
    assert a_rounds.needs_review is True
    assert a_rounds.risk_level == "medium"
    assert a_rounds.flags[0].code == "wrap_up_truncated"
    assert a_rounds.flags[0].severity == "medium"


def test_signal_empty_and_weak_kb_retrieval() -> None:
    # Empty retrieval -> high severity
    res_empty = SolveResult(
        status="done",
        answer="最终答案 B",
        pick="B",
        retrieval_attempted=True,
        retrieval_hit_count=0,
        retrieval_top_score=None,
        answer_extraction_method="json",
    )
    a_empty = assess_question_risk(res_empty)
    assert a_empty.needs_review is True
    assert a_empty.risk_level == "high"
    assert [f.code for f in a_empty.flags] == ["retrieval_empty"]
    assert a_empty.flags[0].label == "检索为空"
    assert a_empty.flags[0].severity == "high"

    # Weak retrieval (below default threshold) -> medium severity
    res_weak = SolveResult(
        status="done",
        answer="最终答案 B",
        pick="B",
        retrieval_attempted=True,
        retrieval_hit_count=2,
        retrieval_top_score=DEFAULT_WEAK_RETRIEVAL_THRESHOLD / 2.0,
        answer_extraction_method="json",
    )
    a_weak = assess_question_risk(res_weak)
    assert a_weak.needs_review is True
    assert a_weak.risk_level == "medium"
    assert [f.code for f in a_weak.flags] == ["retrieval_weak"]
    assert a_weak.flags[0].label == "检索相关性弱"
    assert a_weak.flags[0].severity == "medium"

    # Configurable weak_retrieval_threshold overrides default
    a_custom_ok = assess_question_risk(res_weak, weak_retrieval_threshold=0.005)
    assert a_custom_ok.needs_review is False
    assert a_custom_ok.risk_level == "none"

    a_custom_strict = assess_question_risk(
        SolveResult(
            status="done",
            answer="最终答案 B",
            pick="B",
            retrieval_attempted=True,
            retrieval_hit_count=3,
            retrieval_top_score=0.03,
            answer_extraction_method="json",
        ),
        weak_retrieval_threshold=0.04,
    )
    assert a_custom_strict.needs_review is True
    assert a_custom_strict.flags[0].code == "retrieval_weak"


def test_signal_json_fallback_empty_answer_and_consistency_warning() -> None:
    # Trailing JSON failed, regex fallback extracted pick -> medium severity
    res_fallback = SolveResult(
        status="done",
        answer="A 正确，B 错误。\n最终答案 A",
        pick="A",
        answer_extraction_method="regex_fallback",
    )
    a_fb = assess_question_risk(res_fallback)
    assert a_fb.needs_review is True
    assert a_fb.risk_level == "medium"
    assert [f.code for f in a_fb.flags] == ["json_fallback"]
    assert a_fb.flags[0].label == "JSON解析回退"

    # Empty extraction -> high severity
    res_empty = SolveResult(
        status="done",
        answer="分析不明确",
        pick="",
        warning="未得到明确的有效选项",
        answer_extraction_method="empty",
    )
    a_empty = assess_question_risk(res_empty)
    assert a_empty.needs_review is True
    assert a_empty.risk_level == "high"
    assert [f.code for f in a_empty.flags] == ["answer_empty"]
    assert "未得到明确的有效选项" in a_empty.flags[0].detail

    # Completely blank answer even if extraction_method omitted
    res_blank = SolveResult(status="done", answer="", pick="")
    a_blank = assess_question_risk(res_blank)
    assert a_blank.needs_review is True
    assert a_blank.risk_level == "high"
    assert a_blank.flags[0].code == "answer_empty"

    # JSON answer vs judgments inconsistency warning
    res_warn = SolveResult(
        status="done",
        answer="最终答案 A",
        pick="A",
        warning="JSON 中 answer(A) 与逐项 judgments(AC) 不一致，请人工复核",
        answer_extraction_method="json",
    )
    a_warn = assess_question_risk(res_warn)
    assert a_warn.needs_review is True
    assert a_warn.risk_level == "high"
    assert a_warn.flags[0].code == "answer_warning"


def test_signal_tool_errors_and_retries() -> None:
    # Single tool error without retry -> medium
    a_err1 = assess_question_risk(
        {"tool_error_count": 1, "tool_retry_count": 0, "answer_extraction_method": "json"}
    )
    assert a_err1.needs_review is True
    assert a_err1.risk_level == "medium"
    assert a_err1.flags[0].code == "tool_error_or_retry"
    assert a_err1.flags[0].label == "工具调用报错"

    # Single retry without error is below default retry_threshold=2 -> clean
    a_retry1 = assess_question_risk(
        {"tool_error_count": 0, "tool_retry_count": 1, "answer_extraction_method": "json"}
    )
    assert a_retry1.needs_review is False

    # Repeated retries (>= 2) -> medium; >= 3 -> high
    a_retry2 = assess_question_risk(
        {"tool_error_count": 0, "tool_retry_count": 2, "answer_extraction_method": "json"}
    )
    assert a_retry2.needs_review is True
    assert a_retry2.risk_level == "medium"
    assert a_retry2.flags[0].label == "工具重复重试"

    a_retry3 = assess_question_risk(
        {"tool_error_count": 0, "tool_retry_count": 3, "answer_extraction_method": "json"}
    )
    assert a_retry3.risk_level == "high"

    # Error + retry -> high
    a_both = assess_question_risk(
        {"tool_error_count": 1, "tool_retry_count": 1, "answer_extraction_method": "json"}
    )
    assert a_both.risk_level == "high"
    assert a_both.flags[0].label == "工具调用报错/重试"


def test_multi_signal_aggregation_and_score_cap() -> None:
    # Two medium signals escalate risk_level to high
    a_two_med = assess_question_risk(
        {
            "retrieval_attempted": True,
            "retrieval_hit_count": 1,
            "retrieval_top_score": 0.01,
            "answer_extraction_method": "regex_fallback",
        }
    )
    assert a_two_med.needs_review is True
    assert a_two_med.risk_level == "high"
    assert a_two_med.risk_score == 45
    assert {f.code for f in a_two_med.flags} == {"retrieval_weak", "json_fallback"}

    # All 4 signals firing simultaneously cap risk_score at 100
    a_all = assess_question_risk(
        SolveResult(
            status="done",
            answer="最终答案 A",
            pick="A",
            wrap_up_triggered=True,
            wrapup_reason="time_budget",
            retrieval_attempted=True,
            retrieval_hit_count=0,
            retrieval_top_score=None,
            answer_extraction_method="regex_fallback",
            tool_error_count=2,
            tool_retry_count=2,
        )
    )
    assert a_all.needs_review is True
    assert a_all.risk_level == "high"
    assert a_all.risk_score == 100
    assert {f.code for f in a_all.flags} == {
        "wrap_up_truncated",
        "retrieval_empty",
        "json_fallback",
        "tool_error_or_retry",
    }

    # RiskFlag round-trip
    flag_dict = a_all.flags[0].to_dict()
    assert RiskFlag.from_dict(flag_dict) == a_all.flags[0]

    # Unsupported input raises TypeError
    with pytest.raises(TypeError):
        extract_solve_diagnostics("invalid")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Solver Instrumentation Integration Tests (Mocked LLM / Retriever / Tools)
# ---------------------------------------------------------------------------


def test_solver_telemetry_clean_json_vs_regex_fallback_vs_empty(tmp_path: Path) -> None:
    _, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=False)
    try:
        # A. Clean trailing JSON choice solve
        llm_json = FakeLLM(
            [
                ChatResponse(
                    content=(
                        "- A 正确，C(n,k) 定义成立。\n"
                        "- B 错误。\n"
                        "```json\n"
                        '{"judgments": {"A": true, "B": false}, "answer": "A"}\n'
                        "```"
                    ),
                    usage=ChatUsage(10, 10, 20),
                )
            ]
        )
        solver = TomeSolver(profile, retriever, llm_json, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res_json = solver.solve("Which formula is C(n,k)?\nA. n!/(k!(n-k)!)\nB. n^k")
        assert res_json.pick == "A"
        assert res_json.wrap_up_triggered is False
        assert res_json.retrieval_attempted is True
        assert res_json.retrieval_hit_count >= 1
        assert res_json.retrieval_top_score is not None and res_json.retrieval_top_score > 0.02
        assert res_json.answer_extraction_method == "json"
        assert res_json.tool_error_count == 0
        assert res_json.tool_retry_count == 0
        assert assess_question_risk(res_json).needs_review is False

        # B. Regex fallback (no trailing JSON block)
        llm_fallback = FakeLLM(
            [ChatResponse(content="A 正确，B 错误。\n最终答案 A", usage=ChatUsage(10, 8, 18))]
        )
        solver_fb = TomeSolver(profile, retriever, llm_fallback, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res_fb = solver_fb.solve("Which formula is C(n,k)?\nA. n!/(k!(n-k)!)\nB. n^k")
        assert res_fb.pick == "A"
        assert res_fb.answer_extraction_method == "regex_fallback"
        a_fb = assess_question_risk(res_fb)
        assert a_fb.needs_review is True
        assert [f.code for f in a_fb.flags] == ["json_fallback"]

        # C. Unextractable choice answer -> empty
        llm_empty = FakeLLM([ChatResponse(content="无法判断，题目信息不足。", usage=ChatUsage(10, 5, 15))])
        solver_empty = TomeSolver(profile, retriever, llm_empty, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res_empty = solver_empty.solve("Which formula is C(n,k)?\nA. n!/(k!(n-k)!)\nB. n^k")
        assert res_empty.pick == ""
        assert res_empty.answer_extraction_method == "empty"
        a_empty = assess_question_risk(res_empty)
        assert a_empty.risk_level == "high"
        assert a_empty.flags[0].code == "answer_empty"

        # D. Open-ended question -> direct vs empty
        llm_open = FakeLLM([ChatResponse(content="二项式系数公式为 n!/(k!(n-k)!)。", usage=ChatUsage(5, 5, 10))])
        solver_open = TomeSolver(profile, retriever, llm_open, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res_open = solver_open.solve("请写出二项式系数 C(n,k) 的定义公式。")
        assert res_open.answer_extraction_method == "direct"
        assert assess_question_risk(res_open).needs_review is False
    finally:
        store.close()


def test_solver_telemetry_wrap_up_truncation(tmp_path: Path) -> None:
    _, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=False, max_rounds=2)
    clock = {"now": 0.0}
    try:
        llm = FakeLLM(
            [
                ChatResponse(
                    content="初步分析...",
                    reasoning="思考很长时间",
                    finish_reason="time_budget",
                    truncated_by_deadline=True,
                ),
                ChatResponse(
                    content='A 正确，B 错误。\n```json\n{"judgments": {"A": true, "B": false}, "answer": "A"}\n```'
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
        res = solver.solve("Which formula is C(n,k)?\nA. n!/(k!(n-k)!)\nB. n^k")
        assert res.wrap_up_triggered is True
        assert res.wrapup_reason == "time_budget"
        assert res.answer_extraction_method == "json"
        assessment = assess_question_risk(res)
        assert assessment.needs_review is True
        assert assessment.risk_level == "high"
        assert [f.code for f in assessment.flags] == ["wrap_up_truncated"]
    finally:
        store.close()


def test_solver_telemetry_empty_and_weak_retrieval(tmp_path: Path) -> None:
    # Lexical-only retriever querying an unrelated topic genuinely returns 0 hits
    _, profile, store, _ = _setup_kb(tmp_path, calc_enabled=False)
    retriever = HybridRetriever(profile, store, embedding_backend=None)
    try:
        llm = FakeLLM(
            [
                ChatResponse(
                    content='A 正确，B 错误。\n```json\n{"judgments": {"A": true, "B": false}, "answer": "A"}\n```'
                )
            ]
        )
        solver = TomeSolver(profile, retriever, llm, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res = solver.solve("量子力学薛定谔方程？\nA. 选项一\nB. 选项二")
        assert res.retrieval_attempted is True
        assert res.retrieval_hit_count == 0
        assert res.retrieval_top_score is None
        assessment = assess_question_risk(res)
        assert assessment.needs_review is True
        assert assessment.risk_level == "high"
        assert [f.code for f in assessment.flags] == ["retrieval_empty"]

        # When prefetch is disabled and search_knowledge is not invoked -> retrieval_attempted=False
        profile.retrieval["prefetch_enabled"] = False
        llm2 = FakeLLM(
            [
                ChatResponse(
                    content='A 正确，B 错误。\n```json\n{"judgments": {"A": true, "B": false}, "answer": "A"}\n```'
                )
            ]
        )
        solver2 = TomeSolver(profile, retriever, llm2, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res2 = solver2.solve("量子力学薛定谔方程？\nA. 选项一\nB. 选项二")
        assert res2.retrieval_attempted is False
        assert res2.retrieval_hit_count == 0
        assert res2.retrieval_top_score is None
        assert assess_question_risk(res2).needs_review is False

        # When prefetch is disabled but model calls search_knowledge -> retrieval_attempted=True
        llm3 = FakeLLM(
            [
                ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="s1",
                            name="search_knowledge",
                            arguments_json=json.dumps({"query": "nonexistent quantum topic"}),
                        )
                    ]
                ),
                ChatResponse(
                    content='A 正确，B 错误。\n```json\n{"judgments": {"A": true, "B": false}, "answer": "A"}\n```'
                ),
            ]
        )
        solver3 = TomeSolver(profile, retriever, llm3, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res3 = solver3.solve("量子力学薛定谔方程？\nA. 选项一\nB. 选项二")
        assert res3.retrieval_attempted is True
        assert res3.retrieval_hit_count == 0
        assert assess_question_risk(res3).flags[0].code == "retrieval_empty"
    finally:
        store.close()


def test_solver_telemetry_weak_retrieval_score_via_mock_retriever(tmp_path: Path) -> None:
    _, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=False)

    class _WeakRetriever:
        def __init__(self, inner: HybridRetriever) -> None:
            self.store = inner.store

        def prefetch(self, _parsed_q: Any) -> tuple[str, list[RetrievalHit]]:
            chunk = DocumentChunk(
                chunk_id="weak-1",
                content_hash="h1",
                collection="formulas",
                doc_id="d1",
                seq=1,
                title="Loosely Related",
                body="Some unrelated snippet.",
                source="d1",
            )
            return "[1] Some unrelated snippet.", [RetrievalHit(chunk=chunk, score=0.009, via="lexical")]

        def retrieve(self, *_args: Any, **_kwargs: Any) -> list[RetrievalHit]:
            return []

    try:
        llm = FakeLLM(
            [
                ChatResponse(
                    content='A 正确，B 错误。\n```json\n{"judgments": {"A": true, "B": false}, "answer": "A"}\n```'
                )
            ]
        )
        solver = TomeSolver(profile, _WeakRetriever(retriever), llm, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res = solver.solve("Test?\nA. 1\nB. 2")
        assert res.retrieval_attempted is True
        assert res.retrieval_hit_count == 1
        assert res.retrieval_top_score == pytest.approx(0.009)
        assessment = assess_question_risk(res)
        assert assessment.needs_review is True
        assert assessment.risk_level == "medium"
        assert [f.code for f in assessment.flags] == ["retrieval_weak"]
    finally:
        store.close()


def test_solver_telemetry_tool_errors_and_retries(tmp_path: Path) -> None:
    _, profile, store, retriever = _setup_kb(tmp_path, calc_enabled=True, max_rounds=4)
    profile.tools["calculator"]["max_calls"] = 5
    try:
        # Round 1: calculator syntax error (tool_error_count=1) + search_knowledge empty query soft error (tool_error_count=2)
        # Round 2: retry calculate after prior error (tool_retry_count=1)
        # Round 3: duplicate identical calculate call (tool_retry_count=2)
        llm = FakeLLM(
            [
                ChatResponse(
                    tool_calls=[
                        ToolCall(id="c1", name="calculate", arguments_json=json.dumps({"expression": "1 +* 2"})),
                        ToolCall(id="s1", name="search_knowledge", arguments_json=json.dumps({"query": "   "})),
                    ]
                ),
                ChatResponse(
                    tool_calls=[
                        ToolCall(id="c2", name="calculate", arguments_json=json.dumps({"expression": "2 + 3"})),
                    ]
                ),
                ChatResponse(
                    tool_calls=[
                        ToolCall(id="c3", name="calculate", arguments_json=json.dumps({"expression": "2 + 3"})),
                    ]
                ),
                ChatResponse(
                    content='A 正确，B 错误。\n```json\n{"judgments": {"A": true, "B": false}, "answer": "A"}\n```'
                ),
            ]
        )
        solver = TomeSolver(profile, retriever, llm, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res = solver.solve("2+3=?\nA. 5\nB. 6")
        assert res.pick == "A"
        assert res.tool_error_count == 2
        assert res.tool_retry_count == 2
        assessment = assess_question_risk(res)
        assert assessment.needs_review is True
        assert assessment.risk_level == "high"
        assert [f.code for f in assessment.flags] == ["tool_error_or_retry"]
        assert assessment.flags[0].label == "工具调用报错/重试"

        # Pure repeated duplicate calls with 0 errors -> tool_error_count=0, tool_retry_count=2
        llm_dup = FakeLLM(
            [
                ChatResponse(tool_calls=[ToolCall(id="d1", name="calculate", arguments_json='{"expression": "2+3"}')]),
                ChatResponse(tool_calls=[ToolCall(id="d2", name="calculate", arguments_json='{"expression": "2+3"}')]),
                ChatResponse(tool_calls=[ToolCall(id="d3", name="calculate", arguments_json='{"expression": "2+3"}')]),
                ChatResponse(
                    content='A 正确，B 错误。\n```json\n{"judgments": {"A": true, "B": false}, "answer": "A"}\n```'
                ),
            ]
        )
        solver_dup = TomeSolver(profile, retriever, llm_dup, tools_cfg=profile.tools)  # type: ignore[arg-type]
        res_dup = solver_dup.solve("2+3=?\nA. 5\nB. 6")
        assert res_dup.tool_error_count == 0
        assert res_dup.tool_retry_count == 2
        a_dup = assess_question_risk(res_dup)
        assert a_dup.needs_review is True
        assert a_dup.risk_level == "medium"
        assert a_dup.flags[0].label == "工具重复重试"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. Backward-Compatible Exam Model Serialization Round-Trip
# ---------------------------------------------------------------------------


def test_question_item_backward_compatible_deserialization() -> None:
    # Legacy persisted session.json payload without any risk or diagnostics fields
    legacy_payload = {
        "id": "q_001",
        "label": "1",
        "text": "1. 测试题\nA. 1\nB. 2",
        "context_id": "ctx_1",
        "binding_source": "scope",
        "solved_context_id": "ctx_1",
        "solved_context_version": 1,
        "solved_crop_ids": [],
        "source_image_ids": ["img_1"],
        "status": "done",
        "priority": 0,
        "queue_seq": 1,
        "parse_warnings": [],
        "has_figure": False,
        "crops": [],
        "result": {
            "pick": "A",
            "answer": "A 正确。\n最终答案 A",
            "reasoning": "推导略",
            "warning": "",
            "error": "",
            "elapsed_sec": 1.23,
            "tool_rounds": 0,
            "tool_calls": [],
            "sources": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "wrapup_reason": "",
            "calculator_exposed": False,
            "used_vision": False,
        },
    }
    item = QuestionItem.from_dict(legacy_payload)
    assert item.id == "q_001"
    assert item.needs_review is False
    assert item.risk_level == "none"
    assert item.risk_score == 0
    assert item.risk_flags == []
    assert item.solve_diagnostics is None
    assert item.result is not None
    assert item.result.needs_review is False
    assert item.result.risk_level == "none"
    assert item.result.risk_score == 0
    assert item.result.risk_flags == []
    assert item.result.solve_diagnostics is None


def test_question_item_and_result_risk_round_trip() -> None:
    solve_res = SolveResult(
        status="done",
        answer="A 正确，B 错误。\n最终答案 A",
        pick="A",
        wrap_up_triggered=True,
        wrapup_reason="time_budget",
        retrieval_attempted=True,
        retrieval_hit_count=0,
        retrieval_top_score=None,
        answer_extraction_method="regex_fallback",
        tool_error_count=1,
        tool_retry_count=0,
    )
    assessment: RiskAssessment = assess_question_risk(solve_res)
    diagnostics = extract_solve_diagnostics(solve_res)

    item = QuestionItem(
        id="q_002",
        label="2",
        text="2. 风险题\nA. 正确\nB. 错误",
        status="done",
        result=QuestionResultRecord(pick="A", answer=solve_res.answer),
    )
    item.apply_risk_assessment(assessment, diagnostics=diagnostics)

    raw_json = json.dumps(item.to_dict(), ensure_ascii=False)
    restored = QuestionItem.from_dict(json.loads(raw_json))

    assert restored.needs_review is True
    assert restored.risk_level == "high"
    assert restored.risk_score == assessment.risk_score
    assert len(restored.risk_flags) == 4
    assert {f["code"] for f in restored.risk_flags} == {
        "wrap_up_truncated",
        "retrieval_empty",
        "json_fallback",
        "tool_error_or_retry",
    }
    assert restored.solve_diagnostics == diagnostics
    assert restored.result is not None
    assert restored.result.needs_review is True
    assert restored.result.risk_level == "high"
    assert restored.result.risk_score == assessment.risk_score
    assert restored.result.risk_flags == restored.risk_flags
    assert restored.result.solve_diagnostics == diagnostics


def test_question_item_inherits_result_risk_and_sanitizes_corrupt_values() -> None:
    # When top-level risk keys are absent but result has them, QuestionItem inherits them
    payload = {
        "id": "q_003",
        "text": "Q3",
        "status": "done",
        "result": {
            "pick": "B",
            "needs_review": True,
            "risk_level": "medium",
            "risk_score": 25,
            "risk_flags": [{"code": "json_fallback", "label": "JSON解析回退", "detail": "...", "severity": "medium"}],
            "solve_diagnostics": {"answer_extraction_method": "regex_fallback"},
        },
    }
    item = QuestionItem.from_dict(payload)
    assert item.needs_review is True
    assert item.risk_level == "medium"
    assert item.risk_score == 25
    assert len(item.risk_flags) == 1
    assert item.solve_diagnostics == {"answer_extraction_method": "regex_fallback"}

    # Invalid persisted values sanitize gracefully
    bad_payload = {
        "id": "q_004",
        "text": "Q4",
        "needs_review": False,
        "risk_level": "UNKNOWN_LEVEL",
        "risk_score": -10,
        "risk_flags": ["not-a-dict", {"code": "ok"}],
        "solve_diagnostics": "not-a-dict",
    }
    sanitized = QuestionItem.from_dict(bad_payload)
    assert sanitized.risk_level == "none"
    assert sanitized.risk_score == 0
    assert sanitized.risk_flags == [{"code": "ok"}]
    assert sanitized.solve_diagnostics is None
