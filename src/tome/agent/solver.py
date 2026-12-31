"""Unified TomeSolver agent: batched prefetch + bounded Tool Calling loop."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from tome.config import DEFAULT_TOOLS, KBProfile, normalize_tool_mode
from tome.kb.retriever import HybridRetriever
from tome.llm.client import APIError, DeadlineExceededError, OpenAICompatClient
from tome.models import (
    ChatResponse,
    ChatUsage,
    ParsedQuestion,
    SolveResult,
    ToolTraceEntry,
)
from tome.question import _extract_trailing_json, normalize_choice_answer, parse_question
from tome.tools import (
    ToolRegistry,
    create_python_calc_tool,
    create_search_knowledge_tool,
    normalize_custom_injections,
    resolve_enabled_libraries,
    should_enable_python_calc,
)

from .prompts import (
    build_budget_wrapup_prompt,
    build_interrupted_assistant_draft,
    build_system_prompt,
    build_user_message_content,
    build_user_prompt,
)


def _append_reasoning(existing: str, piece: str) -> str:
    p = (piece or "").strip()
    if not p:
        return existing
    if existing:
        return f"{existing}\n\n{p}".strip()
    return p


def _canonical_tool_args(arguments_json: str) -> str:
    raw = (arguments_json or "").strip()
    if not raw:
        return "{}"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    return json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _parse_tool_result_dict(result_json: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(result_json)
    except (TypeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


@dataclass
class _SolveState:
    retrieval_attempted: bool = False
    total_usage: ChatUsage = field(default_factory=ChatUsage)
    tool_traces: list[ToolTraceEntry] = field(default_factory=list)
    tool_rounds: int = 0
    tool_error_count: int = 0
    tool_retry_count: int = 0
    seen_tool_calls: set[tuple[str, str]] = field(default_factory=set)
    errored_tools: set[str] = field(default_factory=set)
    final_content: str = ""
    final_reasoning: str = ""
    wrapup_reason: str = ""
    interrupted_reasoning: str = ""
    interrupted_content: str = ""


class TomeSolver:
    """Domain-agnostic RAG + Tool Calling exam solver."""

    def __init__(
        self,
        kb_profile: KBProfile,
        retriever: HybridRetriever,
        llm_client: OpenAICompatClient,
        *,
        tools_cfg: dict[str, Any] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
    ) -> None:
        self.profile = kb_profile
        self.retriever = retriever
        self.llm = llm_client
        self.tools_cfg = copy.deepcopy(
            tools_cfg if tools_cfg is not None else kb_profile.tools
        )
        self._monotonic = monotonic_fn or time.monotonic

    def _tool_mode(self, tool_name: str) -> str:
        cfg = self.tools_cfg.get(tool_name)
        if not isinstance(cfg, dict):
            return "off"
        return normalize_tool_mode(cfg.get("enabled", False))

    def _tool_enabled(self, tool_name: str) -> bool:
        return self._tool_mode(tool_name) != "off"

    def _resolve_soft_deadline(
        self,
        t0: float,
        time_budget_sec: float | None,
        wrapup_reserve_sec: float | None,
    ) -> float | None:
        raw_budget = (
            self.profile.agent.get("time_budget_sec", 200.0)
            if time_budget_sec is None
            else time_budget_sec
        )
        if raw_budget is None:
            return None
        budget = float(raw_budget)
        if budget <= 0:
            return None
        raw_reserve = (
            self.profile.agent.get("wrapup_reserve_sec", 40.0)
            if wrapup_reserve_sec is None
            else wrapup_reserve_sec
        )
        reserve = max(0.0, float(raw_reserve or 0.0))
        return t0 + max(0.0, budget - reserve)

    def _build_registry(
        self,
        parsed_q: ParsedQuestion,
        tool_sources: list[dict[str, Any]],
        *,
        seen_chunk_ids: set[str] | None = None,
    ) -> tuple[ToolRegistry, bool, list[str], list[dict[str, str]]]:
        registry = ToolRegistry()
        if self._tool_enabled("search_knowledge"):
            registry.register(
                create_search_knowledge_tool(
                    self.retriever,
                    self.profile,
                    tool_sources,
                    tools_cfg=self.tools_cfg,
                    seen_chunk_ids=seen_chunk_ids,
                )
            )
        python_calc_exposed = False
        pc_mode = self._tool_mode("python_calc")
        pc_cfg = self.tools_cfg.get("python_calc") or {}
        if pc_mode == "always":
            python_calc_exposed = True
        elif pc_mode == "auto":
            extra_kw = pc_cfg.get("gate_extra_keywords")
            python_calc_exposed, _ = should_enable_python_calc(
                parsed_q,
                extra_keywords=extra_kw if isinstance(extra_kw, list) else None,
            )
        python_executable = str(pc_cfg.get("python_executable") or "").strip()
        raw_libs = pc_cfg.get("libraries")
        active_libs = resolve_enabled_libraries(
            raw_libs if isinstance(raw_libs, list) else None,
            check_installed=not bool(python_executable),
        )
        raw_custom = pc_cfg.get("custom_injections")
        try:
            custom_injections = normalize_custom_injections(
                raw_custom if isinstance(raw_custom, list) else None
            )
        except ValueError:
            custom_injections = []
        if python_calc_exposed:
            max_calls = int(pc_cfg.get("max_calls", 2))
            timeout_sec = float(pc_cfg.get("timeout_sec", 5.0))
            memory_limit_mb = int(pc_cfg.get("memory_limit_mb", 1024))
            max_output_chars = int(pc_cfg.get("max_output_chars", 2000))
            registry.register(
                create_python_calc_tool(
                    max_calls=max_calls,
                    timeout_sec=timeout_sec,
                    memory_limit_mb=memory_limit_mb,
                    max_output_chars=max_output_chars,
                    libraries=active_libs,
                    custom_injections=custom_injections,
                    python_executable=python_executable,
                )
            )
        return registry, python_calc_exposed, active_libs, custom_injections

    def _execute_tool_calls(
        self,
        state: _SolveState,
        *,
        round_idx: int,
        resp: ChatResponse,
        messages: list[dict[str, Any]],
        registry: ToolRegistry,
        emit: Callable[[dict[str, Any]], None],
    ) -> None:
        messages.append(
            {
                "role": "assistant",
                "content": resp.content or "",
                "tool_calls": [tc.to_openai_dict() for tc in resp.tool_calls],
            }
        )
        for tc in resp.tool_calls:
            if tc.name == "search_knowledge":
                state.retrieval_attempted = True

            call_sig = (tc.name, _canonical_tool_args(tc.arguments_json))
            if call_sig in state.seen_tool_calls or tc.name in state.errored_tools:
                state.tool_retry_count += 1
            state.seen_tool_calls.add(call_sig)

            result_json, ok = registry.execute(tc.name, tc.arguments_json)
            result_payload = _parse_tool_result_dict(result_json)
            has_payload_error = bool(result_payload and result_payload.get("error"))
            if not ok or has_payload_error:
                state.tool_error_count += 1
                state.errored_tools.add(tc.name)

            entry = ToolTraceEntry(
                round_index=round_idx,
                tool_call_id=tc.id,
                name=tc.name,
                arguments_json=tc.arguments_json,
                result_preview=result_json[:300],
                ok=ok,
            )
            state.tool_traces.append(entry)
            emit({"event": "tool_call", **entry.to_dict()})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_json,
                }
            )

    def _run_phase1_reasoning(
        self,
        state: _SolveState,
        *,
        messages: list[dict[str, Any]],
        registry: ToolRegistry,
        active_tools: list[dict[str, Any]] | None,
        max_rounds: int,
        stream: bool,
        delta_cb: Callable[[dict[str, str]], None] | None,
        soft_deadline: float | None,
        emit: Callable[[dict[str, Any]], None],
    ) -> None:
        if soft_deadline is not None and self._monotonic() >= soft_deadline:
            state.wrapup_reason = "time_budget"
            return

        if not active_tools:
            try:
                resp = self.llm.chat_completions(
                    messages,
                    tools=None,
                    stream=stream,
                    on_delta=delta_cb,
                    deadline=soft_deadline,
                )
            except DeadlineExceededError:
                state.wrapup_reason = "time_budget"
                return
            state.total_usage.add(resp.usage)
            if resp.truncated_by_deadline:
                state.interrupted_reasoning = resp.reasoning
                state.interrupted_content = resp.content
                state.wrapup_reason = "time_budget"
            else:
                state.final_content = resp.content
                state.final_reasoning = _append_reasoning(state.final_reasoning, resp.reasoning)
            return

        for round_idx in range(1, max_rounds + 1):
            if soft_deadline is not None and self._monotonic() >= soft_deadline:
                state.wrapup_reason = "time_budget"
                break

            try:
                resp = self.llm.chat_completions(
                    messages,
                    tools=active_tools,
                    tool_choice="auto",
                    stream=stream,
                    on_delta=delta_cb,
                    deadline=soft_deadline,
                )
            except DeadlineExceededError:
                state.wrapup_reason = "time_budget"
                break

            state.total_usage.add(resp.usage)
            if resp.truncated_by_deadline:
                state.interrupted_reasoning = resp.reasoning
                state.interrupted_content = resp.content
                state.wrapup_reason = "time_budget"
                break

            state.final_reasoning = _append_reasoning(state.final_reasoning, resp.reasoning)
            if not resp.tool_calls:
                state.final_content = resp.content
                break

            state.tool_rounds += 1
            self._execute_tool_calls(
                state,
                round_idx=round_idx,
                resp=resp,
                messages=messages,
                registry=registry,
                emit=emit,
            )

            if soft_deadline is not None and self._monotonic() >= soft_deadline:
                state.wrapup_reason = "time_budget"
                break
            if round_idx == max_rounds:
                state.wrapup_reason = "max_tool_rounds"

    def _run_phase2_wrapup(
        self,
        state: _SolveState,
        *,
        messages: list[dict[str, Any]],
        parsed_q: ParsedQuestion,
        active_tools: list[dict[str, Any]] | None,
        stream: bool,
        delta_cb: Callable[[dict[str, str]], None] | None,
        t0: float,
        emit: Callable[[dict[str, Any]], None],
    ) -> None:
        if state.wrapup_reason == "time_budget":
            emit(
                {
                    "event": "budget_wrapup",
                    "reason": state.wrapup_reason,
                    "elapsed_sec": round(self._monotonic() - t0, 3),
                }
            )
            if state.interrupted_reasoning:
                state.final_reasoning = _append_reasoning(
                    state.final_reasoning, state.interrupted_reasoning
                )
            draft = build_interrupted_assistant_draft(
                state.interrupted_reasoning, state.interrupted_content
            )
            if draft:
                messages.append({"role": "assistant", "content": draft})
                messages.append(
                    {
                        "role": "user",
                        "content": build_budget_wrapup_prompt(parsed_q, has_draft=True),
                    }
                )
            else:
                wrap_msg = build_budget_wrapup_prompt(parsed_q, has_draft=False)
                if messages and messages[-1].get("role") == "user":
                    prev_content = messages[-1]["content"]
                    if isinstance(prev_content, list):
                        new_content: Any = [
                            *prev_content,
                            {"type": "text", "text": f"\n\n{wrap_msg}"},
                        ]
                    else:
                        new_content = f"{prev_content}\n\n{wrap_msg}"
                    messages[-1] = {"role": "user", "content": new_content}
                else:
                    messages.append({"role": "user", "content": wrap_msg})
        else:
            wrap_msg = (
                "已达到工具调用轮次上限。请停止调用工具，直接基于已有信息完成最终作答；"
                '如为选择题，最后附上独立 ```json 代码块：`{"judgments": {"A": true, ...}, "answer": "<字母>"}`。'
            )
            messages.append({"role": "user", "content": wrap_msg})

        if active_tools:
            resp = self.llm.chat_completions(
                messages,
                tools=active_tools,
                tool_choice="none",
                stream=stream,
                on_delta=delta_cb,
                deadline=None,
            )
        else:
            resp = self.llm.chat_completions(
                messages,
                tools=None,
                stream=stream,
                on_delta=delta_cb,
                deadline=None,
            )
        state.total_usage.add(resp.usage)
        state.final_content = resp.content
        state.final_reasoning = _append_reasoning(state.final_reasoning, resp.reasoning)

    def _finalize_solve_result(
        self,
        state: _SolveState,
        *,
        parsed_q: ParsedQuestion,
        prefetch_sources: list[dict[str, Any]],
        tool_sources: list[dict[str, Any]],
        python_calc_exposed: bool,
        t0: float,
    ) -> SolveResult:
        raw_answer_text = state.final_content.strip()
        answer_text = raw_answer_text
        pick = ""
        warning = ""
        trailing_json_obj: dict[str, Any] | None = None
        if parsed_q.is_choice:
            _, trailing_json_obj = _extract_trailing_json(raw_answer_text)
            answer_text, pick, warning = normalize_choice_answer(
                raw_answer_text,
                parsed_q.labels,
                select_false=parsed_q.select_false,
            )
            if not pick:
                answer_extraction_method = "empty"
            elif trailing_json_obj is not None:
                answer_extraction_method = "json"
            else:
                answer_extraction_method = "regex_fallback"
        else:
            answer_extraction_method = "direct" if answer_text else "empty"

        seen_source_ids: set[str] = set()
        combined_sources: list[dict[str, Any]] = []
        for src in (*prefetch_sources, *tool_sources):
            cid = str(src.get("chunk_id", ""))
            if cid and cid in seen_source_ids:
                continue
            if cid:
                seen_source_ids.add(cid)
            combined_sources.append(src)
        retrieval_scores = [
            float(src["score"])
            for src in (*prefetch_sources, *tool_sources)
            if isinstance(src.get("score"), (int, float))
        ]
        retrieval_top_score = round(max(retrieval_scores), 6) if retrieval_scores else None

        return SolveResult(
            status="done",
            answer=answer_text,
            pick=pick,
            reasoning=state.final_reasoning,
            warning=warning,
            prefetch_sources=prefetch_sources,
            tool_sources=tool_sources,
            tool_calls=state.tool_traces,
            tool_rounds=state.tool_rounds,
            usage=state.total_usage,
            elapsed_sec=round(self._monotonic() - t0, 3),
            wrapup_reason=state.wrapup_reason,
            python_calc_exposed=python_calc_exposed,
            wrap_up_triggered=bool(state.wrapup_reason),
            retrieval_attempted=state.retrieval_attempted,
            retrieval_hit_count=len(combined_sources),
            retrieval_top_score=retrieval_top_score,
            answer_extraction_method=answer_extraction_method,
            tool_error_count=state.tool_error_count,
            tool_retry_count=state.tool_retry_count,
            raw_trailing_json=dict(trailing_json_obj) if isinstance(trailing_json_obj, dict) else None,
        )

    def solve(
        self,
        question_text: str,
        *,
        images: Sequence[Path | str] | None = None,
        stream: bool = True,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        time_budget_sec: float | None = None,
        wrapup_reserve_sec: float | None = None,
    ) -> SolveResult:
        t0 = self._monotonic()
        soft_deadline = self._resolve_soft_deadline(t0, time_budget_sec, wrapup_reserve_sec)
        emit = on_event or (lambda _: None)

        image_paths = [Path(p) for p in (images or []) if p and Path(p).is_file()]
        parsed_q = parse_question(question_text)
        prefetch_context = ""
        prefetch_sources: list[dict[str, Any]] = []
        retrieval_attempted = False
        if bool(self.profile.retrieval.get("prefetch_enabled", True)):
            retrieval_attempted = True
            emit({"event": "stage", "stage": "prefetch"})
            prefetch_context, hits = self.retriever.prefetch(parsed_q)
            prefetch_sources = [h.to_source_dict() for h in hits]
            emit({"event": "sources", "stage": "prefetch", "items": prefetch_sources})

        tool_sources: list[dict[str, Any]] = []
        seen_chunk_ids = {str(s["chunk_id"]) for s in prefetch_sources if s.get("chunk_id")}
        registry, python_calc_exposed, active_libs, custom_injections = self._build_registry(
            parsed_q, tool_sources, seen_chunk_ids=seen_chunk_ids
        )
        openai_tools = registry.openai_tools()
        user_content = build_user_message_content(
            build_user_prompt(parsed_q, prefetch_context), image_paths
        )
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": build_system_prompt(
                    self.profile,
                    parsed_q,
                    registry.names(),
                    has_images=bool(image_paths),
                    python_calc_libraries=active_libs,
                    python_calc_custom_injections=custom_injections,
                ),
            },
            {"role": "user", "content": user_content},
        ]

        max_rounds = max(0, int(self.profile.agent.get("max_tool_rounds", 4)))
        active_tools = openai_tools if (max_rounds > 0 and openai_tools) else None
        delta_cb = (
            (lambda delta: emit({"event": "delta", **delta}))
            if (stream and on_event is not None)
            else None
        )
        state = _SolveState(retrieval_attempted=retrieval_attempted)

        try:
            emit({"event": "stage", "stage": "reasoning"})
            self._run_phase1_reasoning(
                state,
                messages=messages,
                registry=registry,
                active_tools=active_tools,
                max_rounds=max_rounds,
                stream=stream,
                delta_cb=delta_cb,
                soft_deadline=soft_deadline,
                emit=emit,
            )
            if state.wrapup_reason:
                self._run_phase2_wrapup(
                    state,
                    messages=messages,
                    parsed_q=parsed_q,
                    active_tools=active_tools,
                    stream=stream,
                    delta_cb=delta_cb,
                    t0=t0,
                    emit=emit,
                )
        except APIError:
            raise

        return self._finalize_solve_result(
            state,
            parsed_q=parsed_q,
            prefetch_sources=prefetch_sources,
            tool_sources=tool_sources,
            python_calc_exposed=python_calc_exposed,
            t0=t0,
        )
