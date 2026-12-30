"""Pure risk-assessment engine for highlighting questions that need human review."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from tome.models import SolveResult

RiskSeverity = Literal["medium", "high"]
RiskLevel = Literal["none", "medium", "high"]

# Calibrated for HybridRetriever RRF scores (default rrf_k=40, lex_w=1.0, dense_w=1.15):
# rank-1 lexical ~0.0244, rank-1 dense ~0.0280, rank-1 hybrid ~0.0524.
DEFAULT_WEAK_RETRIEVAL_THRESHOLD: float = 0.02
DEFAULT_TOOL_RETRY_THRESHOLD: int = 2


@dataclass(frozen=True)
class RiskFlag:
    """Single risk signal detected from solver telemetry."""

    code: str
    label: str
    detail: str
    severity: RiskSeverity = "medium"

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "label": self.label,
            "detail": self.detail,
            "severity": self.severity,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RiskFlag:
        sev: RiskSeverity = "high" if str(data.get("severity")) == "high" else "medium"
        return cls(
            code=str(data.get("code") or ""),
            label=str(data.get("label") or ""),
            detail=str(data.get("detail") or ""),
            severity=sev,
        )


@dataclass
class RiskAssessment:
    """Aggregated review-risk assessment for a solved question."""

    needs_review: bool = False
    risk_level: RiskLevel = "none"
    risk_score: int = 0
    flags: list[RiskFlag] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "needs_review": self.needs_review,
            "risk_level": self.risk_level,
            "risk_score": self.risk_score,
            "flags": [f.to_dict() for f in self.flags],
        }


def _to_float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def extract_solve_diagnostics(result: SolveResult | Mapping[str, Any]) -> dict[str, Any]:
    """Extract a normalized JSON-serializable diagnostics dictionary from SolveResult or mapping."""
    if isinstance(result, SolveResult):
        return result.diagnostics_dict()
    if isinstance(result, Mapping):
        wrapup_reason = str(result.get("wrapup_reason") or "")
        wrap_up_triggered = bool(result.get("wrap_up_triggered", False)) or bool(wrapup_reason)
        raw_tj = result.get("raw_trailing_json")
        return {
            "wrap_up_triggered": wrap_up_triggered,
            "wrapup_reason": wrapup_reason,
            "retrieval_attempted": bool(result.get("retrieval_attempted", False)),
            "retrieval_hit_count": max(0, _to_int(result.get("retrieval_hit_count"), 0)),
            "retrieval_top_score": _to_float_or_none(result.get("retrieval_top_score")),
            "answer_extraction_method": str(result.get("answer_extraction_method") or ""),
            "tool_error_count": max(0, _to_int(result.get("tool_error_count"), 0)),
            "tool_retry_count": max(0, _to_int(result.get("tool_retry_count"), 0)),
            "tool_rounds": max(0, _to_int(result.get("tool_rounds"), 0)),
            "warning": str(result.get("warning") or ""),
            "raw_trailing_json": dict(raw_tj) if isinstance(raw_tj, Mapping) else None,
        }
    raise TypeError(f"Unsupported result type for diagnostics extraction: {type(result).__name__}")


def assess_question_risk(
    result: SolveResult | Mapping[str, Any],
    *,
    weak_retrieval_threshold: float = DEFAULT_WEAK_RETRIEVAL_THRESHOLD,
    tool_retry_threshold: int = DEFAULT_TOOL_RETRY_THRESHOLD,
) -> RiskAssessment:
    """Assess review risk from a SolveResult or diagnostic dictionary.

    Signals evaluated:
    1. Phase-1 time-budget / wrap-up truncation (`wrap_up_triggered` / `wrapup_reason`).
    2. Empty or weak KB retrieval (`retrieval_attempted`, `retrieval_hit_count`, `retrieval_top_score`).
    3. Trailing JSON extraction fallback or empty answer (`answer_extraction_method`, empty answer/pick).
    4. Tool errors or repeated retries (`tool_error_count`, `tool_retry_count`).
    5. Solver error or answer-consistency warning (`error`, `warning`).
    """
    diag = extract_solve_diagnostics(result)

    status = ""
    error_text = ""
    has_answer_field = False
    answer_text = ""
    pick_text = ""

    if isinstance(result, SolveResult):
        status = str(result.status or "")
        error_text = str(result.error or "").strip()
        has_answer_field = True
        answer_text = str(result.answer or "").strip()
        pick_text = str(result.pick or "").strip()
    elif isinstance(result, Mapping):
        status = str(result.get("status") or "")
        error_text = str(result.get("error") or "").strip()
        if "answer" in result or "pick" in result:
            has_answer_field = True
            answer_text = str(result.get("answer") or "").strip()
            pick_text = str(result.get("pick") or "").strip()

    flags: list[RiskFlag] = []
    score = 0

    # 0. Explicit solve failure
    if status == "error" or error_text:
        flags.append(
            RiskFlag(
                code="solve_error",
                label="求解异常",
                detail=error_text or "求解过程返回错误状态",
                severity="high",
            )
        )
        score += 50

    # 1. Phase-1 time-budget wrap-up / forced early synthesis
    wrap_up_triggered = bool(diag["wrap_up_triggered"])
    wrapup_reason = str(diag["wrapup_reason"] or "")
    if wrap_up_triggered or wrapup_reason in ("time_budget", "max_tool_rounds"):
        if wrapup_reason == "max_tool_rounds":
            flags.append(
                RiskFlag(
                    code="wrap_up_truncated",
                    label="轮次上限截断",
                    detail="达到工具调用轮次上限，触发提前收尾合成答案",
                    severity="medium",
                )
            )
            score += 25
        else:
            flags.append(
                RiskFlag(
                    code="wrap_up_truncated",
                    label="超时截断",
                    detail="Phase-1 思考时间预算耗尽，触发提前截断并收尾作答",
                    severity="high",
                )
            )
            score += 40

    # 2. Empty or weak KB retrieval
    retrieval_attempted = bool(diag["retrieval_attempted"])
    hit_count = int(diag["retrieval_hit_count"])
    top_score = diag["retrieval_top_score"]
    if retrieval_attempted:
        if hit_count <= 0:
            flags.append(
                RiskFlag(
                    code="retrieval_empty",
                    label="检索为空",
                    detail="知识库检索未命中任何参考片段，答案可能缺少依据",
                    severity="high",
                )
            )
            score += 35
        elif top_score is not None and top_score < weak_retrieval_threshold:
            flags.append(
                RiskFlag(
                    code="retrieval_weak",
                    label="检索相关性弱",
                    detail=(
                        f"知识库最高命中分仅 {top_score:.4f}（低于阈值 "
                        f"{weak_retrieval_threshold:.4f}，共命中 {hit_count} 条）"
                    ),
                    severity="medium",
                )
            )
            score += 20

    # 3. Trailing JSON extraction fallback or empty answer
    extraction_method = str(diag["answer_extraction_method"] or "").strip().lower()
    warning_text = str(diag["warning"] or "").strip()
    empty_answer = extraction_method == "empty" or (
        has_answer_field and not error_text and not answer_text and not pick_text
    )
    if empty_answer:
        detail = "未能从模型输出中提取有效答案，需人工复核"
        if warning_text:
            detail = f"{detail}（{warning_text}）"
        flags.append(
            RiskFlag(
                code="answer_empty",
                label="答案提取为空",
                detail=detail,
                severity="high",
            )
        )
        score += 50
    elif extraction_method == "regex_fallback":
        flags.append(
            RiskFlag(
                code="json_fallback",
                label="JSON解析回退",
                detail="未检测到规范末尾 JSON 块，已回退至正则启发式提取答案",
                severity="medium",
            )
        )
        score += 25

    # Answer consistency warning (e.g., JSON answer disagrees with per-option judgments)
    if warning_text and not empty_answer:
        prose_matches_answer = "正文逐项分析与 answer 一致" in warning_text
        is_conflict = (("不一致" in warning_text) or ("冲突" in warning_text)) and not prose_matches_answer
        flags.append(
            RiskFlag(
                code="answer_warning",
                label="答案校验警告",
                detail=warning_text,
                severity="high" if is_conflict else "medium",
            )
        )
        score += 35 if is_conflict else 20

    # 4. Tool errors or repeated retries
    tool_error_count = int(diag["tool_error_count"])
    tool_retry_count = int(diag["tool_retry_count"])
    retry_limit = max(1, int(tool_retry_threshold))
    if tool_error_count > 0 or tool_retry_count >= retry_limit:
        is_high = (
            tool_error_count >= 2
            or (tool_error_count >= 1 and tool_retry_count >= 1)
            or tool_retry_count >= retry_limit + 1
        )
        sev: RiskSeverity = "high" if is_high else "medium"
        if tool_error_count > 0 and tool_retry_count > 0:
            label = "工具调用报错/重试"
            detail = f"工具调用发生 {tool_error_count} 次错误并重复重试 {tool_retry_count} 次"
        elif tool_error_count > 0:
            label = "工具调用报错"
            detail = f"工具调用发生 {tool_error_count} 次错误"
        else:
            label = "工具重复重试"
            detail = f"工具调用重复重试 {tool_retry_count} 次"
        flags.append(
            RiskFlag(
                code="tool_error_or_retry",
                label=label,
                detail=detail,
                severity=sev,
            )
        )
        score += 35 if is_high else 20

    risk_score = min(100, score)
    needs_review = bool(flags)
    if not flags:
        risk_level: RiskLevel = "none"
    elif any(f.severity == "high" for f in flags) or len(flags) >= 2 or risk_score >= 40:
        risk_level = "high"
    else:
        risk_level = "medium"

    return RiskAssessment(
        needs_review=needs_review,
        risk_level=risk_level,
        risk_score=risk_score,
        flags=flags,
    )
