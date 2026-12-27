"""Extensible benchmark grading protocol and deterministic choice exact-set grader."""

from __future__ import annotations

from typing import Any, Protocol

from tome.llm.client import RetryableAPIError
from tome.models import BenchmarkItem, SolveResult
from tome.question import canonical_letters

_RETRYABLE_PREFIXES = frozenset(
    {
        "RetryableAPIError",
        "TimeoutError",
        "ConnectionError",
        "BrokenPipeError",
        "ConnectionResetError",
        "ConnectionRefusedError",
        "ConnectionAbortedError",
        "HTTPException",
        "RemoteDisconnected",
        "IncompleteRead",
        "OSError",
    }
)


def classify_error(exc: BaseException | None, error_text: str = "") -> str:
    if exc is not None:
        if isinstance(exc, (RetryableAPIError, TimeoutError, ConnectionError)):
            return "retryable_error"
        if isinstance(exc, OSError) and not isinstance(
            exc, (FileNotFoundError, IsADirectoryError, NotADirectoryError, PermissionError)
        ):
            return "retryable_error"
        return "non_retryable_error"
    if error_text:
        prefix = error_text.split(":", 1)[0].strip()
        return "retryable_error" if prefix in _RETRYABLE_PREFIXES else "non_retryable_error"
    return "non_retryable_error"


class Grader(Protocol):
    def grade(
        self,
        item: BenchmarkItem,
        result: SolveResult | None,
        *,
        error: str = "",
        error_exc: BaseException | None = None,
    ) -> dict[str, Any]: ...


class ChoiceExactGrader:
    """Deterministic exact-set grader for single/multi/indeterminate choice items."""

    def grade(
        self,
        item: BenchmarkItem,
        result: SolveResult | None,
        *,
        error: str = "",
        error_exc: BaseException | None = None,
    ) -> dict[str, Any]:
        gold = canonical_letters(item.answer) if item.kind == "choice" else item.answer.strip()
        max_score = float(item.points)

        if error or result is None or result.status != "done":
            return {
                "gold": gold,
                "pred": "",
                "correct": False,
                "score": 0.0,
                "max_score": max_score,
                "error_type": classify_error(error_exc, error),
                "grade_method": "deterministic",
            }

        if item.kind != "choice":
            return {
                "gold": gold,
                "pred": result.answer.strip(),
                "correct": False,
                "score": 0.0,
                "max_score": max_score,
                "error_type": "needs_manual_grade",
                "grade_method": "ungraded_open",
            }

        pred = canonical_letters(result.pick)
        correct = bool(pred) and pred == gold
        if correct:
            error_type = ""
        elif not pred:
            error_type = "unparsed_pick"
        else:
            error_type = "wrong_choice"

        return {
            "gold": gold,
            "pred": pred,
            "correct": correct,
            "score": max_score if correct else 0.0,
            "max_score": max_score,
            "error_type": error_type,
            "grade_method": "deterministic",
        }
