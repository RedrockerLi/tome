"""Generic exam benchmarking package."""

from .grading import ChoiceExactGrader, Grader, classify_error
from .metrics import compute_summary, render_markdown_report, write_reports
from .runner import run_benchmark
from .schema import format_item_prompt, load_benchmark, validate_item

__all__ = [
    "ChoiceExactGrader",
    "Grader",
    "classify_error",
    "compute_summary",
    "format_item_prompt",
    "load_benchmark",
    "render_markdown_report",
    "run_benchmark",
    "validate_item",
    "write_reports",
]
