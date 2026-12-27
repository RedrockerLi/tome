"""Tests for generic benchmark schema, concurrency, retries, resume, and reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tome.benchmark import load_benchmark, run_benchmark
from tome.config import LLMProfileConfig, init_kb, load_global_config
from tome.llm.client import RetryableAPIError
from tome.models import ChatUsage, SolveResult


class MockSolver:
    def __init__(self, behaviors: dict[str, list[Any]]) -> None:
        self.behaviors = behaviors
        self.call_counts: dict[str, int] = {}

    def solve(self, question_text: str, stream: bool = False, on_event=None) -> SolveResult:
        # Identify item by stem token Q1/Q2/Q3.
        key = next(k for k in self.behaviors if k in question_text)
        idx = self.call_counts.get(key, 0)
        self.call_counts[key] = idx + 1
        action = self.behaviors[key][min(idx, len(self.behaviors[key]) - 1)]
        if isinstance(action, Exception):
            raise action
        return action


def _write_dataset(path: Path) -> None:
    rows = [
        {"id": "i1", "suite": "s1", "question": "Q1 value?", "options": ["one", "two"], "answer": "A", "points": 2, "tags": ["t1"]},
        {"id": "i2", "suite": "s1", "question": "Q2 value?", "options": ["red", "blue"], "answer": "B", "points": 1, "tags": ["t1", "t2"]},
        {"id": "i3", "suite": "s2", "question": "Q3 value?", "options": ["x", "y", "z"], "answer": "AC", "points": 2, "tags": ["t2"]},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_schema_validation_and_filtering(tmp_path: Path) -> None:
    ds = tmp_path / "bench.jsonl"
    _write_dataset(ds)
    assert len(load_benchmark(ds)) == 3
    assert len(load_benchmark(ds, suites=["s2"])) == 1
    assert len(load_benchmark(ds, tags=["t1"])) == 2
    assert len(load_benchmark(ds, limit=1)) == 1

    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "b1", "question": "q", "options": ["only one"], "answer": "A"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_benchmark(bad)


def test_benchmark_retry_resume_and_sanitized_meta(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(
        "default_llm: p\n"
        "llm_profiles:\n"
        "  p:\n"
        "    base_url: https://example.com/v1\n"
        "    model: m1\n"
        "runtime:\n"
        "  kb_root: kb\n"
        "  runs_dir: runs\n",
        encoding="utf-8",
    )
    gcfg = load_global_config(root=tmp_path)
    profile = init_kb("demo_kb", domain="Demo", global_cfg=gcfg)
    ds = tmp_path / "bench.jsonl"
    _write_dataset(ds)

    llm_prof = LLMProfileConfig(
        name="p", base_url="https://example.com/v1", model="m1", api_key="SUPER-SECRET-KEY"
    )
    solver = MockSolver(
        {
            "Q1": [SolveResult(status="done", answer="ok", pick="A", usage=ChatUsage(10, 5, 15))],
            "Q2": [
                RetryableAPIError("HTTP 429: rate limit", status_code=429),
                SolveResult(status="done", answer="ok", pick="B", usage=ChatUsage(8, 4, 12)),
            ],
            "Q3": [SolveResult(status="done", answer="wrong", pick="A", usage=ChatUsage(9, 3, 12))],
        }
    )

    out = run_benchmark(
        kb_profile=profile,
        dataset_path=ds,
        runs_dir=gcfg.runs_dir,
        solver=solver,  # type: ignore[arg-type]
        llm_profile=llm_prof,
        embedding_model="mock:v1",
        collections={"notes": 10},
        concurrency=2,
        max_retries=2,
        log_fn=lambda _: None,
    )
    run_dir = Path(out["run_dir"])
    summary = out["summary"]
    assert summary["overall"]["total"] == 3
    assert summary["overall"]["correct"] == 2
    assert summary["overall"]["score"] == 3.0
    assert summary["overall"]["max_score"] == 5.0
    assert summary["errors"] == {"wrong_choice": 1}
    assert solver.call_counts["Q2"] == 2

    # Ensure API key never appears in saved metadata or report.
    meta_text = (run_dir / "meta.json").read_text(encoding="utf-8")
    report_text = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "SUPER-SECRET-KEY" not in meta_text
    assert "SUPER-SECRET-KEY" not in report_text

    # Resume should skip already-recorded items.
    before_q1 = solver.call_counts["Q1"]
    run_benchmark(
        kb_profile=profile,
        dataset_path=ds,
        runs_dir=gcfg.runs_dir,
        solver=solver,  # type: ignore[arg-type]
        llm_profile=llm_prof,
        resume_dir=run_dir,
        log_fn=lambda _: None,
    )
    assert solver.call_counts["Q1"] == before_q1


def test_benchmark_log_format(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(
        "default_llm: p\n"
        "llm_profiles:\n"
        "  p:\n"
        "    base_url: https://example.com/v1\n"
        "    model: m1\n"
        "runtime:\n"
        "  kb_root: kb\n"
        "  runs_dir: runs\n",
        encoding="utf-8",
    )
    gcfg = load_global_config(root=tmp_path)
    profile = init_kb("demo_kb", domain="Demo", global_cfg=gcfg)
    ds = tmp_path / "bench.jsonl"
    _write_dataset(ds)

    llm_prof = LLMProfileConfig(
        name="p", base_url="https://example.com/v1", model="m1", api_key="KEY"
    )
    solver = MockSolver(
        {
            "Q1": [SolveResult(status="done", answer="ok", pick="A", elapsed_sec=1.25)],
            "Q2": [SolveResult(status="done", answer="wrong", pick="A", elapsed_sec=2.5)],
            "Q3": [SolveResult(status="done", answer="no pick", pick="", elapsed_sec=3.0)],
        }
    )

    logs: list[str] = []
    out = run_benchmark(
        kb_profile=profile,
        dataset_path=ds,
        runs_dir=gcfg.runs_dir,
        solver=solver,  # type: ignore[arg-type]
        llm_profile=llm_prof,
        concurrency=1,
        log_fn=logs.append,
    )
    run_dir = Path(out["run_dir"])

    assert logs[0] == f"[bench] Starting run in {run_dir} | 3 items | concurrency=1"
    assert logs[1] == "  [1/3] i1 | right | pred=A gold=A | 1.25s"
    assert logs[2] == "  [2/3] i2 | wrong | pred=A gold=B | 2.5s"
    assert logs[3] == "  [3/3] i3 | unparsed_pick | pred=- gold=AC | 3.0s"
    assert logs[4] == f"[bench] Finished: 1/3 | 33.33% | Report: {run_dir / 'report.md'}"
    for line in logs:
        assert "OK" not in line
        assert "(" not in line
        assert ")" not in line

    resume_logs: list[str] = []
    run_benchmark(
        kb_profile=profile,
        dataset_path=ds,
        runs_dir=gcfg.runs_dir,
        solver=solver,  # type: ignore[arg-type]
        llm_profile=llm_prof,
        concurrency=1,
        resume_dir=run_dir,
        log_fn=resume_logs.append,
    )
    assert resume_logs[0] == f"[bench] Resuming in {run_dir} | 3 done | 0 pending | concurrency=1"
    assert resume_logs[1] == f"[bench] Finished: 1/3 | 33.33% | Report: {run_dir / 'report.md'}"
    for line in resume_logs:
        assert "(" not in line
        assert ")" not in line
