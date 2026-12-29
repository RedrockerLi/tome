"""Tests for generic benchmark schema, concurrency, retries, resume, and reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tome.benchmark import load_benchmark, run_benchmark
from tome.config import LLMProfileConfig, init_kb, load_global_config
from tome.llm.client import NonRetryableAPIError, RetryableAPIError
from tome.models import ChatUsage, SolveResult, ToolTraceEntry


class MockSolver:
    def __init__(self, behaviors: dict[str, list[Any]]) -> None:
        self.behaviors = behaviors
        self.call_counts: dict[str, int] = {}
        self.stream_calls: list[bool] = []

    def solve(self, question_text: str, stream: bool = True, on_event=None) -> SolveResult:
        self.stream_calls.append(stream)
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
        "models:\n"
        "  solver_text: p\n"
        "  vision: ''\n"
        "  embedding: emb\n"
        "  profiles:\n"
        "    p:\n"
        "      kind: chat\n"
        "      base_url: https://example.com/v1\n"
        "      model: m1\n"
        "    emb:\n"
        "      kind: embedding\n"
        "      base_url: http://127.0.0.1:3034/v1\n"
        "      model: mock:v1\n"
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
        retry_backoff_sec=0.0,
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
        "models:\n"
        "  solver_text: p\n"
        "  vision: ''\n"
        "  embedding: emb\n"
        "  profiles:\n"
        "    p:\n"
        "      kind: chat\n"
        "      base_url: https://example.com/v1\n"
        "      model: m1\n"
        "    emb:\n"
        "      kind: embedding\n"
        "      base_url: http://127.0.0.1:3034/v1\n"
        "      model: mock:v1\n"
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


def _setup_kb_and_dataset(tmp_path: Path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.yaml").write_text(
        "models:\n"
        "  solver_text: p\n"
        "  vision: ''\n"
        "  embedding: emb\n"
        "  profiles:\n"
        "    p:\n"
        "      kind: chat\n"
        "      base_url: https://example.com/v1\n"
        "      model: m1\n"
        "    emb:\n"
        "      kind: embedding\n"
        "      base_url: http://127.0.0.1:3034/v1\n"
        "      model: mock:v1\n"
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
    return gcfg, profile, ds, llm_prof


def test_benchmark_resume_retries_retryable_errors_and_overwrites_jsonl(tmp_path: Path) -> None:
    gcfg, profile, ds, llm_prof = _setup_kb_and_dataset(tmp_path)

    solver1 = MockSolver(
        {
            "Q1": [SolveResult(status="done", answer="ok", pick="A", elapsed_sec=1.0)],
            "Q2": [RetryableAPIError("HTTP 503: busy", status_code=503)],
            "Q3": [NonRetryableAPIError("HTTP 400: bad request", status_code=400)],
        }
    )
    out1 = run_benchmark(
        kb_profile=profile,
        dataset_path=ds,
        runs_dir=gcfg.runs_dir,
        solver=solver1,  # type: ignore[arg-type]
        llm_profile=llm_prof,
        concurrency=1,
        max_retries=1,
        retry_backoff_sec=0.0,
        log_fn=lambda _: None,
    )
    run_dir = Path(out1["run_dir"])
    results_path = run_dir / "results.jsonl"
    rows1 = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows1) == 3
    by_id1 = {r["id"]: r for r in rows1}
    assert by_id1["i1"]["correct"] is True
    assert by_id1["i2"]["error_type"] == "retryable_error"
    assert by_id1["i3"]["error_type"] == "non_retryable_error"

    solver2 = MockSolver(
        {
            "Q1": [SolveResult(status="done", answer="should not run", pick="A")],
            "Q2": [SolveResult(status="done", answer="ok", pick="B", elapsed_sec=2.0)],
            "Q3": [SolveResult(status="done", answer="should not run", pick="AC")],
        }
    )
    resume_logs: list[str] = []
    out2 = run_benchmark(
        kb_profile=profile,
        dataset_path=ds,
        runs_dir=gcfg.runs_dir,
        solver=solver2,  # type: ignore[arg-type]
        llm_profile=llm_prof,
        concurrency=1,
        max_retries=1,
        retry_backoff_sec=0.0,
        resume_dir=run_dir,
        log_fn=resume_logs.append,
    )

    assert resume_logs[0] == f"[bench] Resuming in {run_dir} | 2 done | 1 pending | 1 retryable | concurrency=1"
    for line in resume_logs:
        assert "(" not in line
        assert ")" not in line

    assert solver2.call_counts == {"Q2": 1}

    rows2 = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows2) == 3
    by_id2 = {r["id"]: r for r in rows2}
    assert by_id2["i1"]["correct"] is True
    assert by_id2["i2"]["correct"] is True
    assert by_id2["i2"]["error_type"] == ""
    assert by_id2["i3"]["error_type"] == "non_retryable_error"

    summary = out2["summary"]
    assert summary["overall"]["correct"] == 2
    assert summary["errors"] == {"non_retryable_error": 1}


def test_benchmark_resume_all_retryable_and_filtered_preservation(tmp_path: Path) -> None:
    # Case A: All 3 items initially fail with retryable_error.
    dir_a = tmp_path / "case_a"
    gcfg_a, profile_a, ds_a, llm_prof_a = _setup_kb_and_dataset(dir_a)

    solver_fail = MockSolver(
        {
            "Q1": [RetryableAPIError("HTTP 503: busy", status_code=503)],
            "Q2": [RetryableAPIError("HTTP 503: busy", status_code=503)],
            "Q3": [RetryableAPIError("HTTP 503: busy", status_code=503)],
        }
    )
    out_a1 = run_benchmark(
        kb_profile=profile_a,
        dataset_path=ds_a,
        runs_dir=gcfg_a.runs_dir,
        solver=solver_fail,  # type: ignore[arg-type]
        llm_profile=llm_prof_a,
        concurrency=1,
        max_retries=0,
        retry_backoff_sec=0.0,
        log_fn=lambda _: None,
    )
    run_dir_a = Path(out_a1["run_dir"])

    solver_ok = MockSolver(
        {
            "Q1": [SolveResult(status="done", answer="ok", pick="A")],
            "Q2": [SolveResult(status="done", answer="ok", pick="B")],
            "Q3": [SolveResult(status="done", answer="ok", pick="AC")],
        }
    )
    logs_a: list[str] = []
    run_benchmark(
        kb_profile=profile_a,
        dataset_path=ds_a,
        runs_dir=gcfg_a.runs_dir,
        solver=solver_ok,  # type: ignore[arg-type]
        llm_profile=llm_prof_a,
        concurrency=1,
        max_retries=0,
        retry_backoff_sec=0.0,
        resume_dir=run_dir_a,
        log_fn=logs_a.append,
    )
    assert logs_a[0] == f"[bench] Resuming in {run_dir_a} | 0 done | 3 pending | 3 retryable | concurrency=1"
    rows_a = [
        json.loads(line)
        for line in (run_dir_a / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows_a) == 3
    assert all(r["correct"] is True for r in rows_a)

    # Case B: Resuming with suite filter retries only in-filter retryable rows and preserves others.
    dir_b = tmp_path / "case_b"
    gcfg_b, profile_b, ds_b, llm_prof_b = _setup_kb_and_dataset(dir_b)

    solver_b1 = MockSolver(
        {
            "Q1": [SolveResult(status="done", answer="ok", pick="A")],
            "Q2": [RetryableAPIError("HTTP 503: busy", status_code=503)],
            "Q3": [RetryableAPIError("HTTP 503: busy", status_code=503)],
        }
    )
    out_b1 = run_benchmark(
        kb_profile=profile_b,
        dataset_path=ds_b,
        runs_dir=gcfg_b.runs_dir,
        solver=solver_b1,  # type: ignore[arg-type]
        llm_profile=llm_prof_b,
        concurrency=1,
        max_retries=0,
        retry_backoff_sec=0.0,
        log_fn=lambda _: None,
    )
    run_dir_b = Path(out_b1["run_dir"])

    solver_b2 = MockSolver(
        {
            "Q1": [SolveResult(status="done", answer="skip", pick="A")],
            "Q2": [SolveResult(status="done", answer="ok", pick="B")],
            "Q3": [SolveResult(status="done", answer="skip", pick="AC")],
        }
    )
    run_benchmark(
        kb_profile=profile_b,
        dataset_path=ds_b,
        runs_dir=gcfg_b.runs_dir,
        solver=solver_b2,  # type: ignore[arg-type]
        llm_profile=llm_prof_b,
        suites=["s1"],
        concurrency=1,
        max_retries=0,
        retry_backoff_sec=0.0,
        resume_dir=run_dir_b,
        log_fn=lambda _: None,
    )
    assert solver_b2.call_counts == {"Q2": 1}
    rows_b = [
        json.loads(line)
        for line in (run_dir_b / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows_b) == 3
    by_id_b = {r["id"]: r for r in rows_b}
    assert by_id_b["i1"]["correct"] is True
    assert by_id_b["i2"]["correct"] is True
    assert by_id_b["i3"]["error_type"] == "retryable_error"


def test_benchmark_retry_exponential_backoff(tmp_path: Path) -> None:
    dir_a = tmp_path / "backoff_a"
    gcfg_a, profile_a, ds_a, llm_prof_a = _setup_kb_and_dataset(dir_a)

    sleeps: list[float] = []
    logs: list[str] = []
    solver = MockSolver(
        {
            "Q1": [
                RetryableAPIError("HTTP 503: busy", status_code=503),
                RetryableAPIError("HTTP 503: busy", status_code=503),
                RetryableAPIError("HTTP 503: busy", status_code=503),
                SolveResult(status="done", answer="ok", pick="A"),
            ],
        }
    )
    out = run_benchmark(
        kb_profile=profile_a,
        dataset_path=ds_a,
        runs_dir=gcfg_a.runs_dir,
        solver=solver,  # type: ignore[arg-type]
        llm_profile=llm_prof_a,
        limit=1,
        concurrency=1,
        max_retries=3,
        retry_backoff_sec=2.0,
        log_fn=logs.append,
        sleep_fn=sleeps.append,
    )
    assert sleeps == [2.0, 4.0, 8.0]
    row = json.loads((Path(out["run_dir"]) / "results.jsonl").read_text(encoding="utf-8").strip())
    assert row["attempts"] == 4
    retry_logs = [line for line in logs if "[retry " in line]
    assert len(retry_logs) == 3
    assert "wait 2s" in retry_logs[0]
    assert "wait 4s" in retry_logs[1]
    assert "wait 8s" in retry_logs[2]
    for line in logs:
        assert "(" not in line
        assert ")" not in line

    # Verify cap at 30.0s.
    dir_b = tmp_path / "backoff_b"
    gcfg_b, profile_b, ds_b, llm_prof_b = _setup_kb_and_dataset(dir_b)
    sleeps_cap: list[float] = []
    solver_cap = MockSolver(
        {
            "Q1": [RetryableAPIError("HTTP 503: busy", status_code=503)],
        }
    )
    run_benchmark(
        kb_profile=profile_b,
        dataset_path=ds_b,
        runs_dir=gcfg_b.runs_dir,
        solver=solver_cap,  # type: ignore[arg-type]
        llm_profile=llm_prof_b,
        limit=1,
        concurrency=1,
        max_retries=2,
        retry_backoff_sec=20.0,
        log_fn=lambda _: None,
        sleep_fn=sleeps_cap.append,
    )
    assert sleeps_cap == [20.0, 30.0]


def test_benchmark_stream_default_and_opt_out(tmp_path: Path) -> None:
    dir_default = tmp_path / "stream_default"
    gcfg_d, profile_d, ds_d, llm_prof_d = _setup_kb_and_dataset(dir_default)
    solver_d = MockSolver(
        {"Q1": [SolveResult(status="done", answer="ok", pick="A", usage=ChatUsage(1, 1, 2))]}
    )
    out_d = run_benchmark(
        kb_profile=profile_d,
        dataset_path=ds_d,
        runs_dir=gcfg_d.runs_dir,
        solver=solver_d,  # type: ignore[arg-type]
        llm_profile=llm_prof_d,
        limit=1,
        concurrency=1,
        log_fn=lambda _: None,
    )
    assert solver_d.stream_calls == [True]
    meta_d = json.loads((Path(out_d["run_dir"]) / "meta.json").read_text(encoding="utf-8"))
    assert meta_d["stream"] is True

    dir_off = tmp_path / "stream_off"
    gcfg_o, profile_o, ds_o, llm_prof_o = _setup_kb_and_dataset(dir_off)
    solver_o = MockSolver(
        {"Q1": [SolveResult(status="done", answer="ok", pick="A", usage=ChatUsage(1, 1, 2))]}
    )
    out_o = run_benchmark(
        kb_profile=profile_o,
        dataset_path=ds_o,
        runs_dir=gcfg_o.runs_dir,
        solver=solver_o,  # type: ignore[arg-type]
        llm_profile=llm_prof_o,
        limit=1,
        concurrency=1,
        stream=False,
        log_fn=lambda _: None,
    )
    assert solver_o.stream_calls == [False]
    meta_o = json.loads((Path(out_o["run_dir"]) / "meta.json").read_text(encoding="utf-8"))
    assert meta_o["stream"] is False


def test_benchmark_honors_retry_after_and_collapses_error_newlines(tmp_path: Path) -> None:
    gcfg, profile, ds, llm_prof = _setup_kb_and_dataset(tmp_path)
    sleeps: list[float] = []
    logs: list[str] = []
    solver = MockSolver(
        {
            "Q1": [
                RetryableAPIError(
                    "HTTP 503: line1\nline2\n\nline3",
                    status_code=503,
                    retry_after=15.0,
                ),
                SolveResult(status="done", answer="ok", pick="A"),
            ],
        }
    )
    out = run_benchmark(
        kb_profile=profile,
        dataset_path=ds,
        runs_dir=gcfg.runs_dir,
        solver=solver,  # type: ignore[arg-type]
        llm_profile=llm_prof,
        limit=1,
        concurrency=1,
        max_retries=1,
        retry_backoff_sec=2.0,
        log_fn=logs.append,
        sleep_fn=sleeps.append,
    )
    assert sleeps == [15.0]
    retry_logs = [line for line in logs if "[retry " in line]
    assert len(retry_logs) == 1
    assert "wait 15s" in retry_logs[0]
    assert "\n" not in retry_logs[0]
    assert "line1 line2 line3" in retry_logs[0]
    for line in logs:
        assert "(" not in line
        assert ")" not in line
    row = json.loads((Path(out["run_dir"]) / "results.jsonl").read_text(encoding="utf-8").strip())
    assert row["correct"] is True
    assert row["attempts"] == 2


def test_benchmark_records_budget_meta_and_wrapup_summary(tmp_path: Path) -> None:
    gcfg, profile, ds, llm_prof = _setup_kb_and_dataset(tmp_path)
    solver = MockSolver(
        {
            "Q1": [
                SolveResult(
                    status="done",
                    answer="ok",
                    pick="A",
                    elapsed_sec=185.0,
                    wrapup_reason="time_budget",
                )
            ],
            "Q2": [SolveResult(status="done", answer="ok", pick="B", elapsed_sec=12.0)],
            "Q3": [SolveResult(status="done", answer="ok", pick="AC", elapsed_sec=20.0)],
        }
    )
    out = run_benchmark(
        kb_profile=profile,
        dataset_path=ds,
        runs_dir=gcfg.runs_dir,
        solver=solver,  # type: ignore[arg-type]
        llm_profile=llm_prof,
        concurrency=1,
        log_fn=lambda _: None,
    )
    run_dir = Path(out["run_dir"])
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["time_budget_sec"] == 200.0
    assert meta["wrapup_reserve_sec"] == 40.0

    rows = [
        json.loads(line)
        for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {r["id"]: r for r in rows}
    assert by_id["i1"]["wrapup_reason"] == "time_budget"
    assert by_id["i2"]["wrapup_reason"] == ""

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["latency"]["budget_wrapup_count"] == 1
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "budget_wrapups 1" in report


def test_benchmark_records_calculator_mode_exposure_and_by_tool_table(tmp_path: Path) -> None:
    gcfg, profile, ds, llm_prof = _setup_kb_and_dataset(tmp_path)
    tools_cfg = {
        "search_knowledge": {"enabled": True, "default_top_k": 5, "max_top_k": 12},
        "calculator": {"enabled": "auto", "max_calls": 2, "max_steps": 24},
    }
    solver = MockSolver(
        {
            "Q1": [
                SolveResult(
                    status="done",
                    answer="ok",
                    pick="A",
                    calculator_exposed=True,
                    tool_rounds=1,
                    tool_calls=[ToolTraceEntry(1, "c1", "calculate", '{"steps":["1+1"]}', '{"result":2}', True)],
                )
            ],
            "Q2": [
                SolveResult(
                    status="done",
                    answer="ok",
                    pick="B",
                    calculator_exposed=False,
                    tool_rounds=1,
                    tool_calls=[ToolTraceEntry(1, "s1", "search_knowledge", '{"query":"q"}', '{}', True)],
                )
            ],
            "Q3": [SolveResult(status="done", answer="ok", pick="AC", calculator_exposed=True)],
        }
    )
    out = run_benchmark(
        kb_profile=profile,
        dataset_path=ds,
        runs_dir=gcfg.runs_dir,
        solver=solver,  # type: ignore[arg-type]
        llm_profile=llm_prof,
        tools_cfg=tools_cfg,
        concurrency=1,
        log_fn=lambda _: None,
    )
    run_dir = Path(out["run_dir"])
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["calculator_enabled"] is True
    assert meta["calculator_mode"] == "auto"
    assert meta["calculator_max_calls"] == 2

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["tools"]["calculator_exposed_items"] == 2
    assert summary["tools"]["by_tool"] == {"calculate": 1, "search_knowledge": 1}
    assert summary["tools"]["by_tool_items"] == {"calculate": 1, "search_knowledge": 1}

    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "Calculator: `auto` (max_calls=2)" in report
    assert "calculator_exposed 2/3" in report
    assert "## By Tool" in report
    assert "| calculate | 1 | 1 | 33.3% |" in report
