"""Concurrent benchmark runner with resume support, retryable errors, and safe metadata."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from tome.agent.solver import TomeSolver
from tome.config import DEFAULT_TOOLS, KBProfile, LLMProfileConfig, normalize_tool_mode
from tome.llm.client import RetryableAPIError
from tome.models import BenchmarkItem, SolveResult

from .grading import ChoiceExactGrader, Grader
from .metrics import write_reports
from .schema import format_item_prompt, load_benchmark

_MAX_RETRY_BACKOFF_SEC = 30.0
_MAX_RETRY_AFTER_SEC = 120.0


def _read_existing_results(path: Path) -> tuple[dict[str, dict[str, Any]], bool]:
    if not path.is_file():
        return {}, False
    done: dict[str, dict[str, Any]] = {}
    had_duplicates = False
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if isinstance(row, dict) and row.get("id"):
            item_id = str(row["id"])
            if item_id in done:
                had_duplicates = True
            done[item_id] = row
    return done, had_duplicates


def _write_results_atomic(path: Path, records: Iterable[dict[str, Any]]) -> None:
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
    os.replace(tmp_path, path)


def _tool_mode(tools_cfg: dict[str, Any], tool_name: str) -> str:
    cfg = tools_cfg.get(tool_name)
    if not isinstance(cfg, dict):
        return "off"
    return normalize_tool_mode(cfg.get("enabled", False))


def _tool_enabled(tools_cfg: dict[str, Any], tool_name: str) -> bool:
    return _tool_mode(tools_cfg, tool_name) != "off"


def _sanitize_meta(
    *,
    kb_profile: KBProfile,
    llm_profile: LLMProfileConfig | None,
    embedding_model: str,
    collections: dict[str, int],
    dataset_path: Path,
    suites: list[str] | None,
    tags: list[str] | None,
    limit: int | None,
    concurrency: int,
    max_retries: int,
    retry_backoff_sec: float,
    tools_cfg: dict[str, Any],
    stream: bool = True,
) -> dict[str, Any]:
    """Build sanitized metadata without ever storing API keys or secrets."""
    return {
        "kb_name": kb_profile.name,
        "domain": kb_profile.domain,
        "dataset": str(dataset_path),
        "llm_profile": llm_profile.name if llm_profile else "",
        "model": llm_profile.model if llm_profile else "",
        "base_url": llm_profile.base_url if llm_profile else "",
        "embedding_model": embedding_model,
        "collections": dict(collections),
        "prefetch_enabled": bool(kb_profile.retrieval.get("prefetch_enabled", True)),
        "python_calc_enabled": _tool_enabled(tools_cfg, "python_calc"),
        "python_calc_mode": _tool_mode(tools_cfg, "python_calc"),
        "python_calc_max_calls": int((tools_cfg.get("python_calc") or {}).get("max_calls", 2)),
        "python_calc_libraries": list((tools_cfg.get("python_calc") or {}).get("libraries", [])),
        "max_tool_rounds": int(kb_profile.agent.get("max_tool_rounds", 4)),
        "time_budget_sec": kb_profile.agent.get("time_budget_sec", 200.0),
        "wrapup_reserve_sec": kb_profile.agent.get("wrapup_reserve_sec", 40.0),
        "suites": list(suites) if suites else [],
        "tags": list(tags) if tags else [],
        "limit": limit,
        "concurrency": concurrency,
        "max_retries": max_retries,
        "retry_backoff_sec": retry_backoff_sec,
        "stream": bool(stream),
    }


def _solve_one_with_meta(
    item: BenchmarkItem,
    solver: TomeSolver,
    grader: Grader,
    stream: bool = True,
) -> tuple[dict[str, Any], float | None]:
    q_text = format_item_prompt(item)
    t0 = time.monotonic()
    result: SolveResult | None = None
    error = ""
    error_exc: BaseException | None = None
    retry_after: float | None = None

    try:
        result = solver.solve(q_text, stream=stream)
    except Exception as exc:  # noqa: BLE001
        error_exc = exc
        if isinstance(exc, RetryableAPIError):
            retry_after = exc.retry_after
        err_text = " ".join(str(exc).split())[:300]
        error = f"{type(exc).__name__}: {err_text}"

    elapsed = round(result.elapsed_sec if result else (time.monotonic() - t0), 3)
    graded = grader.grade(item, result, error=error, error_exc=error_exc)

    rec = {
        "id": item.id,
        "suite": item.suite,
        "kind": item.kind,
        "tags": list(item.tags),
        "status": result.status if result else "error",
        "pick": result.pick if result else "",
        "warning": result.warning if result else "",
        "answer_preview": (result.answer[:300] if result else ""),
        "tool_rounds": result.tool_rounds if result else 0,
        "tool_calls": [tc.to_dict() for tc in result.tool_calls] if result else [],
        "prefetch_sources": result.prefetch_sources if result else [],
        "tool_sources": result.tool_sources if result else [],
        "usage": result.usage.to_dict() if result else {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "elapsed_sec": elapsed,
        "wrapup_reason": result.wrapup_reason if result else "",
        "python_calc_exposed": bool(result.python_calc_exposed) if result else False,
        "error": error,
        "attempts": 1,
        **graded,
    }
    return rec, retry_after


def _solve_one(
    item: BenchmarkItem,
    solver: TomeSolver,
    grader: Grader,
    stream: bool = True,
) -> dict[str, Any]:
    rec, _ = _solve_one_with_meta(item, solver, grader, stream=stream)
    return rec


def _solve_with_retry(
    item: BenchmarkItem,
    solver: TomeSolver,
    grader: Grader,
    max_retries: int,
    log: Callable[[str], None],
    retry_backoff_sec: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    stream: bool = True,
) -> dict[str, Any]:
    rec, retry_after = _solve_one_with_meta(item, solver, grader, stream=stream)
    attempts = 1
    base_backoff = max(0.0, float(retry_backoff_sec))
    for idx in range(1, max_retries + 1):
        if rec.get("error_type") != "retryable_error":
            break
        delay = min(_MAX_RETRY_BACKOFF_SEC, base_backoff * (2 ** (idx - 1))) if base_backoff > 0 else 0.0
        if retry_after is not None:
            delay = max(delay, min(_MAX_RETRY_AFTER_SEC, max(0.0, retry_after)))
        if delay > 0:
            log(f"  [retry {idx}/{max_retries}] {item.id} | wait {round(delay, 1):g}s | {rec.get('error')}")
            sleep_fn(delay)
        else:
            log(f"  [retry {idx}/{max_retries}] {item.id}: {rec.get('error')}")
        rec, retry_after = _solve_one_with_meta(item, solver, grader, stream=stream)
        attempts += 1
        rec["attempts"] = attempts
    return rec


def _format_status(rec: dict[str, Any]) -> str:
    if rec.get("correct"):
        return "right"
    error_type = str(rec.get("error_type") or "")
    if error_type == "wrong_choice":
        return "wrong"
    return error_type or "error"


def _format_progress_line(
    done_count: int,
    total_pending: int,
    item_id: str,
    rec: dict[str, Any],
) -> str:
    mark = _format_status(rec)
    pred = rec.get("pred") or "-"
    gold = rec.get("gold") or "-"
    return f"  [{done_count}/{total_pending}] {item_id} | {mark} | pred={pred} gold={gold} | {rec['elapsed_sec']}s"


def run_benchmark(
    *,
    kb_profile: KBProfile,
    dataset_path: Path,
    runs_dir: Path,
    solver: TomeSolver | None = None,
    llm_profile: LLMProfileConfig | None = None,
    embedding_model: str = "",
    collections: dict[str, int] | None = None,
    suites: list[str] | None = None,
    tags: list[str] | None = None,
    limit: int | None = None,
    concurrency: int = 4,
    max_retries: int = 2,
    retry_backoff_sec: float = 2.0,
    resume_dir: Path | None = None,
    dry_run: bool = False,
    tools_cfg: dict[str, Any] | None = None,
    grader: Grader | None = None,
    log_fn: Callable[[str], None] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    stream: bool = True,
) -> dict[str, Any]:
    log = log_fn or (lambda msg: print(msg, flush=True))
    eff_sleep = sleep_fn or time.sleep
    eff_tools = tools_cfg if tools_cfg is not None else kb_profile.tools
    items = load_benchmark(dataset_path, suites=suites, tags=tags, limit=limit)
    meta = _sanitize_meta(
        kb_profile=kb_profile,
        llm_profile=llm_profile,
        embedding_model=embedding_model,
        collections=collections or {},
        dataset_path=dataset_path,
        suites=suites,
        tags=tags,
        limit=limit,
        concurrency=max(1, int(concurrency)),
        max_retries=max(0, int(max_retries)),
        retry_backoff_sec=max(0.0, float(retry_backoff_sec)),
        tools_cfg=eff_tools,
        stream=bool(stream),
    )

    if dry_run:
        suite_counts: dict[str, int] = {}
        for it in items:
            suite_counts[it.suite] = suite_counts.get(it.suite, 0) + 1
        log("=== Benchmark Dry Run ===")
        log(f"KB              : {meta['kb_name']} ({meta['domain']})")
        log(f"Collections     : {meta['collections']}")
        log(f"Embedding Model : {meta['embedding_model'] or '(none)'}")
        log(f"LLM Profile     : {meta['llm_profile'] or '(none)'} / model={meta['model'] or '(none)'}")
        log(f"API Key Present : {bool(llm_profile and llm_profile.api_key)}")
        log(
            f"Tools           : search_knowledge={_tool_enabled(eff_tools, 'search_knowledge')}, "
            f"python_calc={_tool_mode(eff_tools, 'python_calc')} (max_calls={meta['python_calc_max_calls']})"
        )
        log(f"Dataset         : {dataset_path}")
        log(f"Items Loaded    : {len(items)} | Suites: {suite_counts}")
        return {"dry_run": True, "item_count": len(items), "suites": suite_counts, "meta": meta}

    if solver is None:
        raise ValueError("TomeSolver is required when dry_run=False.")

    eff_grader = grader or ChoiceExactGrader()
    if resume_dir is not None:
        run_dir = Path(resume_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(runs_dir) / f"{kb_profile.name}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.jsonl"
    (run_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    existing: dict[str, dict[str, Any]] = {}
    had_duplicates = False
    if resume_dir is not None:
        existing, had_duplicates = _read_existing_results(results_path)

    completed_existing = {
        item_id: rec
        for item_id, rec in existing.items()
        if rec.get("error_type") != "retryable_error"
    }
    retryable_existing = {
        item_id: rec
        for item_id, rec in existing.items()
        if rec.get("error_type") == "retryable_error"
    }
    pending = [it for it in items if it.id not in completed_existing]
    retry_ids = {it.id for it in pending if it.id in retryable_existing}
    retained_records = {
        item_id: rec
        for item_id, rec in existing.items()
        if item_id not in retry_ids
    }
    if resume_dir is not None and (retry_ids or had_duplicates):
        _write_results_atomic(results_path, retained_records.values())

    if existing:
        if retry_ids:
            log(
                f"[bench] Resuming in {run_dir} | {len(completed_existing)} done | "
                f"{len(pending)} pending | {len(retry_ids)} retryable | concurrency={meta['concurrency']}"
            )
        else:
            log(
                f"[bench] Resuming in {run_dir} | {len(completed_existing)} done | "
                f"{len(pending)} pending | concurrency={meta['concurrency']}"
            )
    else:
        log(f"[bench] Starting run in {run_dir} | {len(pending)} items | concurrency={meta['concurrency']}")

    write_lock = threading.Lock()
    records_by_id: dict[str, dict[str, Any]] = dict(retained_records)

    def _record(rec: dict[str, Any]) -> None:
        with write_lock:
            records_by_id[rec["id"]] = rec
            with results_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    done_count = 0
    total_pending = len(pending)
    if meta["concurrency"] <= 1 or total_pending <= 1:
        for it in pending:
            rec = _solve_with_retry(
                it,
                solver,
                eff_grader,
                meta["max_retries"],
                log,
                retry_backoff_sec=meta["retry_backoff_sec"],
                sleep_fn=eff_sleep,
                stream=meta["stream"],
            )
            _record(rec)
            done_count += 1
            log(_format_progress_line(done_count, total_pending, it.id, rec))
    else:
        with ThreadPoolExecutor(max_workers=meta["concurrency"]) as pool:
            futs = {
                pool.submit(
                    _solve_with_retry,
                    it,
                    solver,
                    eff_grader,
                    meta["max_retries"],
                    log,
                    meta["retry_backoff_sec"],
                    eff_sleep,
                    meta["stream"],
                ): it
                for it in pending
            }
            for fut in as_completed(futs):
                it = futs[fut]
                rec = fut.result()
                _record(rec)
                done_count += 1
                log(_format_progress_line(done_count, total_pending, it.id, rec))

    ordered_records = [records_by_id[it.id] for it in items if it.id in records_by_id]
    summary = write_reports(run_dir, ordered_records, meta)
    ov = summary["overall"]
    log(
        f"[bench] Finished: {ov['correct']}/{ov['total']} | {ov['accuracy'] * 100:.2f}% | "
        f"Report: {run_dir / 'report.md'}"
    )
    return {"run_dir": str(run_dir), "summary": summary}
