"""Concurrent benchmark runner with resume support, retryable errors, and safe metadata."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from tome.agent.solver import TomeSolver
from tome.config import DEFAULT_TOOLS, KBProfile, LLMProfileConfig
from tome.models import BenchmarkItem, SolveResult

from .grading import ChoiceExactGrader, Grader
from .metrics import write_reports
from .schema import format_item_prompt, load_benchmark


def _read_existing_results(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    done: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if isinstance(row, dict) and row.get("id"):
            done[str(row["id"])] = row
    return done


def _tool_enabled(tools_cfg: dict[str, Any], tool_name: str) -> bool:
    cfg = tools_cfg.get(tool_name)
    if not isinstance(cfg, dict):
        return False
    return bool(cfg.get("enabled", False))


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
    tools_cfg: dict[str, Any],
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
        "calculator_enabled": _tool_enabled(tools_cfg, "calculator"),
        "max_tool_rounds": int(kb_profile.agent.get("max_tool_rounds", 4)),
        "suites": list(suites) if suites else [],
        "tags": list(tags) if tags else [],
        "limit": limit,
        "concurrency": concurrency,
        "max_retries": max_retries,
    }


def _solve_one(
    item: BenchmarkItem,
    solver: TomeSolver,
    grader: Grader,
) -> dict[str, Any]:
    q_text = format_item_prompt(item)
    t0 = time.monotonic()
    result: SolveResult | None = None
    error = ""
    error_exc: BaseException | None = None

    try:
        result = solver.solve(q_text)
    except Exception as exc:  # noqa: BLE001
        error_exc = exc
        error = f"{type(exc).__name__}: {str(exc)[:300]}"

    elapsed = round(result.elapsed_sec if result else (time.monotonic() - t0), 3)
    graded = grader.grade(item, result, error=error, error_exc=error_exc)

    return {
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
        "error": error,
        "attempts": 1,
        **graded,
    }


def _solve_with_retry(
    item: BenchmarkItem,
    solver: TomeSolver,
    grader: Grader,
    max_retries: int,
    log: Callable[[str], None],
) -> dict[str, Any]:
    rec = _solve_one(item, solver, grader)
    attempts = 1
    for idx in range(1, max_retries + 1):
        if rec.get("error_type") != "retryable_error":
            break
        log(f"  [retry {idx}/{max_retries}] {item.id}: {rec.get('error')}")
        rec = _solve_one(item, solver, grader)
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
    resume_dir: Path | None = None,
    dry_run: bool = False,
    tools_cfg: dict[str, Any] | None = None,
    grader: Grader | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    log = log_fn or (lambda msg: print(msg, flush=True))
    eff_tools = tools_cfg if tools_cfg is not None else DEFAULT_TOOLS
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
        tools_cfg=eff_tools,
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
        log(f"Tools           : search_knowledge={_tool_enabled(eff_tools, 'search_knowledge')}, calculator={_tool_enabled(eff_tools, 'calculator')}")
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

    existing = _read_existing_results(results_path) if resume_dir is not None else {}
    pending = [it for it in items if it.id not in existing]
    if existing:
        log(f"[bench] Resuming in {run_dir} | {len(existing)} done | {len(pending)} pending | concurrency={meta['concurrency']}")
    else:
        log(f"[bench] Starting run in {run_dir} | {len(pending)} items | concurrency={meta['concurrency']}")

    write_lock = threading.Lock()
    records_by_id: dict[str, dict[str, Any]] = dict(existing)

    def _record(rec: dict[str, Any]) -> None:
        with write_lock:
            records_by_id[rec["id"]] = rec
            with results_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    done_count = 0
    total_pending = len(pending)
    if meta["concurrency"] <= 1 or total_pending <= 1:
        for it in pending:
            rec = _solve_with_retry(it, solver, eff_grader, meta["max_retries"], log)
            _record(rec)
            done_count += 1
            log(_format_progress_line(done_count, total_pending, it.id, rec))
    else:
        with ThreadPoolExecutor(max_workers=meta["concurrency"]) as pool:
            futs = {
                pool.submit(_solve_with_retry, it, solver, eff_grader, meta["max_retries"], log): it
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
