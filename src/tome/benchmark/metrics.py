"""Benchmark summary statistics and JSON + Markdown report writer."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return round(float(ordered[idx]), 3)


def _group_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    correct = sum(1 for r in rows if r.get("correct"))
    score = sum(float(r.get("score") or 0.0) for r in rows)
    max_score = sum(float(r.get("max_score") or 0.0) for r in rows)
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "score": round(score, 2),
        "max_score": round(max_score, 2),
        "score_rate": round(score / max_score, 4) if max_score else 0.0,
    }


def compute_summary(records: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    overall = _group_stats(records)

    by_suite_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_kind_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_tag_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    error_counts: Counter[str] = Counter()
    rounds_dist: Counter[str] = Counter()
    tool_name_counts: Counter[str] = Counter()
    tool_item_counts: Counter[str] = Counter()

    latencies: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    total_tool_calls = 0
    used_tool_items = 0
    pycalc_exposed_items = 0

    for r in records:
        by_suite_map[str(r.get("suite") or "default")].append(r)
        by_kind_map[str(r.get("kind") or "choice")].append(r)
        for tag in r.get("tags") or []:
            by_tag_map[str(tag)].append(r)

        et = str(r.get("error_type") or "")
        if et:
            error_counts[et] += 1

        latencies.append(float(r.get("elapsed_sec") or 0.0))
        usage = r.get("usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens") or 0)
        completion_tokens += int(usage.get("completion_tokens") or 0)
        total_tokens += int(usage.get("total_tokens") or 0)

        if r.get("python_calc_exposed"):
            pycalc_exposed_items += 1

        t_rounds = int(r.get("tool_rounds") or 0)
        rounds_dist[str(t_rounds)] += 1
        t_calls = r.get("tool_calls") or []
        total_tool_calls += len(t_calls)
        if t_calls:
            used_tool_items += 1
        seen_names: set[str] = set()
        for tc in t_calls:
            tname = str(tc.get("name") or "unknown")
            tool_name_counts[tname] += 1
            seen_names.add(tname)
        for tname in seen_names:
            tool_item_counts[tname] += 1

    n = len(records)
    return {
        "meta": meta,
        "overall": overall,
        "by_suite": {k: _group_stats(v) for k, v in sorted(by_suite_map.items())},
        "by_kind": {k: _group_stats(v) for k, v in sorted(by_kind_map.items())},
        "by_tag": {k: _group_stats(v) for k, v in sorted(by_tag_map.items())},
        "errors": dict(error_counts.most_common()),
        "tools": {
            "tool_call_rate": round(used_tool_items / n, 4) if n else 0.0,
            "total_tool_calls": total_tool_calls,
            "avg_tool_calls": round(total_tool_calls / n, 3) if n else 0.0,
            "by_tool": dict(tool_name_counts.most_common()),
            "by_tool_items": dict(tool_item_counts.most_common()),
            "python_calc_exposed_items": pycalc_exposed_items,
            "python_calc_exposed_rate": round(pycalc_exposed_items / n, 4) if n else 0.0,
            "rounds_dist": dict(sorted(rounds_dist.items(), key=lambda kv: int(kv[0]))),
        },
        "latency": {
            "avg_sec": round(sum(latencies) / n, 3) if n else 0.0,
            "p50_sec": _percentile(latencies, 50),
            "p95_sec": _percentile(latencies, 95),
            "budget_wrapup_count": sum(1 for r in records if r.get("wrapup_reason") == "time_budget"),
        },
        "tokens": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    meta = summary.get("meta") or {}
    ov = summary.get("overall") or {}
    tools = summary.get("tools") or {}
    lat = summary.get("latency") or {}
    tok = summary.get("tokens") or {}

    lines = [
        f"# Benchmark Report: {meta.get('kb_name', '')}",
        "",
        "## Run Metadata",
        f"- Dataset: `{meta.get('dataset', '')}`",
        f"- LLM Profile: `{meta.get('llm_profile', '')}` (`{meta.get('model', '')}`)",
        f"- Embedding: `{meta.get('embedding_model', '')}`",
        f"- Concurrency: {meta.get('concurrency', 1)} | Max Retries: {meta.get('max_retries', 0)}"
        + (
            f" | Python Calc: `{meta.get('python_calc_mode', 'off')}`"
            + (
                f" (max_calls={meta.get('python_calc_max_calls')})"
                if meta.get("python_calc_mode") in ("auto", "always")
                else ""
            )
            if "python_calc_mode" in meta
            else ""
        ),
        "",
        "## Overall",
        f"- Items: **{ov.get('total', 0)}** | Correct: **{ov.get('correct', 0)}** | "
        f"Accuracy: **{ov.get('accuracy', 0.0) * 100:.2f}%**",
        f"- Score: **{ov.get('score', 0.0)} / {ov.get('max_score', 0.0)}** "
        f"({ov.get('score_rate', 0.0) * 100:.2f}%)",
        f"- Latency: avg **{lat.get('avg_sec', 0.0)}s** | p50 {lat.get('p50_sec', 0.0)}s | p95 {lat.get('p95_sec', 0.0)}s"
        + (f" | budget_wrapups {lat['budget_wrapup_count']}" if lat.get("budget_wrapup_count") else ""),
        f"- Tokens: prompt {tok.get('prompt_tokens', 0):,} | completion {tok.get('completion_tokens', 0):,} | total {tok.get('total_tokens', 0):,}",
        f"- Tool Calling: rate **{tools.get('tool_call_rate', 0.0) * 100:.1f}%** | avg {tools.get('avg_tool_calls', 0.0)} calls/item | total {tools.get('total_tool_calls', 0)}"
        + (
            f" | python_calc_exposed {tools.get('python_calc_exposed_items', 0)}/{ov.get('total', 0)} ({tools.get('python_calc_exposed_rate', 0.0) * 100:.1f}%)"
            if meta.get("python_calc_mode") in ("auto", "always")
            else ""
        ),
        "",
    ]

    if summary.get("by_suite"):
        lines += [
            "## By Suite",
            "| Suite | Total | Correct | Accuracy | Score |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for name, st in summary["by_suite"].items():
            lines.append(
                f"| {name} | {st['total']} | {st['correct']} | "
                f"{st['accuracy'] * 100:.2f}% | {st['score']}/{st['max_score']} |"
            )
        lines.append("")

    if summary.get("by_tag"):
        lines += [
            "## By Tag",
            "| Tag | Total | Correct | Accuracy |",
            "| --- | ---: | ---: | ---: |",
        ]
        for name, st in summary["by_tag"].items():
            lines.append(f"| {name} | {st['total']} | {st['correct']} | {st['accuracy'] * 100:.2f}% |")
        lines.append("")

    if summary.get("errors"):
        lines += ["## Error Breakdown", "| Error Type | Count |", "| --- | ---: |"]
        for k, v in summary["errors"].items():
            lines.append(f"| {k} | {v} |")
        lines.append("")

    if tools.get("by_tool"):
        total_n = ov.get("total", 0)
        by_items = tools.get("by_tool_items") or {}
        lines += ["## By Tool", "| Tool | Calls | Items | Item Rate |", "| --- | ---: | ---: | ---: |"]
        for k, v in tools["by_tool"].items():
            ic = int(by_items.get(k, 0))
            rate = (ic / total_n * 100.0) if total_n else 0.0
            lines.append(f"| {k} | {v} | {ic} | {rate:.1f}% |")
        lines.append("")

    if tools.get("rounds_dist"):
        lines += ["## Tool Rounds Distribution", "| Rounds | Items |", "| ---: | ---: |"]
        for k, v in tools["rounds_dist"].items():
            lines.append(f"| {k} | {v} |")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def write_reports(run_dir: Path, records: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = compute_summary(records, meta)
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_dir / "report.md").write_text(render_markdown_report(summary), encoding="utf-8")
    return summary
