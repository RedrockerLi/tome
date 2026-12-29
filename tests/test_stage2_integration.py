"""Stage 2 end-to-end integration tests: risk wiring, exporter annotations, /api/doctor, and static UI hooks."""

from __future__ import annotations

import queue
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from tests.helpers import (
    FakeServiceManager,
    StubOcr,
    make_kb_profile,
    wait_until,
    write_minimal_config,
)
from tome.config import ExamConfig, init_kb, load_global_config, load_kb_profile, resolve_exam_config
from tome.exam import ExamSession, ExamStore
from tome.models import ChatUsage, SolveResult
from tome.web import create_exam_app

_STATIC_DIR = Path(__file__).resolve().parents[1] / "src" / "tome" / "web" / "static"


class _ScriptedRiskSolver:
    """Solver returning scripted SolveResult instances or raising exceptions per call."""

    def __init__(self, responses: list[SolveResult | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[str] = []

    def solve(self, question_text: str, *, stream: bool = True, on_event=None) -> SolveResult:
        self.calls.append(question_text)
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _drain_events(q: queue.Queue[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    while True:
        try:
            out.append(q.get_nowait())
        except queue.Empty:
            break
    return out


def test_scheduler_risk_wiring_sse_summary_resume_and_rerun_reset(tmp_path: Path) -> None:
    store = ExamStore(tmp_path / "run_stage2")
    solver = _ScriptedRiskSolver(
        [
            # Q1: clean solve
            SolveResult(
                status="done",
                answer="依据充分。\n最终答案 A",
                pick="A",
                elapsed_sec=0.15,
                retrieval_attempted=True,
                retrieval_hit_count=4,
                retrieval_top_score=0.051,
                answer_extraction_method="json",
                usage=ChatUsage(prompt_tokens=80, completion_tokens=20, total_tokens=100),
            ),
            # Q2: high-risk solve (time budget wrap-up + JSON regex fallback)
            SolveResult(
                status="done",
                answer="时间不足提前收尾。\n最终答案 B",
                pick="B",
                elapsed_sec=1.2,
                wrapup_reason="time_budget",
                wrap_up_triggered=True,
                retrieval_attempted=True,
                retrieval_hit_count=2,
                retrieval_top_score=0.04,
                answer_extraction_method="regex_fallback",
                usage=ChatUsage(prompt_tokens=90, completion_tokens=30, total_tokens=120),
            ),
            # Q3: medium-risk solve (weak retrieval only)
            SolveResult(
                status="done",
                answer="检索参考较弱。\n最终答案 C",
                pick="C",
                elapsed_sec=0.3,
                retrieval_attempted=True,
                retrieval_hit_count=1,
                retrieval_top_score=0.011,
                answer_extraction_method="json",
            ),
            # Q4: runtime solve exception -> high-risk error
            RuntimeError("upstream llama-server crashed"),
            # Q2 rerun: clean solve clears previous risk flags!
            SolveResult(
                status="done",
                answer="重算正常完成。\n最终答案 D",
                pick="D",
                elapsed_sec=0.2,
                retrieval_attempted=True,
                retrieval_hit_count=3,
                retrieval_top_score=0.048,
                answer_extraction_method="json",
            ),
        ]
    )

    session = ExamSession(
        kb_profile=make_kb_profile(tmp_path),
        store=store,
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: StubOcr(),
        solver_factory=lambda: (solver, lambda: None),
        service_manager=FakeServiceManager(),
        solver_text_service="solver_llm",
    )
    sub_q = session.subscribe()
    try:
        q1 = session.create_item(text="1. Clean?\nA. 1\nB. 2\nC. 3\nD. 4")
        q2 = session.create_item(text="2. HighRisk?\nA. 1\nB. 2\nC. 3\nD. 4")
        q3 = session.create_item(text="3. MediumRisk?\nA. 1\nB. 2\nC. 3\nD. 4")
        q4 = session.create_item(text="4. ErrorRisk?\nA. 1\nB. 2\nC. 3\nD. 4")

        session.confirm_batch([q1["id"], q2["id"], q3["id"], q4["id"]])
        session.trigger_switch_to_solver()
        wait_until(
            lambda: (
                session.snapshot()["counts"]["items_done"] == 3
                and session.snapshot()["counts"]["items_error"] == 1
            )
        )

        snap = session.snapshot()
        assert snap["risk_summary"] == {"needs_review": 3, "high": 2, "medium": 1}
        assert snap["counts"]["items_risk"] == 3

        assert snap["items"]["Q1"]["needs_review"] is False
        assert snap["items"]["Q1"]["risk_level"] == "none"

        q2_state = snap["items"]["Q2"]
        assert q2_state["needs_review"] is True
        assert q2_state["risk_level"] == "high"
        assert {f["code"] for f in q2_state["risk_flags"]} == {"wrap_up_truncated", "json_fallback"}
        assert q2_state["result"]["needs_review"] is True
        assert q2_state["solve_diagnostics"]["wrap_up_triggered"] is True

        q3_state = snap["items"]["Q3"]
        assert q3_state["needs_review"] is True
        assert q3_state["risk_level"] == "medium"
        assert [f["code"] for f in q3_state["risk_flags"]] == ["retrieval_weak"]

        q4_state = snap["items"]["Q4"]
        assert q4_state["status"] == "error"
        assert q4_state["needs_review"] is True
        assert q4_state["risk_level"] == "high"
        assert [f["code"] for f in q4_state["risk_flags"]] == ["solve_error"]

        # Verify SSE question_solved and question_error events carry risk fields.
        events = _drain_events(sub_q)
        solved_by_id = {ev["item_id"]: ev["item"] for ev in events if ev.get("event") == "question_solved"}
        error_by_id = {ev["item_id"]: ev["item"] for ev in events if ev.get("event") == "question_error"}
        assert solved_by_id["Q2"]["needs_review"] is True
        assert solved_by_id["Q2"]["risk_level"] == "high"
        assert solved_by_id["Q3"]["risk_level"] == "medium"
        assert error_by_id["Q4"]["needs_review"] is True
        assert error_by_id["Q4"]["risk_level"] == "high"

        # Verify exporter annotations (.txt and .md).
        txt = session.export_answers("txt")
        assert "风险复核提示" in txt
        assert "共 3 题需人工复核" in txt
        assert "[需复核: 超时截断, JSON解析回退]" in txt
        assert "[需复核: 检索相关性弱]" in txt
        assert "[需复核: 求解异常]" in txt
        # Q1 has no risk annotation.
        q1_line = [ln for ln in txt.splitlines() if "Q1 (1):" in ln][0]
        assert "[需复核" not in q1_line

        md = session.export_answers("md")
        assert "**风险复核提示**" in md
        assert "[需复核: 超时截断, JSON解析回退]" in md
        assert "Phase-1 思考时间预算耗尽" in md

        # Re-run Q2 -> stale risk fields clear and clean solve removes risk!
        session.rerun_item("Q2")
        wait_until(lambda: session.snapshot()["items"]["Q2"]["status"] == "done" and session.snapshot()["items"]["Q2"]["result"]["pick"] == "D")
        snap_after = session.snapshot()
        assert snap_after["items"]["Q2"]["needs_review"] is False
        assert snap_after["items"]["Q2"]["risk_level"] == "none"
        assert snap_after["items"]["Q2"]["risk_flags"] == []
        assert snap_after["risk_summary"] == {"needs_review": 2, "high": 1, "medium": 1}
    finally:
        session.unsubscribe(sub_q)
        session.close()

    # Verify persistence & resume retains risk fields and risk_summary.
    resumed = ExamSession(
        kb_profile=make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_stage2"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: StubOcr(),
        solver_factory=lambda: (_ScriptedRiskSolver([]), lambda: None),
        service_manager=FakeServiceManager(),
        resumed=True,
    )
    try:
        rsnap = resumed.snapshot()
        assert rsnap["risk_summary"] == {"needs_review": 2, "high": 1, "medium": 1}
        assert rsnap["items"]["Q2"]["needs_review"] is False
        assert rsnap["items"]["Q3"]["needs_review"] is True
        assert rsnap["items"]["Q3"]["risk_level"] == "medium"
        assert rsnap["items"]["Q4"]["needs_review"] is True
        assert rsnap["items"]["Q4"]["risk_level"] == "high"
    finally:
        resumed.close()


def test_exporter_omits_risk_header_when_no_risk_items(tmp_path: Path) -> None:
    solver = _ScriptedRiskSolver(
        [
            SolveResult(
                status="done",
                answer="最终答案 A",
                pick="A",
                elapsed_sec=0.05,
                retrieval_attempted=True,
                retrieval_hit_count=2,
                retrieval_top_score=0.05,
                answer_extraction_method="json",
            )
        ]
    )
    session = ExamSession(
        kb_profile=make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_clean_export"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: StubOcr(),
        solver_factory=lambda: (solver, lambda: None),
        service_manager=FakeServiceManager(),
    )
    try:
        q1 = session.create_item(text="1. OK?\nA. 1\nB. 2")
        session.confirm_item(q1["id"])
        session.trigger_switch_to_solver()
        wait_until(lambda: session.snapshot()["counts"]["items_done"] == 1)

        txt = session.export_answers("txt")
        md = session.export_answers("md")
        assert "风险复核提示" not in txt
        assert "[需复核" not in txt
        assert "风险复核提示" not in md
        assert "[需复核" not in md
    finally:
        session.close()


def test_integrated_web_api_doctor_state_and_static_assets(tmp_path: Path) -> None:
    cfg_path = write_minimal_config(tmp_path)
    gcfg = load_global_config(root=tmp_path, config_file=cfg_path)
    init_kb("demo_kb", domain="Demo", global_cfg=gcfg)
    kb = load_kb_profile("demo_kb", root=tmp_path, global_cfg=gcfg)

    session = ExamSession(
        kb_profile=kb,
        store=ExamStore(tmp_path / "run_web_int"),
        exam_cfg=resolve_exam_config(gcfg),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: StubOcr(),
        solver_factory=lambda: (_ScriptedRiskSolver([]), lambda: None),
        service_manager=FakeServiceManager(),
        global_cfg=gcfg,
    )
    with TestClient(create_exam_app(session, close_on_shutdown=True, web_port=8765)) as client:
        # 1. /api/state exposes risk_summary
        r_state = client.get("/api/state")
        assert r_state.status_code == 200
        assert r_state.json()["risk_summary"] == {"needs_review": 0, "high": 0, "medium": 0}

        # 2. /api/doctor returns structured offline report with active web port excluded
        r_doc = client.get("/api/doctor")
        assert r_doc.status_code == 200
        doc = r_doc.json()
        assert isinstance(doc["ok"], bool)
        assert {"pass", "warn", "error"} <= set(doc["summary"].keys())
        assert doc["kb_name"] == "demo_kb"
        assert isinstance(doc["checks"], list) and len(doc["checks"]) >= 6

        # 3. index.html contains all Stage 2 DOM hooks and loads all 8 static JS modules cleanly
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        html = r_idx.text
        for dom_id in (
            "btn-doctor",
            "doctor-modal",
            "btn-doctor-rerun",
            "btn-doctor-close",
            "doctor-body",
            "btn-strip-risk-only",
            "filter-tab-risk",
        ):
            assert f'id="{dom_id}"' in html, f"Missing DOM id={dom_id} in index.html"

        script_srcs = re.findall(r'<script\s+src="(/static/[^"]+)"', html)
        assert script_srcs == [
            "/static/state.js",
            "/static/markdown.js",
            "/static/upload.js",
            "/static/review.js",
            "/static/cropper.js",
            "/static/solve.js",
            "/static/doctor.js",
            "/static/app.js",
            "/static/settings.js",
        ]
        for src in script_srcs:
            sr = client.get(src)
            assert sr.status_code == 200 and len(sr.text.strip()) > 0

        # 4. Syntax-check every static JS file when node is available
        node_bin = shutil.which("node")
        if node_bin:
            for js_path in sorted(_STATIC_DIR.glob("*.js")):
                proc = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, text=True)
                assert proc.returncode == 0, f"node --check failed for {js_path.name}: {proc.stderr}"
