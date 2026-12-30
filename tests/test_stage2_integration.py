"""Stage 2 end-to-end integration tests: risk wiring, exporter annotations, /api/doctor, and static UI hooks."""

from __future__ import annotations

import queue
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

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


def test_review_stream_performance_cards_with_node() -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js is not available for frontend rendering tests")

    script = r"""
const assert = require("assert");
const fs = require("fs");
const vm = require("vm");

const [statePath, reviewPath] = process.argv.slice(1);
const stream = {
  innerHTML: "",
  scrollTop: 41,
  querySelectorAll() { return []; },
  querySelector() { return null; },
};
const riskTab = { textContent: "", classList: { toggle() {} } };
const document = {
  activeElement: null,
  getElementById(id) {
    if (id === "stream-list") return stream;
    if (id === "filter-tab-risk") return riskTab;
    return null;
  },
};
const sandbox = { window: {}, document, console, CSS: { escape: (s) => s } };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(statePath, "utf8"), sandbox);
vm.runInContext(fs.readFileSync(reviewPath, "utf8"), sandbox);
const { state, ui } = sandbox.window.TomeApp;

function makeResult(elapsedSec, completionTokens, totalTokens, prefix = "SECRET_DONE") {
  return {
    pick: `${prefix}_PICK`,
    answer: `${prefix}_ANSWER`,
    reasoning: `${prefix}_REASONING`,
    error: "",
    elapsed_sec: elapsedSec,
    usage: { completion_tokens: completionTokens, total_tokens: totalTokens },
  };
}

function makeItem(id, status, extra = {}) {
  return Object.assign({
    id,
    label: `LABEL_${id}`,
    text: `SECRET_TEXT_${id}`,
    status,
    context_id: "C1",
    binding_source: "auto",
    source_image_ids: ["IMG1"],
    parse_warnings: ["SECRET_PARSE_WARNING"],
    crops: [],
    needs_vision: false,
    effective_crop_count: 0,
    needs_review: false,
    risk_level: "none",
    risk_score: 0,
    risk_flags: [],
    stale: false,
    result: null,
    queue_seq: 0,
  }, extra);
}

const oldResult = makeResult(99, 900, 1000, "SECRET_OLD");
const items = {
  Q1: makeItem("Q1", "queued", { queue_seq: 7, result: oldResult }),
  Q2: makeItem("Q2", "solving", { queue_seq: 8, result: oldResult }),
  Q3: makeItem("Q3", "done", {
    result: makeResult(0.15, 20, 100),
    needs_review: true,
    risk_level: "high",
    risk_score: 80,
    risk_flags: [{ label: "SECRET_RISK_FLAG", detail: "SECRET_RISK_DETAIL", severity: "high" }],
    stale: true,
  }),
  Q4: makeItem("Q4", "draft"),
};
const context = {
  id: "C1",
  title: "SECRET_CONTEXT_TITLE",
  content: "SECRET_CONTEXT_BODY",
  version: 1,
  source_image_ids: ["IMG1"],
  scope_range: null,
  scope_count: 4,
  is_global: false,
  has_figure: false,
  crops: [],
};
const baseData = { contexts: { C1: context }, risk_summary: { needs_review: 1, high: 1, medium: 0 } };

function render(filter, itemSet = items, dirty = {}) {
  state.filter = filter;
  state.data = {
    ...baseData,
    items: itemSet,
    stream_order: [
      { kind: "context", id: "C1" },
      ...Object.keys(itemSet).map((id) => ({ kind: "question", id })),
    ],
  };
  state.selectedItemId = "Q3";
  state.selectedTarget = null;
  state.selectedImageId = null;
  state.dirtyItems.clear();
  state.itemSaveStates.clear();
  for (const [id, value] of Object.entries(dirty)) state.dirtyItems.set(id, value);
  state.dirtyContexts.clear();
  stream.innerHTML = "";
  stream.scrollTop = 41;
  ui.renderStream();
  assert.strictEqual(stream.scrollTop, 41, `${filter} should preserve scrollTop`);
  return stream.innerHTML;
}

function card(html, id) {
  const result = html.split("<article").find((part) => part.includes(`data-entry-id="${id}"`));
  assert(result, `missing card ${id}`);
  return result;
}

const queuedHtml = render("queued");
assert(queuedHtml.includes('data-entry-id="Q1"'));
assert(queuedHtml.includes('data-entry-id="Q2"'));
assert(!queuedHtml.includes('data-entry-id="Q3"'));
assert(!queuedHtml.includes('data-entry-id="Q4"'));
assert(queuedHtml.includes("card-performance"));
assert(queuedHtml.includes("#7"));
assert(queuedHtml.includes("等待求解"));
assert(queuedHtml.includes("求解中"));
assert(queuedHtml.includes("完成后统计"));
assert(queuedHtml.includes('data-prioritize-item="Q1"'));
assert(!queuedHtml.includes('data-prioritize-item="Q2"'));
assert(queuedHtml.includes('data-inspect-item="Q1"'));
assert(queuedHtml.includes('data-inspect-item="Q2"'));
assert(!queuedHtml.includes("data-rerun-item"));
assert(!queuedHtml.includes("SECRET_"));
assert(!queuedHtml.includes('data-entry-kind="context"'));
assert(!queuedHtml.includes("card-editor"));
assert(!queuedHtml.includes("data-item-ctx"));
assert(!queuedHtml.includes("data-view-img"));
assert(!queuedHtml.includes("data-crop-for"));
assert(!queuedHtml.includes("data-split-item"));
assert(!queuedHtml.includes("data-merge-up"));
assert(!queuedHtml.includes("data-convert"));
assert(!queuedHtml.includes("data-del-item"));

const doneHtml = render("done");
assert(doneHtml.includes('data-entry-id="Q3"'));
assert(!doneHtml.includes('data-entry-id="Q1"'));
assert(doneHtml.includes("133.33 tok/s"));
assert(doneHtml.includes("0.15 s"));
assert(doneHtml.includes(">20</strong>"));
assert(doneHtml.includes(">100</strong>"));
assert(doneHtml.includes("材料已变更"));
assert(doneHtml.includes("高风险复核"));
assert(doneHtml.includes('data-rerun-item="Q3"'));
assert(doneHtml.includes('data-inspect-item="Q3"'));
assert(doneHtml.includes('data-select-item="Q3"'));
assert(!doneHtml.includes("data-prioritize-item"));
assert(!doneHtml.includes("SECRET_"));
assert(!doneHtml.includes("card-editor"));
assert(!doneHtml.includes("data-item-ctx"));
assert(!doneHtml.includes("data-crop-for"));

const dirtyQueuedHtml = render("queued", items, {
  Q1: { label: "DIRTY_Q1", text: "SECRET_DIRTY_Q1" },
  Q2: { label: "DIRTY_Q2", text: "SECRET_DIRTY_Q2" },
});
assert(dirtyQueuedHtml.includes('data-save-item="Q1"'));
assert(card(dirtyQueuedHtml, "Q1").includes("待自动保存"));
assert(card(dirtyQueuedHtml, "Q1").includes("立即保存"));
assert(card(dirtyQueuedHtml, "Q1").includes('data-item-save-status="Q1"'));
assert(!dirtyQueuedHtml.includes('data-save-item="Q2"'));
assert(!dirtyQueuedHtml.includes("SECRET_"));
const dirtyDoneHtml = render("done", items, {
  Q3: { label: "DIRTY_Q3", text: "SECRET_DIRTY_Q3" },
});
assert(dirtyDoneHtml.includes('data-save-item="Q3"'));
assert(!dirtyDoneHtml.includes("SECRET_"));

const edgeItems = {
  E1: makeItem("E1", "done"),
  E2: makeItem("E2", "done", { result: makeResult(2, 0, 15) }),
  E3: makeItem("E3", "done", { result: makeResult(0, 10, 30) }),
  E4: makeItem("E4", "done", { result: makeResult(-1, 10, 30) }),
  E5: makeItem("E5", "done", { result: makeResult("bad", 10, 30) }),
  E6: makeItem("E6", "done", { result: { elapsed_sec: 2, usage: { completion_tokens: 10 } } }),
  E7: makeItem("E7", "done", { result: makeResult(0.0005, 1, 1) }),
  E8: makeItem("E8", "done", { result: makeResult(200, 1, 1) }),
  E9: makeItem("E9", "done", { result: makeResult(Infinity, 10, 30) }),
  E10: makeItem("E10", "done", { result: { elapsed_sec: 2 } }),
};
const edgeHtml = render("done", edgeItems);
assert(!edgeHtml.includes("NaN"));
assert(!edgeHtml.includes("Infinity"));
assert(!edgeHtml.includes("SECRET_"));
assert(card(edgeHtml, "E1").includes("暂无统计"));
assert(card(edgeHtml, "E2").includes(">2 s</strong>"));
assert(card(edgeHtml, "E2").includes(">15</strong>"));
assert(!card(edgeHtml, "E2").includes("tok/s</strong>"));
assert(!card(edgeHtml, "E3").includes(">0 s</strong>"));
assert(!card(edgeHtml, "E4").includes("-1"));
assert(card(edgeHtml, "E6").includes("5 tok/s"));
assert(card(edgeHtml, "E7").includes("&lt;0.001 s"));
assert(card(edgeHtml, "E7").includes("2000 tok/s"));
assert(card(edgeHtml, "E8").includes("&lt;0.01 tok/s"));
assert(card(edgeHtml, "E10").includes(">2 s</strong>"));

const allHtml = render("all");
assert(!allHtml.includes("card-performance"));
assert(allHtml.includes("SECRET_CONTEXT_TITLE"));
assert(allHtml.includes("SECRET_TEXT_Q1"));
assert(allHtml.includes("SECRET_DONE_PICK"));
assert(allHtml.includes("SECRET_RISK_FLAG"));
assert(allHtml.includes("card-editor"));
assert(allHtml.includes("data-item-ctx"));
assert(allHtml.includes("data-del-item"));

const draftHtml = render("draft");
assert(draftHtml.includes('data-entry-id="Q4"'));
assert(draftHtml.includes('data-entry-kind="context"'));
assert(draftHtml.includes('data-confirm-item="Q4"'));
assert(!draftHtml.includes("card-performance"));
const riskHtml = render("risk");
assert(riskHtml.includes('data-entry-id="Q3"'));
assert(riskHtml.includes("SECRET_RISK_DETAIL"));
assert(!riskHtml.includes("card-performance"));
const staleHtml = render("stale");
assert(staleHtml.includes('data-entry-id="Q3"'));
assert(staleHtml.includes('data-rerun-ctx="C1"'));
assert(!staleHtml.includes("card-performance"));

for (const filter of ["queued", "done"]) {
  const emptyHtml = render(filter, { Q4: items.Q4 });
  assert(emptyHtml.includes("当前筛选条件下暂无题目"));
  assert(!emptyHtml.includes("card-performance"));
  assert(!emptyHtml.includes("SECRET_CONTEXT_TITLE"));
}
state.filter = "done";
state.data = { ...baseData, contexts: {}, items: {}, stream_order: [] };
stream.scrollTop = 41;
ui.renderStream();
assert(stream.innerHTML.includes("上传试卷图片或 PDF 文件"));
assert.strictEqual(stream.scrollTop, 41);
"""

    proc = subprocess.run(
        [node_bin, "-e", script, str(_STATIC_DIR / "state.js"), str(_STATIC_DIR / "review.js")],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"review stream rendering failed:\n{proc.stdout}\n{proc.stderr}"


def test_review_item_autosave_with_node() -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js is not available for frontend autosave tests")

    script = r"""
(async () => {
const assert = require("assert");
const fs = require("fs");
const vm = require("vm");

const [statePath, reviewPath] = process.argv.slice(1);
let now = 0;
let nextTimerId = 1;
const timers = new Map();
function setTimeoutFake(fn, delay) {
  const id = nextTimerId++;
  timers.set(id, { fn, at: now + delay });
  return id;
}
function clearTimeoutFake(id) {
  timers.delete(id);
}
function tick(ms) {
  const target = now + ms;
  while (true) {
    let selectedId = null;
    let selectedAt = Infinity;
    for (const [id, timer] of timers) {
      if (timer.at <= target && timer.at < selectedAt) {
        selectedId = id;
        selectedAt = timer.at;
      }
    }
    if (selectedId === null) break;
    const timer = timers.get(selectedId);
    timers.delete(selectedId);
    now = selectedAt;
    timer.fn();
  }
  now = target;
}
async function settle() {
  for (let i = 0; i < 12; i += 1) await Promise.resolve();
}

class ClassList {
  constructor(initial = "") { this.values = new Set(initial.split(/\s+/).filter(Boolean)); }
  add(name) { this.values.add(name); }
  remove(name) { this.values.delete(name); }
  toggle(name, force) {
    const enabled = force === undefined ? !this.values.has(name) : force;
    if (enabled) this.values.add(name); else this.values.delete(name);
  }
  contains(name) { return this.values.has(name); }
}
function element(id) {
  return {
    id,
    dataset: {},
    listeners: {},
    classList: new ClassList(),
    innerHTML: "",
    textContent: "",
    title: "",
    disabled: false,
    scrollTop: 0,
    addEventListener(type, fn) { this.listeners[type] = fn; },
    appendChild() {},
    querySelectorAll() { return []; },
    querySelector() { return null; },
  };
}

const stream = element("stream-list");
const badges = new Map();
const saveButtons = new Map();
function badge(id) {
  if (!badges.has(id)) badges.set(id, element(`badge-${id}`));
  return badges.get(id);
}
function saveButton(id) {
  if (!saveButtons.has(id)) {
    const button = element(`save-${id}`);
    button.classList.add("hidden");
    saveButtons.set(id, button);
  }
  return saveButtons.get(id);
}
stream.querySelectorAll = (selector) => {
  let match = selector.match(/^\[data-item-save-status="(.*)"\]$/);
  if (match) return [badge(match[1])];
  match = selector.match(/^\[data-save-item="(.*)"\]$/);
  if (match) return [saveButton(match[1])];
  return [];
};
const elements = new Map();
const toast = element("toast");
const document = {
  activeElement: null,
  getElementById(id) {
    if (id === "stream-list") return stream;
    if (id === "toast") return toast;
    if (!elements.has(id)) elements.set(id, element(id));
    return elements.get(id);
  },
  createElement() { return element("created"); },
};
const windowListeners = {};
const window = { addEventListener(type, fn) { windowListeners[type] = fn; } };
const requests = [];
function fetchFake(path, opts) {
  const request = {
    path,
    method: opts.method,
    body: opts.body ? JSON.parse(opts.body) : null,
  };
  request.response = new Promise((resolve) => { request.resolve = resolve; });
  requests.push(request);
  return request.response;
}
function resolveJson(request, payload, ok = true, status = 200) {
  request.resolve({ ok, status, text: async () => JSON.stringify(payload) });
}
function saveResponse(request, warnings = ["saved-warning"]) {
  resolveJson(request, {
    item: {
      label: request.body.label.trim(),
      text: request.body.text,
      parse_warnings: warnings,
    },
    state: { items: { Q1: { text: "STALE_STATE_MUST_NOT_APPLY" } } },
  });
}

const sandbox = {
  window,
  document,
  console,
  CSS: { escape: (s) => s },
  FormData,
  setTimeout: setTimeoutFake,
  clearTimeout: clearTimeoutFake,
  fetch: fetchFake,
};
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(statePath, "utf8"), sandbox);
vm.runInContext(fs.readFileSync(reviewPath, "utf8"), sandbox);
const app = window.TomeApp;
const { state, ui } = app;

function makeItem(id) {
  return {
    id,
    label: `LABEL_${id}`,
    text: `ORIGINAL_${id}`,
    status: "draft",
    context_id: null,
    binding_source: "auto",
    source_image_ids: [],
    parse_warnings: [],
    crops: [],
    needs_vision: false,
    effective_crop_count: 0,
    needs_review: false,
    risk_level: "none",
    risk_score: 0,
    risk_flags: [],
    stale: false,
    result: { pick: `PICK_${id}` },
    queue_seq: 0,
  };
}
const itemIds = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"];
const items = Object.fromEntries(itemIds.map((id) => [id, makeItem(id)]));
function snapshot() {
  return {
    phase: "idle",
    solving_item_id: null,
    items,
    contexts: {},
    images: [],
    stream_order: itemIds.map((id) => ({ kind: "question", id })),
    risk_summary: { needs_review: 0, high: 0, medium: 0 },
  };
}
state.data = snapshot();
ui.wireReviewEvents();

function input(id, field, value) {
  const target = {
    dataset: field === "label" ? { itemLabel: id } : { itemText: id },
    value,
    style: {},
    offsetHeight: 20,
    clientHeight: 18,
    scrollHeight: 40,
    matches(selector) { return field === "text" && selector === "textarea.card-editor"; },
  };
  stream.listeners.input({ target });
}
function click(dataset) {
  const button = {
    dataset,
    closest(selector) { return selector === "button" ? this : null; },
  };
  return stream.listeners.click({ target: button, stopPropagation() {} });
}

// First input updates the local controls without renderAll/renderStream; debounce sends latest values.
input("Q1", "text", "v1");
input("Q1", "label", "  01  ");
input("Q1", "text", "v2");
assert.strictEqual(state.dirtyItems.get("Q1").text, "v2");
assert.strictEqual(badge("Q1").textContent, "待自动保存");
assert.strictEqual(saveButton("Q1").classList.contains("hidden"), false);
tick(799);
assert.strictEqual(requests.length, 0);
tick(1);
assert.strictEqual(requests.length, 1);
assert.strictEqual(requests[0].method, "PATCH");
assert.strictEqual(requests[0].body.text, "v2");
assert.strictEqual(requests[0].body.label, "  01  ");
assert.strictEqual(badge("Q1").textContent, "保存中…");
assert.strictEqual(saveButton("Q1").disabled, true);
saveResponse(requests[0]);
await settle();
assert.strictEqual(state.dirtyItems.has("Q1"), false);
assert.strictEqual(items.Q1.label, "01");
assert.strictEqual(items.Q1.text, "v2");
assert.strictEqual(items.Q1.parse_warnings[0], "saved-warning");
assert.strictEqual(items.Q1.status, "draft");
assert.strictEqual(items.Q1.result.pick, "PICK_Q1");
assert.strictEqual(items.Q2.text, "ORIGINAL_Q2");
assert.strictEqual(badge("Q1").textContent, "已保存");
assert.strictEqual(saveButton("Q1").classList.contains("hidden"), true);
tick(1500);
assert.strictEqual(badge("Q1").className.includes("hidden"), true);

// Manual save cancels the pending timer and does not issue the legacy GET /api/state.
input("Q2", "text", "manual-save");
const manualClick = click({ saveItem: "Q2" });
assert.strictEqual(requests.length, 2);
tick(800);
assert.strictEqual(requests.length, 2);
saveResponse(requests[1]);
await manualClick;
await settle();
assert.strictEqual(requests.some((req) => req.method === "GET"), false);
assert.strictEqual(state.dirtyItems.has("Q2"), false);

// Edits made during a request are retained and drained serially; duplicate flush calls share one run.
input("Q3", "text", "rev1");
tick(800);
const rev1Request = requests[2];
input("Q3", "text", "rev2");
tick(800);
assert.strictEqual(requests.length, 3);
const flush1 = app.saveDirtyItemIfNeeded("Q3");
const flush2 = app.saveDirtyItemIfNeeded("Q3");
assert.strictEqual(flush1, flush2);
saveResponse(rev1Request);
await settle();
assert.strictEqual(requests.length, 4);
assert.strictEqual(rev1Request.body.text, "rev1");
assert.strictEqual(requests[3].body.text, "rev2");
assert.strictEqual(state.dirtyItems.get("Q3").text, "rev2");
saveResponse(requests[3]);
await Promise.all([flush1, flush2]);
assert.strictEqual(state.dirtyItems.has("Q3"), false);
assert.strictEqual(items.Q3.text, "rev2");

// A 409 preserves edits made while the failed request was in flight; retry sends the latest values.
input("Q4", "text", "will-fail-1");
tick(800);
input("Q4", "text", "will-fail-2");
resolveJson(requests[4], { detail: "题目正在求解中，暂不可编辑。" }, false, 409);
await settle();
assert.strictEqual(state.dirtyItems.get("Q4").text, "will-fail-2");
assert.strictEqual(state.itemSaveStates.get("Q4").phase, "error");
assert.strictEqual(badge("Q4").textContent, "保存失败");
assert.strictEqual(saveButton("Q4").textContent, "重试保存");
const retry = app.saveDirtyItemIfNeeded("Q4");
assert.strictEqual(requests.length, 6);
assert.strictEqual(requests[5].body.text, "will-fail-2");
saveResponse(requests[5]);
await retry;
assert.strictEqual(state.dirtyItems.has("Q4"), false);

// Different items have independent queues and failures.
input("Q5", "text", "Q5-pending");
tick(800);
input("Q6", "text", "Q6-success");
tick(800);
assert.strictEqual(requests.length, 8);
saveResponse(requests[7]);
await settle();
assert.strictEqual(state.dirtyItems.has("Q6"), false);
assert.strictEqual(state.dirtyItems.get("Q5").text, "Q5-pending");
resolveJson(requests[6], { detail: "offline" }, false, 409);
await settle();
assert.strictEqual(state.itemSaveStates.get("Q5").phase, "error");
assert.strictEqual(state.dirtyItems.get("Q5").text, "Q5-pending");
assert.strictEqual(state.dirtyItems.has("Q6"), false);

// A structural action waits for the trailing save before issuing its POST.
input("Q7", "text", "prioritize-rev1");
tick(800);
input("Q7", "text", "prioritize-rev2");
const prioritizeClick = click({ prioritizeItem: "Q7" });
await settle();
assert.strictEqual(requests.length, 9);
saveResponse(requests[8]);
await settle();
assert.strictEqual(requests.length, 10);
assert.strictEqual(requests[9].body.text, "prioritize-rev2");
saveResponse(requests[9]);
await settle();
assert.strictEqual(requests.length, 11);
assert.strictEqual(requests[10].method, "POST");
assert.strictEqual(requests[10].path, "/api/items/Q7/prioritize");
resolveJson(requests[10], { state: snapshot() });
await prioritizeClick;

// pagehide flushes every remaining dirty item and reuses each queue without duplicate requests.
const beforePagehide = requests.length;
input("Q8", "text", "pagehide-save");
windowListeners.pagehide();
windowListeners.pagehide();
assert.strictEqual(requests.length, beforePagehide + 2);
const pagehideRequests = requests.slice(beforePagehide);
assert.strictEqual(pagehideRequests.filter((req) => req.path === "/api/items/Q5").length, 1);
assert.strictEqual(pagehideRequests.filter((req) => req.path === "/api/items/Q8").length, 1);
for (const request of pagehideRequests) saveResponse(request);
await settle();
assert.strictEqual(state.dirtyItems.has("Q5"), false);
assert.strictEqual(state.dirtyItems.has("Q8"), false);
tick(5000);
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
"""

    proc = subprocess.run(
        [node_bin, "-e", script, str(_STATIC_DIR / "state.js"), str(_STATIC_DIR / "review.js")],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"review item autosave failed:\n{proc.stdout}\n{proc.stderr}"
