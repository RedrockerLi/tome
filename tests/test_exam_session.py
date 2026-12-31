"""End-to-end state machine tests for ExamSession (pipeline, switching, stale sync, resume, export)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf
import pytest

from tests.helpers import FakeServiceManager, make_kb_profile, make_png_bytes, wait_until
from tome.benchmark.schema import load_benchmark
from tome.config import ExamConfig, GlobalConfig
from tome.exam import ExamSession, ExamStore
from tome.models import ChatUsage, SolveResult
from tome.ocr import DraftBlock, PageDraft, split_page_text

_png_bytes = make_png_bytes
_wait_until = wait_until
_FakeServiceManager = FakeServiceManager
_make_kb_profile = make_kb_profile


class _FakeOcrBackend:
    def __init__(self, drafts_by_filename: dict[str, list[DraftBlock]], service_name: str = "ocr_vlm") -> None:
        self.name = "vlm" if service_name else "cpu"
        self.service_name = service_name
        self.exclusive_gpu = bool(service_name)
        self._drafts = drafts_by_filename
        self.calls: list[str] = []

    def recognize(self, image_path: Path, *, image_id: str) -> PageDraft:
        self.calls.append(image_path.name)
        for key, blocks in self._drafts.items():
            if key in image_path.name:
                return PageDraft(
                    image_id=image_id,
                    raw_text="\n\n".join(b.text for b in blocks),
                    blocks=list(blocks),
                    backend=self.name,
                    parser="fake",
                )
        return PageDraft(image_id=image_id, raw_text="", blocks=[], backend=self.name, parser="fake")

    def close(self) -> None:
        pass


class _FakeSolver:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def solve(self, question_text: str, *, stream: bool = True, on_event=None) -> SolveResult:
        self.prompts.append(question_text)
        if on_event is not None:
            on_event({"event": "delta", "type": "content", "text": "推导中...\n最终答案 B"})
        pick = "A" if "UPDATED_CODE" in question_text else "B"
        return SolveResult(
            status="done",
            answer=f"逐项分析完成。\n最终答案 {pick}",
            pick=pick,
            elapsed_sec=0.12,
            usage=ChatUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
        )


def _make_review_session(
    tmp_path: Path,
    name: str,
    ocr: _FakeOcrBackend | None = None,
    *,
    resumed: bool = False,
) -> ExamSession:
    backend = ocr or _FakeOcrBackend({}, service_name="")
    return ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / name),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: backend,
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
        resumed=resumed,
    )


def _has_missing_option_warning(item: dict[str, Any]) -> bool:
    return any(
        "完整选择题选项" in warning or "完整选项" in warning or "选项不完整" in warning
        for warning in item["parse_warnings"]
    )


def test_full_exam_pipeline_auto_switch_clean_context_stale_and_resume(tmp_path: Path) -> None:
    store = ExamStore(tmp_path / "run_1")
    svc = _FakeServiceManager()
    ocr = _FakeOcrBackend(
        {
            "p1": [
                DraftBlock(kind="context", label="代码段", text="int m = 599, n = 799;"),
                DraftBlock(
                    kind="question",
                    label="1",
                    text="1. 线程块数量？\nA. 432\nB. 475\nC. 500\nD. 600",
                ),
                DraftBlock(
                    kind="question",
                    label="2",
                    text="2. 总 warp 数？\nA. 100\nB. 15200\nC. 2000\nD. 3000",
                ),
            ],
            "p2": [
                DraftBlock(
                    kind="question",
                    label="3",
                    text="3. 跨页延续的第3题？\nA. 对\nB. 错\nC. 未知\nD. 都不对",
                ),
            ],
        }
    )
    solver = _FakeSolver()
    solver_warmups = 0

    def _solver_factory():
        nonlocal solver_warmups
        solver_warmups += 1
        return solver, lambda: None

    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=store,
        exam_cfg=ExamConfig(auto_switch_after_ocr=True),
        ocr_backend_name="vlm",
        ocr_factory=lambda _kind: ocr,
        solver_factory=_solver_factory,
        service_manager=svc,
        llm_profile_name="qwen4-text",
        llm_model="qwen4-35b-a3b",
        solver_text_service="solver_llm",
    )
    try:
        # 1. Batch upload with natural filename sorting (p10 after p2 after p1).
        raw = _png_bytes()
        session.add_images([("p2.png", raw), ("p1.png", raw)])
        snap = session.snapshot()
        assert [im["filename"] for im in snap["images"]] == ["p1.png", "p2.png"]

        # 2. Start batch OCR -> OCR finishes all pages -> auto-switches to pure-text solver even with 0 confirmed!
        session.start_ocr_batch()
        _wait_until(lambda: session.snapshot()["phase"] == "solving")

        snap = session.snapshot()
        assert snap["solver_ready"] is True
        assert solver_warmups == 1
        # Verify OCR GPU service was stopped before pure-text solver started.
        assert svc.actions == [
            ("start", "ocr_vlm"),
            ("stop", "ocr_vlm"),
            ("start", "solver_llm"),
        ]
        # Verify continuous stream order and cross-page inheritance of C1 on Q3.
        assert [(e["kind"], e["id"]) for e in snap["stream_order"]] == [
            ("context", "C1"),
            ("question", "Q1"),
            ("question", "Q2"),
            ("question", "Q3"),
        ]
        assert snap["items"]["Q1"]["context_id"] == "C1"
        assert snap["items"]["Q2"]["context_id"] == "C1"
        assert snap["items"]["Q3"]["context_id"] == "C1"

        # 3. Unbind Q3 so it becomes standalone; confirm Q1 and Q3.
        session.update_item("Q3", context_id=None)
        session.confirm_item("Q1")
        session.confirm_item("Q3")
        _wait_until(
            lambda: session.snapshot()["items"]["Q1"]["status"] == "done"
            and session.snapshot()["items"]["Q3"]["status"] == "done"
        )

        # Verify clean single-block prompt composition & zero cross-question contamination.
        assert len(solver.prompts) == 2
        assert "【共享材料】" in solver.prompts[0]
        assert "int m = 599, n = 799;" in solver.prompts[0]
        assert "线程块数量" in solver.prompts[0]
        assert "【共享材料】" not in solver.prompts[1]
        assert "跨页延续的第3题" in solver.prompts[1]
        assert "线程块数量" not in solver.prompts[1]

        # 4. Edit shared context C1 -> Q1 (done) turns stale WITHOUT auto-rerunning; Q2 (draft) uses new C1.
        session.update_context("C1", content="UPDATED_CODE: int m = 600, n = 800;")
        snap = session.snapshot()
        assert snap["contexts"]["C1"]["version"] == 2
        assert snap["items"]["Q1"]["stale"] is True
        assert snap["items"]["Q1"]["status"] == "done"
        assert snap["items"]["Q3"]["stale"] is False
        assert len(solver.prompts) == 2  # No blind auto-rerun!

        # 5. Manually rerun stale items for C1 and confirm Q2 -> both get UPDATED_CODE and pick "A".
        requeued = session.rerun_context_items("C1", only_stale=True)
        assert requeued == ["Q1"]
        session.confirm_item("Q2")
        _wait_until(
            lambda: session.snapshot()["items"]["Q1"]["status"] == "done"
            and session.snapshot()["items"]["Q2"]["status"] == "done"
            and session.snapshot()["items"]["Q1"]["stale"] is False
        )
        snap = session.snapshot()
        assert snap["items"]["Q1"]["result"]["pick"] == "A"
        assert snap["items"]["Q2"]["result"]["pick"] == "A"

        # 6. Export answers and valid benchmark JSONL.
        txt = session.export_answers("txt")
        md = session.export_answers("md")
        jsonl = session.export_benchmark()
        assert "Q1 (1): A" in txt
        assert "# 考场答题卡" in md
        bench_file = tmp_path / "exported.jsonl"
        bench_file.write_text(jsonl, encoding="utf-8")
        loaded_bench = load_benchmark(bench_file)
        assert [b.id for b in loaded_bench] == ["Q1", "Q2", "Q3"]
        assert loaded_bench[0].answer == "A"
        assert "UPDATED_CODE" in loaded_bench[0].question
    finally:
        session.close()

    # 7. Resume persisted session from disk.
    resumed = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_1"),
        exam_cfg=ExamConfig(),
        ocr_backend_name="vlm",
        ocr_factory=lambda _k: ocr,
        solver_factory=lambda: (solver, lambda: None),
        service_manager=_FakeServiceManager(),
        solver_text_service="solver_llm",
        resumed=True,
    )
    try:
        rsnap = resumed.snapshot()
        assert len(rsnap["images"]) == 2
        assert rsnap["contexts"]["C1"]["version"] == 2
        assert rsnap["items"]["Q1"]["result"]["pick"] == "A"
        assert rsnap["items"]["Q3"]["context_id"] is None
    finally:
        resumed.close()


def test_stream_merge_split_and_convert(tmp_path: Path) -> None:
    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_edit"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: _FakeOcrBackend({}, service_name=""),
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
    )
    try:
        q1 = session.create_item(text="1. Cross-page stem?")
        q2 = session.create_item(text="A. One\nB. Two\nC. Three\nD. Four")
        merged = session.merge_with_previous("question", q2["id"])
        assert merged == {"kind": "question", "id": q1["id"]}
        snap = session.snapshot()
        assert q2["id"] not in snap["items"]
        assert "D. Four" in snap["items"][q1["id"]]["text"]
        assert snap["items"][q1["id"]]["parse_warnings"] == []

        # Convert question into context and back.
        conv = session.convert_entry_kind("question", q1["id"])
        assert conv["kind"] == "context"
        cid = conv["id"]
        back = session.convert_entry_kind("context", cid)
        assert back["kind"] == "question"

        # Split one question into two at offset.
        target_id = back["id"]
        full_text = "1. First?\nA. 1\nB. 2\n\n2. Second?\nA. 3\nB. 4"
        session.update_item(target_id, text=full_text)
        split_at = full_text.index("2. Second?")
        created = session.split_item(target_id, split_at)
        snap = session.snapshot()
        assert "First?" in snap["items"][target_id]["text"]
        assert "Second?" in snap["items"][created["id"]]["text"]
    finally:
        session.close()


def test_question_review_warns_only_for_non_choice_runs_inside_choice_sections(tmp_path: Path) -> None:
    session = _make_review_session(tmp_path, "run_review_sequence")
    choice = lambda n: f"{n}. 哪项正确？\nA. 一\nB. 二\nC. 三\nD. 四"
    try:
        ids = [
            session.create_item(text=text)["id"]
            for text in [
                choice(1),
                "2. 请简述概念。",
                "3. 请证明结论。",
                choice(4),
                "5. 问答题",
                choice(6),
            ]
        ]

        def flagged() -> set[str]:
            snap = session.snapshot()
            return {qid for qid in ids if _has_missing_option_warning(snap["items"][qid])}

        assert flagged() == {ids[1], ids[2], ids[4]}

        session.update_item(ids[3], text="4. 另一道问答题")
        assert flagged() == {ids[1], ids[2], ids[3], ids[4]}

        session.update_item(ids[5], text="6. 问答题区结束")
        assert flagged() == set()

        session.update_item(ids[0], text="1. 问答题区开始")
        assert flagged() == set()

        session.update_item(ids[1], text=choice(2))
        assert flagged() == set()

        for qid, text in zip(
            ids,
            [choice(1), "2. 请简述仍位于选择题中间", choice(3), "4. 问答题", "5. 问答题", "6. 问答题"],
        ):
            session.update_item(qid, text=text)
        assert flagged() == {ids[1]}

        session.update_item(ids[0], text="1. 问答题")
        session.update_item(ids[1], text="B. 残缺选项")
        session.update_item(ids[2], text="3. 问答题")
        assert flagged() == {ids[1]}
    finally:
        session.close()


def test_question_review_ocr_later_page_refreshes_previous_open_item(tmp_path: Path) -> None:
    ocr = _FakeOcrBackend(
        {
            "p1": [DraftBlock(kind="question", label="1", text="1. 哪项正确？\nA. 一\nB. 二\nC. 三\nD. 四")],
            "p2": [
                DraftBlock(
                    kind="question",
                    label="2",
                    text="2. 暂时无法确定题型",
                    warnings=["CUSTOM_OCR_WARNING", "未检测到完整选项，可能为跨页片段（可向上合并或转为共享材料）"],
                )
            ],
            "p3": [
                DraftBlock(kind="context", label="材料", text="共享材料不打断题目邻接"),
                DraftBlock(kind="question", label="3", text="3. 哪项正确？\nA. 一\nB. 二\nC. 三\nD. 四"),
            ],
        },
        service_name="",
    )
    session = _make_review_session(tmp_path, "run_review_ocr", ocr)
    try:
        session.add_images([("p1.png", _png_bytes()), ("p2.png", _png_bytes())])
        session.start_ocr_batch()
        _wait_until(lambda: session.snapshot()["counts"]["images_done"] == 2)
        snap = session.snapshot()
        assert not _has_missing_option_warning(snap["items"]["Q2"])
        assert "CUSTOM_OCR_WARNING" in snap["items"]["Q2"]["parse_warnings"]

        session.add_images([("p3.png", _png_bytes())])
        session.start_ocr_batch()
        _wait_until(lambda: session.snapshot()["counts"]["images_done"] == 3)
        snap = session.snapshot()
        assert _has_missing_option_warning(snap["items"]["Q2"])
        assert "CUSTOM_OCR_WARNING" in snap["items"]["Q2"]["parse_warnings"]

        before = snap["items"]["Q2"]["parse_warnings"]
        session.update_item("Q2", label="2")
        assert session.snapshot()["items"]["Q2"]["parse_warnings"] == before
    finally:
        session.close()


def test_question_review_structural_edits_and_legacy_resume(tmp_path: Path) -> None:
    session = _make_review_session(tmp_path, "run_review_structural")
    choice = lambda n: f"{n}. 哪项正确？\nA. 一\nB. 二\nC. 三\nD. 四"
    current_id = ""
    try:
        q1 = session.create_item(text=choice(1))["id"]
        q2 = session.create_item(text="2. 中间问答题")["id"]
        q3 = session.create_item(text=choice(3))["id"]
        assert _has_missing_option_warning(session.snapshot()["items"][q2])

        current_id = session.create_item(text="插入问答题", after_entry=("question", q1))["id"]
        snap = session.snapshot()
        assert _has_missing_option_warning(snap["items"][current_id])
        assert _has_missing_option_warning(snap["items"][q2])

        session.delete_item(q2)
        assert _has_missing_option_warning(session.snapshot()["items"][current_id])

        converted = session.convert_entry_kind("question", current_id)
        assert not _has_missing_option_warning(session.snapshot()["items"][q1])
        restored = session.convert_entry_kind("context", converted["id"])
        current_id = restored["id"]
        assert _has_missing_option_warning(session.snapshot()["items"][current_id])

        text = "插入题左半\n插入题右半"
        session.update_item(current_id, text=text)
        right_id = session.split_item(current_id, text.index("插入题右半"))["id"]
        snap = session.snapshot()
        assert _has_missing_option_warning(snap["items"][current_id])
        assert _has_missing_option_warning(snap["items"][right_id])
        session.merge_with_previous("question", right_id)
        assert _has_missing_option_warning(session.snapshot()["items"][current_id])

        session.update_item(current_id, text=choice(2))
        assert not _has_missing_option_warning(session.snapshot()["items"][current_id])
        session.update_item(current_id, text="2. 进入问答题区")
        session.update_item(q3, text="3. 问答题")
        assert not _has_missing_option_warning(session.snapshot()["items"][current_id])
    finally:
        session.close()

    store = ExamStore(tmp_path / "run_review_structural")
    state = store.load_state()
    assert state is not None
    legacy = state["items"][current_id]
    legacy["parse_warnings"] = [
        "未检测到完整选择题选项（A/B/...），可能跨页截断或需人工补充",
        "未检测到完整选项，可能为跨页片段（可向上合并或转为共享材料）",
        "仅检测到 2 个选项（AB），请核对是否漏识别",
        "题干缺失（可能承接上一页末尾，可一键向上合并）",
        "CUSTOM_WARNING",
    ]
    legacy["status"] = "done"
    legacy["result"] = {"answer": "保留答案", "pick": ""}
    store.save_state(state)

    resumed = _make_review_session(tmp_path, "run_review_structural", resumed=True)
    try:
        snap = resumed.snapshot()
        assert snap["items"][current_id]["status"] == "done"
        assert snap["items"][current_id]["result"]["answer"] == "保留答案"
        assert snap["items"][current_id]["parse_warnings"] == [
            "题干缺失（可能承接上一页末尾，可一键向上合并）",
            "CUSTOM_WARNING",
        ]
        resumed.update_item(current_id, label="updated")
        assert resumed.snapshot()["items"][current_id]["parse_warnings"] == [
            "题干缺失（可能承接上一页末尾，可一键向上合并）",
            "CUSTOM_WARNING",
        ]
    finally:
        resumed.close()


def test_pre_binding_scope_range_count_section_break_and_vlm_none(tmp_path: Path) -> None:
    ocr = _FakeOcrBackend(
        {
            "p1": [
                DraftBlock(kind="context", label="代码1", text="根据下列代码回答第 9-10 题\nint a = 1;", scope_range=(9, 10)),
                DraftBlock(kind="question", label="9", text="9. Q9?\nA. 1\nB. 2\nC. 3\nD. 4"),
                DraftBlock(kind="question", label="10", text="10. Q10?\nA. 1\nB. 2\nC. 3\nD. 4"),
                DraftBlock(kind="question", label="11", text="11. 超出范围独立题?\nA. 1\nB. 2\nC. 3\nD. 4"),
                DraftBlock(kind="question", label="12", text="12. 后续独立题?\nA. 1\nB. 2\nC. 3\nD. 4"),
            ],
            "p2": [
                DraftBlock(kind="context", label="代码2", text="阅读下面材料回答以下 2 题\nint b = 2;", scope_count=2),
                DraftBlock(kind="question", label="13", text="13. Q13?\nA. 1\nB. 2\nC. 3\nD. 4"),
                DraftBlock(kind="question", label="14", text="14. Q14?\nA. 1\nB. 2\nC. 3\nD. 4"),
                DraftBlock(kind="question", label="15", text="15. 第3题自动解绑?\nA. 1\nB. 2\nC. 3\nD. 4"),
            ],
            "p3": [
                DraftBlock(kind="context", label="代码3", text="int c = 3;"),
                DraftBlock(kind="question", label="16", text="16. 依赖代码3?\nA. 1\nB. 2\nC. 3\nD. 4", uses_context="current"),
                DraftBlock(kind="question", label="17", text="17. VLM判定独立题?\nA. 1\nB. 2\nC. 3\nD. 4", uses_context="none"),
                DraftBlock(kind="question", label="18", text="18. 紧跟独立题也不误挂?\nA. 1\nB. 2\nC. 3\nD. 4"),
            ],
        },
        service_name="",
    )
    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_scope"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: ocr,
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
    )
    try:
        raw = _png_bytes()
        session.add_images([("p1.png", raw), ("p2.png", raw), ("p3.png", raw)])
        session.start_ocr_batch()
        _wait_until(lambda: session.snapshot()["counts"]["images_done"] == 3)

        items = session.snapshot()["items"]
        # Range 9-10 -> Q1(9), Q2(10) bound to C1; Q3(11), Q4(12) unbound!
        assert items["Q1"]["context_id"] == "C1"
        assert items["Q1"]["binding_source"] == "scope"
        assert items["Q2"]["context_id"] == "C1"
        assert items["Q3"]["context_id"] is None
        assert items["Q4"]["context_id"] is None

        # Count 2 -> Q5(13), Q6(14) bound to C2; Q7(15) unbound!
        assert items["Q5"]["context_id"] == "C2"
        assert items["Q6"]["context_id"] == "C2"
        assert items["Q7"]["context_id"] is None

        # VLM uses_context="none" on Q9(17) clears active context so Q10(18) also stays unbound!
        assert items["Q8"]["context_id"] == "C3"
        assert items["Q9"]["context_id"] is None
        assert items["Q10"]["context_id"] is None
    finally:
        session.close()


def test_forward_cascade_unbind_respects_boundaries_and_supports_undo(tmp_path: Path) -> None:
    ocr = _FakeOcrBackend(
        {
            "p1": [
                DraftBlock(kind="context", label="C1", text="shared code"),
                *[
                    DraftBlock(
                        kind="question",
                        label=str(i),
                        text=f"{i}. Q{i}?\nA. 1\nB. 2\nC. 3\nD. 4",
                    )
                    for i in range(1, 11)
                ],
            ],
            "p2": [
                DraftBlock(kind="question", label="11", text="11. Later page?\nA. 1\nB. 2\nC. 3\nD. 4"),
            ],
        },
        service_name="",
    )
    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_cascade"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: ocr,
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
    )
    try:
        raw = _png_bytes()
        session.add_images([("p1.png", raw)])
        session.start_ocr_batch()
        _wait_until(lambda: session.snapshot()["counts"]["images_done"] == 1)

        # Confirm Q8 as queued to verify cascade stops before non-draft items!
        session.confirm_item("Q8")

        # User unbinds Q4 -> Q5, Q6, Q7 cascade to None, stopping before queued Q8!
        info = session.set_item_context("Q4", None, cascade=True)
        assert info["old_context_id"] == "C1"
        assert info["new_context_id"] is None
        assert info["cascaded_ids"] == ["Q5", "Q6", "Q7"]

        snap = session.snapshot()
        assert snap["items"]["Q3"]["context_id"] == "C1"
        assert snap["items"]["Q4"]["context_id"] is None
        assert snap["items"]["Q4"]["binding_source"] == "manual"
        assert snap["items"]["Q5"]["context_id"] is None
        assert snap["items"]["Q7"]["context_id"] is None
        assert snap["items"]["Q8"]["context_id"] == "C1"  # Queued item untouched!
        assert snap["active_context_id"] is None  # Trailing active context cleared!

        # Newly OCR'd page 2 must NOT auto-attach to C1 after active context was cleared.
        session.add_images([("p2.png", raw)])
        session.start_ocr_batch()
        _wait_until(lambda: session.snapshot()["counts"]["images_done"] == 2)
        assert session.snapshot()["items"]["Q11"]["context_id"] is None

        # 1-click Undo ("仅改 Q4") restores Q5-Q7 back to C1 while keeping Q4 unbound.
        session.bind_items_batch(
            info["cascaded_ids"],
            info["old_context_id"],
            binding_source="auto",
            restore_active_context_id=info["previous_active_context_id"],
        )
        snap2 = session.snapshot()
        assert snap2["items"]["Q4"]["context_id"] is None
        assert snap2["items"]["Q5"]["context_id"] == "C1"
        assert snap2["items"]["Q6"]["context_id"] == "C1"
        assert snap2["items"]["Q7"]["context_id"] == "C1"
    finally:
        session.close()



class _MultimodalFakeSolver:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[Path]]] = []

    def solve(
        self,
        question_text: str,
        *,
        images: list[Path] | None = None,
        stream: bool = True,
        on_event=None,
    ) -> SolveResult:
        imgs = list(images or [])
        self.calls.append((question_text, imgs))
        pick = "A" if imgs else "B"
        return SolveResult(
            status="done",
            answer=f"最终答案 {pick}",
            pick=pick,
            elapsed_sec=0.08,
        )


class _CropAwareFakeOcr(_FakeOcrBackend):
    def recognize_crop(self, image_path: Path, *, hint: str = "") -> str:
        return f"VLM_CROP_TEXT({image_path.name})"


def test_global_context_cross_page_stitching_crops_and_vision_service_switch(tmp_path: Path) -> None:
    store = ExamStore(tmp_path / "run_vision")
    svc = FakeServiceManager()
    ocr = _CropAwareFakeOcr(
        {
            "p1": [
                DraftBlock(kind="context", label="考生须知", text="默认 Warp=32", is_global=True),
                DraftBlock(kind="question", label="1", text="1. 独立题？\nA. 1\nB. 2\nC. 3\nD. 4"),
                DraftBlock(kind="context", label="【参考材料一】CFG", text="如下控制流图", has_figure=True),
                DraftBlock(kind="question", label="2", text="2. 跨页题？\nA. 一\nB. 二"),
            ],
            "p2": [
                DraftBlock(kind="question", label="", text="C. 三\nD. 四"),
            ],
        },
        service_name="",
    )
    solver = _MultimodalFakeSolver()

    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=store,
        exam_cfg=ExamConfig(auto_switch_after_ocr=True),
        ocr_backend_name="cpu",
        ocr_factory=lambda kind: _CropAwareFakeOcr({}, service_name="solver_vlm") if kind == "vlm" else ocr,
        solver_factory=lambda: (solver, lambda: None),
        service_manager=svc,
        solver_text_service="solver_llm",
        vision_service="solver_vlm",
    )
    try:
        raw = _png_bytes()
        session.add_images([("p1.png", raw), ("p2.png", raw)])
        session.start_ocr_batch()
        _wait_until(lambda: session.snapshot()["phase"] == "solving")

        snap = session.snapshot()
        # Global C1 did NOT hijack Q1; Q2 auto-stitched page 2's C/D options!
        assert snap["contexts"]["C1"]["is_global"] is True
        assert snap["items"]["Q1"]["context_id"] is None
        assert snap["items"]["Q2"]["context_id"] == "C2"
        assert "D. 四" in snap["items"]["Q2"]["text"]
        assert snap["items"]["Q2"]["source_image_ids"] == ["img_001", "img_002"]
        assert snap["items"]["Q2"]["parse_warnings"] == []
        # Initially 0 crops -> auto mode started pure-text solver_llm!
        assert snap["active_solver_service"] == "solver_llm"

        # Solve pure-text Q1 first -> uses solver_llm, gets global note, no images.
        session.confirm_item("Q1")
        _wait_until(lambda: session.snapshot()["items"]["Q1"]["status"] == "done")
        assert "【试卷通用约定】" in solver.calls[0][0]
        assert "默认 Warp=32" in solver.calls[0][0]
        assert solver.calls[0][1] == []
        assert session.snapshot()["items"]["Q1"]["result"]["pick"] == "B"

        # Now user crops CFG diagram on img_001 and attaches to C2 -> Q2 becomes needs_vision=True!
        crop = session.attach_crop(
            "img_001",
            [0.1, 0.2, 0.7, 0.5],
            target_kind="context",
            target_id="C2",
            label="CFG图",
        )
        assert crop["id"] == "crop_001"
        assert session.snapshot()["items"]["Q2"]["needs_vision"] is True

        # Confirm Q2 -> auto mode seamlessly switches solver_llm -> solver_vlm and passes crop image!
        session.confirm_item("Q2")
        _wait_until(lambda: session.snapshot()["items"]["Q2"]["status"] == "done")
        assert session.snapshot()["active_solver_service"] == "solver_vlm"
        assert ("stop", "solver_llm") in svc.actions
        assert ("start", "solver_vlm") in svc.actions
        assert len(solver.calls[1][1]) == 1
        assert solver.calls[1][1][0].name == "crop_001.jpg"
        assert session.snapshot()["items"]["Q2"]["result"]["used_vision"] is True
        assert session.snapshot()["items"]["Q2"]["result"]["pick"] == "A"

        # On-demand VLM crop OCR on Q1 replaces text and marks Q1 stale because crop was attached!
        res_ocr = session.ocr_crop_region(
            "img_001",
            [0.05, 0.05, 0.8, 0.4],
            target_kind="question",
            target_id="Q1",
            mode="replace",
            attach_crop=True,
        )
        assert res_ocr["attached"] is True
        assert "VLM_CROP_TEXT" in session.snapshot()["items"]["Q1"]["text"]
        assert session.snapshot()["items"]["Q1"]["stale"] is True
        assert not _has_missing_option_warning(session.snapshot()["items"]["Q1"])

        session.ocr_crop_region(
            "img_001",
            [0.05, 0.05, 0.8, 0.4],
            target_kind="question",
            target_id="Q1",
            mode="append",
            attach_crop=False,
        )
        assert not _has_missing_option_warning(session.snapshot()["items"]["Q1"])
    finally:
        session.close()


def test_confirm_through_queues_preceding_drafts_in_order(tmp_path: Path) -> None:
    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_confirm_through"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: _FakeOcrBackend({}, service_name=""),
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
    )
    try:
        q1 = session.create_item(text="1. First?\nA. 1\nB. 2")["id"]
        q_empty = session.create_item(text="   ")["id"]
        q2 = session.create_item(text="2. Second?\nA. 1\nB. 2")["id"]
        q3 = session.create_item(text="3. Third?\nA. 1\nB. 2")["id"]
        q4 = session.create_item(text="4. Fourth?\nA. 1\nB. 2")["id"]

        # Confirm Q3 -> Q1, Q2, Q3 queued in order; empty draft skipped; Q4 remains draft.
        item, confirmed = session.confirm_through(q3)
        assert item["id"] == q3
        assert item["status"] == "queued"
        assert confirmed == [q1, q2, q3]

        snap = session.snapshot()
        assert snap["items"][q1]["status"] == "queued"
        assert snap["items"][q_empty]["status"] == "draft"
        assert snap["items"][q2]["status"] == "queued"
        assert snap["items"][q3]["status"] == "queued"
        assert snap["items"][q4]["status"] == "draft"
        assert (
            snap["items"][q1]["queue_seq"]
            < snap["items"][q2]["queue_seq"]
            < snap["items"][q3]["queue_seq"]
        )
    finally:
        session.close()


def test_live_reasoning_delta_streamed_via_events(tmp_path: Path) -> None:
    class _ReasoningStreamSolver:
        def solve(self, question_text: str, *, stream: bool = True, on_event=None) -> SolveResult:
            if on_event is not None:
                on_event({"event": "delta", "type": "reasoning", "text": "Step 1: check options. "})
                on_event({"event": "delta", "type": "reasoning", "text": "Step 2: choose B."})
                on_event({"event": "delta", "type": "content", "text": "## 关键依据\n\n最终答案 B"})
            return SolveResult(
                status="done",
                answer="## 关键依据\n\n最终答案 B",
                pick="B",
                reasoning="Step 1: check options. Step 2: choose B.",
                elapsed_sec=0.05,
            )

    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_live_reasoning"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: _FakeOcrBackend({}, service_name=""),
        solver_factory=lambda: (_ReasoningStreamSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
    )
    sub_q = session.subscribe()
    try:
        qid = session.create_item(text="1. Test?\nA. 1\nB. 2")["id"]
        session.trigger_switch_to_solver()
        _wait_until(lambda: session.snapshot()["phase"] == "solving")
        session.confirm_item(qid)
        _wait_until(lambda: session.snapshot()["items"][qid]["status"] == "done")

        events: list[dict[str, Any]] = []
        while not sub_q.empty():
            events.append(sub_q.get_nowait())

        reasoning_deltas = [
            ev["text"]
            for ev in events
            if ev.get("event") == "solve_delta" and ev.get("type") == "reasoning"
        ]
        content_deltas = [
            ev["text"]
            for ev in events
            if ev.get("event") == "solve_delta" and ev.get("type") == "content"
        ]
        assert "".join(reasoning_deltas) == "Step 1: check options. Step 2: choose B."
        assert "## 关键依据" in "".join(content_deltas)
        assert session.snapshot()["live_reasoning_text"] == ""
    finally:
        session.unsubscribe(sub_q)
        session.close()


def test_engine_affinity_batches_matching_items_and_switches_back_to_text(tmp_path: Path) -> None:
    svc = FakeServiceManager()
    order_log: list[tuple[str, str, bool]] = []

    class _TaggedSolver:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def solve(
            self,
            question_text: str,
            *,
            images: list[Path] | None = None,
            stream: bool = True,
            on_event=None,
        ) -> SolveResult:
            imgs = list(images or [])
            # Extract question tag ("T1", "V1", etc.) from prompt
            marker = next((tok for tok in ("V1", "V2", "V3", "T1", "T2", "T3", "T4") if tok in question_text), "?")
            order_log.append((marker, self.tag, bool(imgs)))
            return SolveResult(status="done", answer="最终答案 A", pick="A", elapsed_sec=0.01)

    text_solver = _TaggedSolver("text")
    vision_solver = _TaggedSolver("vision")

    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_affinity"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: _FakeOcrBackend({}, service_name=""),
        solver_factory=lambda: (text_solver, vision_solver, lambda: None),
        service_manager=svc,
        solver_text_service="solver_llm",
        vision_service="solver_vlm",
    )
    try:
        added = session.add_images([("p1.png", _png_bytes())])
        img_id = added[0]["id"]

        # Queue mixed order BEFORE starting solver: V1, T1, V2, T2
        q_v1 = session.create_item(text="1. V1?\nA. 1\nB. 2")["id"]
        q_t1 = session.create_item(text="2. T1?\nA. 1\nB. 2")["id"]
        q_v2 = session.create_item(text="3. V2?\nA. 1\nB. 2")["id"]
        q_t2 = session.create_item(text="4. T2?\nA. 1\nB. 2")["id"]
        session.attach_crop(img_id, [0.1, 0.1, 0.4, 0.4], target_kind="question", target_id=q_v1)
        session.attach_crop(img_id, [0.1, 0.1, 0.4, 0.4], target_kind="question", target_id=q_v2)

        session.confirm_batch([q_v1, q_t1, q_v2, q_t2])
        session.trigger_switch_to_solver()
        _wait_until(
            lambda: all(
                session.snapshot()["items"][qid]["status"] == "done"
                for qid in (q_v1, q_t1, q_v2, q_t2)
            )
        )

        # Text engine starts first -> drains T1, T2 before switching ONCE to solver_vlm for V1, V2!
        assert order_log == [
            ("T1", "text", False),
            ("T2", "text", False),
            ("V1", "vision", True),
            ("V2", "vision", True),
        ]
        assert session.snapshot()["active_solver_service"] == "solver_vlm"

        # Now solver_vlm is active! Enqueue T3, V3, T4 -> drains V3 on solver_vlm FIRST,
        # then switches BACK to solver_llm to solve T3 and T4!
        q_t3 = session.create_item(text="5. T3?\nA. 1\nB. 2")["id"]
        q_v3 = session.create_item(text="6. V3?\nA. 1\nB. 2")["id"]
        q_t4 = session.create_item(text="7. T4?\nA. 1\nB. 2")["id"]
        session.attach_crop(img_id, [0.1, 0.1, 0.4, 0.4], target_kind="question", target_id=q_v3)
        session.confirm_batch([q_t3, q_v3, q_t4])
        _wait_until(
            lambda: all(
                session.snapshot()["items"][qid]["status"] == "done"
                for qid in (q_t3, q_v3, q_t4)
            )
        )

        assert order_log[4:] == [
            ("V3", "vision", True),
            ("T3", "text", False),
            ("T4", "text", False),
        ]
        assert session.snapshot()["active_solver_service"] == "solver_llm"
        # Verify minimal service switches: start llm -> (stop llm, start vlm) -> (stop vlm, start llm).
        assert svc.actions == [
            ("start", "solver_llm"),
            ("stop", "solver_llm"),
            ("start", "solver_vlm"),
            ("stop", "solver_vlm"),
            ("start", "solver_llm"),
        ]
    finally:
        session.close()


def _make_text_pdf_bytes(page_texts: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for text in page_texts:
            page = doc.new_page(width=595, height=842)
            page.insert_textbox(pymupdf.Rect(50, 50, 545, 760), text, fontsize=12)
        return doc.tobytes()
    finally:
        doc.close()


def _make_mixed_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    try:
        p1 = doc.new_page(width=595, height=842)
        p1.insert_textbox(
            pymupdf.Rect(50, 50, 545, 760),
            (
                "1. In CUDA GPU architecture, how many threads execute in lockstep within a single warp?\n"
                "A. 16 threads per warp\n"
                "B. 32 threads per warp\n"
                "C. 64 threads per warp\n"
                "D. 128 threads per warp\n"
            ),
            fontsize=12,
        )
        p2 = doc.new_page(width=595, height=842)
        p2.insert_image(p2.rect, stream=_png_bytes((400, 300)))
        return doc.tobytes()
    finally:
        doc.close()


def test_mixed_pdf_direct_parse_and_ocr_fallback(tmp_path: Path) -> None:
    store = ExamStore(tmp_path / "run_mixed_pdf")
    svc = _FakeServiceManager()
    ocr = _FakeOcrBackend(
        {
            "p002": [
                DraftBlock(
                    kind="question",
                    label="2",
                    text="2. 扫描页回退 OCR 识别题？\nA. 甲\nB. 乙\nC. 丙\nD. 丁",
                ),
            ],
        },
        service_name="ocr_vlm",
    )
    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=store,
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="vlm",
        ocr_factory=lambda _k: ocr,
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=svc,
        solver_text_service="solver_llm",
    )
    try:
        added = session.add_images([("mixed.pdf", _make_mixed_pdf_bytes())])
        assert len(added) == 2
        assert added[0]["filename"] == "mixed.pdf [P1]"
        assert added[0]["source_kind"] == "pdf_page"
        assert added[0]["pdf_page_index"] == 0
        assert added[0]["pdf_has_text"] is True
        assert added[0]["pdf_path"].startswith("pdfs/pdf_001_")
        assert added[1]["filename"] == "mixed.pdf [P2]"
        assert added[1]["source_kind"] == "pdf_page"
        assert added[1]["pdf_page_index"] == 1
        assert added[1]["pdf_has_text"] is False
        assert added[1]["pdf_path"] == added[0]["pdf_path"]
        assert (store.root / added[0]["pdf_path"]).is_file()

        session.start_ocr_batch()
        _wait_until(lambda: session.snapshot()["counts"]["images_done"] == 2)

        snap = session.snapshot()
        by_id = {im["id"]: im for im in snap["images"]}
        assert by_id["img_001"]["backend"] == "pdf_text"
        assert by_id["img_001"]["parser"] == "pymupdf_rules"
        assert by_id["img_001"]["pdf_has_text"] is True
        assert by_id["img_002"]["backend"] != "pdf_text"
        assert by_id["img_002"]["pdf_has_text"] is False

        # OCR backend must NOT be called for Page 1, and MUST be called ONLY for Page 2.
        assert len(ocr.calls) == 1
        assert "p002" in ocr.calls[0]

        all_q_texts = [it["text"] for it in snap["items"].values()]
        assert any("warp" in t.lower() for t in all_q_texts)
        assert any("扫描页回退 OCR 识别题" in t for t in all_q_texts)
    finally:
        session.close()


def test_pure_text_pdf_vlm_mode_skips_ocr_gpu_and_auto_switches_to_solver(tmp_path: Path) -> None:
    store = ExamStore(tmp_path / "run_pure_text_pdf")
    svc = _FakeServiceManager()
    ocr_factory_calls = 0
    ocr = _FakeOcrBackend({}, service_name="ocr_vlm")

    def _ocr_factory(_kind: str) -> _FakeOcrBackend:
        nonlocal ocr_factory_calls
        ocr_factory_calls += 1
        return ocr

    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=store,
        exam_cfg=ExamConfig(auto_switch_after_ocr=True),
        ocr_backend_name="vlm",
        ocr_factory=_ocr_factory,
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=svc,
        solver_text_service="solver_llm",
    )
    try:
        pdf_bytes = _make_text_pdf_bytes(
            [
                (
                    "1. Which memory space on a CUDA GPU is shared among all threads in the same block?\n"
                    "A. Local memory\n"
                    "B. Shared memory\n"
                    "C. Register file\n"
                    "D. Constant cache\n"
                ),
                (
                    "2. What is the maximum number of threads per thread block on standard compute capability 8.0 GPUs?\n"
                    "A. 256\n"
                    "B. 512\n"
                    "C. 1024\n"
                    "D. 2048\n"
                ),
            ]
        )
        session.add_images([("pure_text.pdf", pdf_bytes)])
        session.start_ocr_batch()
        _wait_until(lambda: session.snapshot()["phase"] == "solving")

        snap = session.snapshot()
        assert snap["solver_ready"] is True
        assert snap["counts"]["images_done"] == 2
        assert all(im["backend"] == "pdf_text" for im in snap["images"])
        assert ocr_factory_calls == 0
        assert ocr.calls == []
        # ocr_vlm GPU service is NEVER started; directly switches to solver_llm.
        assert svc.actions == [("start", "solver_llm")]

        # Adding another pure-text PDF during solving runs directly without pausing solving or starting ocr_vlm.
        extra_pdf = _make_text_pdf_bytes(
            [
                (
                    "3. Which synchronization primitive synchronizes all threads within a single CUDA thread block?\n"
                    "A. __syncthreads()\n"
                    "B. cudaDeviceSynchronize()\n"
                    "C. atomicAdd()\n"
                    "D. __threadfence_system()\n"
                ),
            ]
        )
        session.add_images([("extra.pdf", extra_pdf)])
        session.start_ocr_batch()
        _wait_until(lambda: session.snapshot()["counts"]["images_done"] == 3)

        snap2 = session.snapshot()
        assert snap2["phase"] == "solving"
        assert ocr_factory_calls == 0
        assert svc.actions == [("start", "solver_llm")]
    finally:
        session.close()


def test_pdf_crop_delete_lifecycle_and_resume_preserves_metadata(tmp_path: Path) -> None:
    session_dir = tmp_path / "run_pdf_lifecycle"
    store = ExamStore(session_dir)
    pdf_bytes = _make_text_pdf_bytes(
        [
            (
                "1. Consider a CUDA kernel launched with 4 blocks of 256 threads each. How many total threads run?\n"
                "A. 256\n"
                "B. 512\n"
                "C. 1024\n"
                "D. 2048\n"
            ),
            (
                "2. Which cache on modern GPUs is dedicated per streaming multiprocessor for read-only uniform loads?\n"
                "A. Constant cache\n"
                "B. Host page cache\n"
                "C. L3 victim buffer\n"
                "D. TLB shootdown queue\n"
            ),
        ]
    )
    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=store,
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="vlm",
        ocr_factory=lambda _k: _FakeOcrBackend({}, service_name="ocr_vlm"),
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
        solver_text_service="solver_llm",
    )
    try:
        with pytest.raises(ValueError, match="不支持的文件格式"):
            session.add_images([("notes.txt", b"plain text content")])

        added = session.add_images([("exam_doc.pdf", pdf_bytes)])
        assert len(added) == 2
        pdf_rel = added[0]["pdf_path"]
        pdf_abs = store.root / pdf_rel
        assert pdf_abs.is_file()

        session.start_ocr_batch()
        _wait_until(lambda: session.snapshot()["counts"]["images_done"] == 2)

        snap = session.snapshot()
        first_qid = next(iter(snap["items"]))
        crop = session.attach_crop(
            "img_001",
            [0.1, 0.1, 0.5, 0.4],
            target_kind="question",
            target_id=first_qid,
            label="PDF插图",
        )
        assert crop["id"] == "crop_001"
        assert (store.root / crop["stored_path"]).is_file()
        assert session.snapshot()["items"][first_qid]["needs_vision"] is True
    finally:
        session.close()

    # Resume persisted session and verify all PDF page metadata & crops survive intact.
    resumed = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(session_dir),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="vlm",
        ocr_factory=lambda _k: _FakeOcrBackend({}, service_name="ocr_vlm"),
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
        solver_text_service="solver_llm",
        resumed=True,
    )
    try:
        rsnap = resumed.snapshot()
        assert len(rsnap["images"]) == 2
        by_id = {im["id"]: im for im in rsnap["images"]}
        assert by_id["img_001"]["source_kind"] == "pdf_page"
        assert by_id["img_001"]["pdf_path"] == pdf_rel
        assert by_id["img_001"]["pdf_page_index"] == 0
        assert by_id["img_001"]["pdf_has_text"] is True
        assert by_id["img_001"]["backend"] == "pdf_text"
        assert by_id["img_001"]["parser"] == "pymupdf_rules"
        assert by_id["img_002"]["source_kind"] == "pdf_page"
        assert by_id["img_002"]["pdf_path"] == pdf_rel
        assert by_id["img_002"]["pdf_page_index"] == 1
        assert by_id["img_002"]["pdf_has_text"] is True
        assert rsnap["items"][first_qid]["needs_vision"] is True
        assert resumed._next_pdf_num == 2

        img1_abs = resumed.store.resolve_image_path(by_id["img_001"]["stored_path"])
        img2_abs = resumed.store.resolve_image_path(by_id["img_002"]["stored_path"])

        # Deleting a single page removes its rendered image but keeps the shared pdfs/ file.
        resumed.remove_image("img_001")
        assert not img1_abs.exists()
        assert pdf_abs.is_file()

        # Deleting the last page referencing the PDF removes the pdfs/ file as well.
        resumed.remove_image("img_002")
        assert not img2_abs.exists()
        assert not pdf_abs.exists()
    finally:
        resumed.close()


def test_direct_pdf_not_blocked_by_leading_queued_ocr_during_solving(tmp_path: Path) -> None:
    session_dir = tmp_path / "run_pdf_hol"
    initial = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(session_dir),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="vlm",
        ocr_factory=lambda _k: _FakeOcrBackend({}, service_name="ocr_vlm"),
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
        solver_text_service="solver_llm",
    )
    try:
        initial.add_images([("scan.png", _png_bytes())])
    finally:
        initial.close()

    # Simulate an interrupted OCR page persisted as ocr_running -> resume restores it to queued_ocr.
    store = ExamStore(session_dir)
    state = store.load_state()
    assert state is not None
    state["images"]["img_001"]["status"] = "ocr_running"
    store.save_state(state)

    svc = _FakeServiceManager()
    ocr_factory_calls = 0

    def _ocr_factory(_kind: str) -> _FakeOcrBackend:
        nonlocal ocr_factory_calls
        ocr_factory_calls += 1
        return _FakeOcrBackend({}, service_name="ocr_vlm")

    resumed = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=store,
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="vlm",
        ocr_factory=_ocr_factory,
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=svc,
        solver_text_service="solver_llm",
        resumed=True,
    )
    try:
        resumed.trigger_switch_to_solver()
        _wait_until(lambda: resumed.snapshot()["phase"] == "solving")

        pdf_bytes = _make_text_pdf_bytes(
            [
                (
                    "1. Which CUDA qualifier declares a kernel function invoked from host and executed on device?\n"
                    "A. __device__\n"
                    "B. __global__\n"
                    "C. __host__\n"
                    "D. __shared__\n"
                ),
            ]
        )
        added = resumed.add_images([("later.pdf", pdf_bytes)])
        assert len(added) == 1
        pdf_img_id = added[0]["id"]

        # Queue the trailing direct-parse PDF page while leading img_001 remains queued_ocr.
        resumed.start_ocr_batch()
        _wait_until(
            lambda: any(
                im["id"] == pdf_img_id and im["status"] == "done"
                for im in resumed.snapshot()["images"]
            )
        )

        snap = resumed.snapshot()
        by_id = {im["id"]: im for im in snap["images"]}
        assert by_id["img_001"]["status"] == "queued_ocr"
        assert by_id[pdf_img_id]["status"] == "done"
        assert by_id[pdf_img_id]["backend"] == "pdf_text"
        assert by_id[pdf_img_id]["parser"] == "pymupdf_rules"
        assert snap["phase"] == "solving"
        assert ocr_factory_calls == 0
        assert svc.actions == [("start", "solver_llm")]
    finally:
        resumed.close()


def test_encrypted_pdf_decrypted_persisted_and_resumed_without_password(tmp_path: Path) -> None:
    import pymupdf
    import pytest
    from tome.ocr import PdfPasswordRequiredError

    doc = pymupdf.open()
    p = doc.new_page(width=595, height=842)
    p.insert_text(
        (50, 72),
        "1. Encrypted exam question about GPU shared memory banks?\n"
        "A. 16 banks\n"
        "B. 32 banks\n"
        "C. 64 banks\n"
        "D. 128 banks\n",
        fontsize=11,
    )
    enc_bytes = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="open123",
        owner_pw="owner456",
    )
    doc.close()

    session_dir = tmp_path / "run_enc_pdf"
    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(session_dir),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: _FakeOcrBackend({}, service_name=""),
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
    )
    try:
        with pytest.raises(PdfPasswordRequiredError) as e_req:
            session.add_images([("secret_exam.pdf", enc_bytes)])
        assert e_req.value.wrong_password is False
        assert e_req.value.filename == "secret_exam.pdf"

        with pytest.raises(PdfPasswordRequiredError) as e_wrong:
            session.add_images([("secret_exam.pdf", enc_bytes)], pdf_password="bad")
        assert e_wrong.value.wrong_password is True

        added = session.add_images([("secret_exam.pdf", enc_bytes)], pdf_password="open123")
        assert len(added) == 1
        assert added[0]["source_kind"] == "pdf_page"
        assert added[0]["pdf_has_text"] is True

        # Stored PDF on disk is decrypted and password is NOT saved anywhere in session.json.
        stored_pdf = session.store.resolve_image_path(added[0]["pdf_path"])
        with pymupdf.open(stored_pdf) as saved_doc:
            assert not saved_doc.needs_pass
        assert "open123" not in session.store.state_path.read_text(encoding="utf-8")

        session.start_ocr_batch()
        _wait_until(lambda: session.snapshot()["counts"]["images_done"] == 1)
        snap = session.snapshot()
        assert snap["images"][0]["backend"] == "pdf_text"
        assert any("shared memory banks" in it["text"] for it in snap["items"].values())
    finally:
        session.close()

    # Resuming works without re-entering any password.
    resumed = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(session_dir),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: _FakeOcrBackend({}, service_name=""),
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
        resumed=True,
    )
    try:
        rsnap = resumed.snapshot()
        assert len(rsnap["images"]) == 1
        assert rsnap["images"][0]["backend"] == "pdf_text"
    finally:
        resumed.close()


def test_continuous_multi_page_pdf_and_ocr_batch_splitting(tmp_path: Path) -> None:
    """Multi-page PDF + scanned OCR page in one batch splits continuously across page breaks."""
    from tome.ocr import split_page_text

    # Page 1: text PDF ending mid-question with stem + option A only.
    # Page 2: scanned image (falls back to CPU OCR) continuing B/C/D and ending mid-stem of Q2.
    # Page 3: text PDF continuing Q2 stem + A/B/C/D and full stem of Q3.
    # Page 4: text PDF containing Q3 options A/B/C/D.
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text(
        (50, 72),
        "Material 1: Shared GPU hardware assumptions for Questions 1 to 2.\n"
        "Warp size is 32 threads and each shared memory bank is 4 bytes wide.\n\n"
        "1. First cross-page question stem starting on page 1?\n"
        "A. Option A on page 1\n",
        fontsize=11,
    )
    p2 = doc.new_page(width=595, height=842)
    # Full-page opaque raster image with no text -> triggers OCR fallback.
    p2.insert_image(p2.rect, stream=_png_bytes(size=(300, 400)))
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text(
        (50, 72),
        "continued stem on page 3, what is the bank conflict degree?\n"
        "A. 1-way\n"
        "B. 2-way\n"
        "C. 4-way\n"
        "D. 8-way\n\n"
        "3. Standalone question whose stem ends at page 3 bottom?\n",
        fontsize=11,
    )
    p4 = doc.new_page(width=595, height=842)
    p4.insert_text(
        (50, 72),
        "A. First choice on page 4\n"
        "B. Second choice on page 4\n"
        "C. Third choice on page 4\n"
        "D. Fourth choice on page 4\n",
        fontsize=11,
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    class _RuleCpuFallbackOcr:
        name = "cpu"
        service_name = ""
        exclusive_gpu = False

        def recognize(self, _image_path: Path, *, image_id: str) -> PageDraft:
            return split_page_text(
                "B. Option B from OCR page 2\n"
                "C. Option C from OCR page 2\n"
                "D. Option D from OCR page 2\n\n"
                "2. Second question stem starting on OCR page 2 and",
                image_id=image_id,
                backend="cpu",
                parser="rapidocr_rules",
            )

        def close(self) -> None:
            pass

    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_continuous"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: _RuleCpuFallbackOcr(),
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
    )
    try:
        added = session.add_images([("continuous.pdf", pdf_bytes)])
        assert len(added) == 4
        assert [im["pdf_has_text"] for im in added] == [True, False, True, True]

        session.start_ocr_batch()
        _wait_until(lambda: session.snapshot()["counts"]["images_done"] == 4)

        snap = session.snapshot()
        assert [(e["kind"], e["id"]) for e in snap["stream_order"]] == [
            ("context", "C1"),
            ("question", "Q1"),
            ("question", "Q2"),
            ("question", "Q3"),
        ]
        items = snap["items"]
        assert items["Q1"]["label"] == "1"
        assert items["Q1"]["context_id"] == "C1"
        assert items["Q1"]["source_image_ids"] == ["img_001", "img_002"]
        assert "Option A on page 1" in items["Q1"]["text"]
        assert "Option D from OCR page 2" in items["Q1"]["text"]
        assert items["Q1"]["parse_warnings"] == []

        assert items["Q2"]["label"] == "2"
        assert items["Q2"]["context_id"] == "C1"
        assert items["Q2"]["source_image_ids"] == ["img_002", "img_003"]
        assert "continued stem on page 3" in items["Q2"]["text"]
        assert "D. 8-way" in items["Q2"]["text"]
        assert items["Q2"]["parse_warnings"] == []

        assert items["Q3"]["label"] == "3"
        assert items["Q3"]["context_id"] is None
        assert items["Q3"]["source_image_ids"] == ["img_003", "img_004"]
        assert "D. Fourth choice on page 4" in items["Q3"]["text"]
        assert items["Q3"]["parse_warnings"] == []
    finally:
        session.close()


def test_incremental_batch_and_vlm_cross_page_stitching(tmp_path: Path) -> None:
    """Separately uploaded batches and VLM structured blocks stitch stem-only & context continuations."""
    ocr = _FakeOcrBackend(
        {
            "p1": [
                DraftBlock(kind="context", label="代码一", text="int a = 1;"),
            ],
            "p2": [
                DraftBlock(kind="context", label="", text="int b = 2;"),
                DraftBlock(kind="question", label="41", text="41. 题干前半段（此处 x ="),
            ],
            "p3": [
                DraftBlock(
                    kind="question",
                    label="",
                    text="blockIdx.x * 32 + tx）结论是？\nA. 1\nB. 2\nC. 3\nD. 4",
                ),
                DraftBlock(kind="question", label="48", text="48. 题干在页尾，选项全在下一页？"),
            ],
            "p4": [
                DraftBlock(kind="question", label="", text="A. 一\nB. 二\nC. 三\nD. 四"),
            ],
        },
        service_name="",
    )
    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_inc_stitch"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: ocr,
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
    )
    try:
        raw = _png_bytes()
        session.add_images([("p1.png", raw), ("p2.png", raw)])
        session.start_ocr_batch()
        _wait_until(lambda: session.snapshot()["counts"]["images_done"] == 2)

        session.add_images([("p3.png", raw), ("p4.png", raw)])
        session.start_ocr_batch()
        _wait_until(lambda: session.snapshot()["counts"]["images_done"] == 4)

        snap = session.snapshot()
        assert [(e["kind"], e["id"]) for e in snap["stream_order"]] == [
            ("context", "C1"),
            ("question", "Q1"),
            ("question", "Q2"),
        ]
        assert "int a = 1;" in snap["contexts"]["C1"]["content"]
        assert "int b = 2;" in snap["contexts"]["C1"]["content"]
        assert snap["contexts"]["C1"]["source_image_ids"] == ["img_001", "img_002"]

        q1 = snap["items"]["Q1"]
        assert q1["label"] == "41"
        assert "blockIdx.x * 32 + tx" in q1["text"] and "D. 4" in q1["text"]
        assert q1["source_image_ids"] == ["img_002", "img_003"]
        assert q1["parse_warnings"] == []

        q2 = snap["items"]["Q2"]
        assert q2["label"] == "48"
        assert "D. 四" in q2["text"]
        assert q2["source_image_ids"] == ["img_003", "img_004"]
        assert q2["parse_warnings"] == []
    finally:
        session.close()


def test_batch_error_page_flushes_preceding_contiguous_run_without_bridging_gap(tmp_path: Path) -> None:
    """When a middle page errors, earlier pages flush cleanly without bridging across the missing page."""
    from tome.ocr import OcrError, split_page_text

    class _FlakyCpuOcr:
        name = "cpu"
        service_name = ""
        exclusive_gpu = False

        def recognize(self, image_path: Path, *, image_id: str) -> PageDraft:
            if "p1" in image_path.name:
                return split_page_text(
                    "1. Cross page one?\nA. 1\nB. 2",
                    image_id=image_id,
                    backend="cpu",
                    parser="rapidocr_rules",
                )
            if "p2" in image_path.name:
                return split_page_text(
                    "C. 3\nD. 4\n\n2. Trailing incomplete stem?",
                    image_id=image_id,
                    backend="cpu",
                    parser="rapidocr_rules",
                )
            if "p3" in image_path.name:
                raise OcrError("corrupt page 3")
            return split_page_text(
                "5. Later page after gap?\nA. 1\nB. 2\nC. 3\nD. 4",
                image_id=image_id,
                backend="cpu",
                parser="rapidocr_rules",
            )

        def close(self) -> None:
            pass

    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_err_gap"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: _FlakyCpuOcr(),
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
    )
    try:
        raw = _png_bytes()
        session.add_images([("p1.png", raw), ("p2.png", raw), ("p3.png", raw), ("p4.png", raw)])
        session.start_ocr_batch()
        _wait_until(
            lambda: session.snapshot()["counts"]["images_done"] == 3
            and session.snapshot()["counts"]["images_error"] == 1
        )

        snap = session.snapshot()
        assert len(snap["items"]) == 3
        labels = [snap["items"][e["id"]]["label"] for e in snap["stream_order"] if e["kind"] == "question"]
        assert labels == ["1", "2", "5"]
        q1 = snap["items"]["Q1"]
        assert q1["source_image_ids"] == ["img_001", "img_002"]
        assert "D. 4" in q1["text"]
    finally:
        session.close()


def test_context_split_keeps_kind_and_global_flag_and_logs_events(tmp_path: Path) -> None:
    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_ctx_split"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: _FakeOcrBackend({}, service_name=""),
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
    )
    try:
        ctx = session.create_context(
            title="主材料",
            content="第一段材料说明。\n\n1. 看似题目的第二段\nA. 一\nB. 二\nC. 三\nD. 四",
            is_global=True,
        )
        cid = ctx["id"]
        offset = ctx["content"].index("\n\n1.")
        res = session.split_entry("context", cid, offset)
        assert res["kind"] == "context"
        new_cid = res["entry"]["id"]

        snap = session.snapshot()
        assert [e["kind"] for e in snap["stream_order"]] == ["context", "context"]
        assert snap["contexts"][cid]["is_global"] is True
        assert snap["contexts"][new_cid]["is_global"] is True
        assert "第一段材料说明。" in snap["contexts"][cid]["content"]
        assert "看似题目的第二段" in snap["contexts"][new_cid]["content"]

        events = session.get_event_log_tail(lines=50)
        ev_types = [e["event"] for e in events]
        assert "session_started" in ev_types
        assert any(e["event"] == "user_edit" and e.get("action") == "split" for e in events)
    finally:
        session.close()


def test_rotate_image_pixel_orientation_and_auto_label_sync(tmp_path: Path) -> None:
    from PIL import Image
    import io

    # Asymmetric 40x20 image: red dot at top-left (x=0, y=0).
    im = Image.new("RGB", (40, 20), (255, 255, 255))
    im.putpixel((0, 0), (255, 0, 0))
    buf = io.BytesIO()
    im.save(buf, format="PNG")

    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_rot_label"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: _FakeOcrBackend({}, service_name=""),
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
    )
    try:
        iid = session.add_images([("asym.png", buf.getvalue())])[0]["id"]
        rotated_meta = session.rotate_image(iid, 90)  # clockwise 90 deg
        assert rotated_meta["revision"] == 1
        assert rotated_meta["force_image_ocr"] is True

        with Image.open(session.get_image_path(iid)) as after_cw:
            assert after_cw.size == (20, 40)
            # Top-left (0,0) rotated 90° clockwise moves to top-right (19,0).
            r, g, b = after_cw.getpixel((19, 0))
            assert r > 200 and g < 50 and b < 50

        # Auto-fill empty label and refresh auto-extracted label, while preserving manual label.
        q_empty = session.create_item(text="原始无题号正文\nA. 1\nB. 2")["id"]
        updated = session.update_item(q_empty, text="22. 修正后正文\nA. 1\nB. 2")
        assert updated["label"] == "22"

        updated2 = session.update_item(q_empty, text="44. 再次修正题号\nA. 1\nB. 2", label="22")
        assert updated2["label"] == "44"

        custom = session.update_item(q_empty, label="CUSTOM-7")
        assert custom["label"] == "CUSTOM-7"
        kept = session.update_item(q_empty, text="99. 正文改了但标签是手工的\nA. 1\nB. 2")
        assert kept["label"] == "CUSTOM-7"
    finally:
        session.close()


def test_reocr_rebuilds_full_and_protected_window_stream(tmp_path: Path) -> None:
    texts: dict[str, str] = {
        "p1.png": "1. Page one Q?\nA. 1\nB. 2",
        "p2.png": "C. 3\nD. 4\n\n2. Page two Q?\nA. a\nB. b\nC. c\nD. d",
    }

    class _MutableCpuOcr:
        name = "cpu"
        service_name = ""
        exclusive_gpu = False

        def recognize(self, image_path: Path, *, image_id: str) -> PageDraft:
            key = next(k for k in texts if k in image_path.name)
            return split_page_text(
                texts[key],
                image_id=image_id,
                backend="cpu",
                parser="rapidocr_rules",
            )

        def close(self) -> None:
            pass

    session = ExamSession(
        kb_profile=_make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_reocr"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: _MutableCpuOcr(),
        solver_factory=lambda: (_FakeSolver(), lambda: None),
        service_manager=_FakeServiceManager(),
    )
    try:
        raw = _png_bytes()
        added = session.add_images([("p1.png", raw), ("p2.png", raw)])
        img1, img2 = added[0]["id"], added[1]["id"]
        session.start_ocr_batch()
        _wait_until(lambda: session.snapshot()["counts"]["images_done"] == 2)
        assert len(session.snapshot()["items"]) == 2

        # 1. Full stream rebuild: fix p2 text so it adds Q3 and updates Q1's option D.
        texts["p2.png"] = (
            "C. 3\nD. 4-fixed\n\n"
            "2. Page two Q?\nA. a\nB. b\nC. c\nD. d\n\n"
            "3. Newly discovered Q?\nA. x\nB. y\nC. z\nD. w"
        )
        session.reocr_image(img2)
        _wait_until(
            lambda: session.snapshot()["images"][1]["status"] == "done"
            and session.snapshot()["images"][1]["rebuild_stream_on_done"] is False
        )
        snap = session.snapshot()
        labels = [snap["items"][e["id"]]["label"] for e in snap["stream_order"] if e["kind"] == "question"]
        assert labels == ["1", "2", "3"]
        assert "D. 4-fixed" in snap["items"]["Q1"]["text"]
        assert any(
            ev["event"] == "stream_rebuilt" and ev.get("mode") == "full_stream_rebuild"
            for ev in session.get_event_log_tail(lines=50)
        )

        # 2. Protected window rebuild: add p3, mark Q1 user_edited, then re-OCR p3 only.
        img3 = session.add_images([("p3.png", raw)])[0]["id"]
        texts["p3.png"] = "4. Initial p3?\nA. 1\nB. 2\nC. 3\nD. 4"
        session.start_ocr_batch(image_ids=[img3])
        _wait_until(lambda: session.snapshot()["images"][2]["status"] == "done")
        session.update_item("Q1", text="1. Page one EDITED?\nA. 1\nB. 2\nC. 3\nD. 4-fixed")

        texts["p3.png"] = "4. Re-OCR p3 updated?\nA. 1\nB. 2\nC. 3\nD. 4"
        session.reocr_image(img3)
        _wait_until(
            lambda: session.snapshot()["images"][2]["status"] == "done"
            and session.snapshot()["images"][2]["rebuild_stream_on_done"] is False
        )
        snap2 = session.snapshot()
        assert "EDITED" in snap2["items"]["Q1"]["text"]
        all_texts = "\n".join(it["text"] for it in snap2["items"].values())
        assert "Re-OCR p3 updated?" in all_texts
        assert any(
            ev["event"] == "stream_rebuilt" and ev.get("mode") == "window_stream_rebuild"
            for ev in session.get_event_log_tail(lines=50)
        )
    finally:
        session.close()


def test_from_config_resume_creates_missing_or_empty_dir_and_resumes_existing(tmp_path: Path) -> None:
    kb = _make_kb_profile(tmp_path)
    gcfg = GlobalConfig(
        root=tmp_path,
        config_path=tmp_path / "config.yaml",
        models={
            "solver_text": "test_llm",
            "vision": "test_llm",
            "embedding": "",
            "profiles": {
                "test_llm": {
                    "base_url": "http://127.0.0.1:9999/v1",
                    "model": "test-model",
                }
            },
        },
        ocr={"default_backend": "cpu", "max_image_side": 2048, "cpu_engine": "rapidocr"},
        kb_root=tmp_path / "kb",
        runs_dir=tmp_path / "runs",
    )

    # Case 1: missing nested directory is auto-created as a new session.
    target_dir = tmp_path / "runs" / "gpu_exam_with_kb"
    assert not target_dir.exists()
    s1 = ExamSession.from_config(global_cfg=gcfg, kb_profile=kb, resume_dir=target_dir)
    try:
        assert target_dir.is_dir()
        assert (target_dir / "session.json").is_file()
        events1 = [ev["event"] for ev in s1.get_event_log_tail(lines=50)]
        assert "session_started" in events1
        assert "session_resumed" not in events1
        created = s1.create_item(text="1. Test?\nA. 1\nB. 2\nC. 3\nD. 4")
        created_id = created["id"]
    finally:
        s1.close()

    # Case 2: existing directory with session.json resumes persisted state.
    s2 = ExamSession.from_config(global_cfg=gcfg, kb_profile=kb, resume_dir=target_dir)
    try:
        snap2 = s2.snapshot()
        assert created_id in snap2["items"]
        assert "Test?" in snap2["items"][created_id]["text"]
        events2 = [ev["event"] for ev in s2.get_event_log_tail(lines=50)]
        assert "session_resumed" in events2
    finally:
        s2.close()

    # Case 3: existing empty directory without session.json initializes a new session.
    empty_dir = tmp_path / "runs" / "empty_session"
    empty_dir.mkdir(parents=True)
    s3 = ExamSession.from_config(global_cfg=gcfg, kb_profile=kb, resume_dir=empty_dir)
    try:
        assert (empty_dir / "session.json").is_file()
        events3 = [ev["event"] for ev in s3.get_event_log_tail(lines=50)]
        assert "session_started" in events3
        assert "session_resumed" not in events3
    finally:
        s3.close()
