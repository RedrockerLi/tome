"""FastAPI web API and CLI parser tests for `tome exam`."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from tests.helpers import FakeServiceManager, StubOcr, StubSolver, make_kb_profile, make_png_bytes
from tome.cli import build_parser
from tome.config import ExamConfig
from tome.exam import ExamSession, ExamStore
from tome.web import create_exam_app


def test_web_api_end_to_end(tmp_path: Path) -> None:
    session = ExamSession(
        kb_profile=make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_web"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: StubOcr(),
        solver_factory=lambda: (StubSolver(), lambda: None),
        service_manager=FakeServiceManager(),
        solver_text_service="solver_llm",
    )
    with TestClient(create_exam_app(session, close_on_shutdown=True)) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "tome exam" in r_idx.text

        png = make_png_bytes()
        r_up = client.post(
            "/api/images",
            files=[("files", ("page_2.png", png, "image/png")), ("files", ("page_1.png", png, "image/png"))],
        )
        assert r_up.status_code == 200
        imgs = r_up.json()["state"]["images"]
        assert [i["filename"] for i in imgs] == ["page_1.png", "page_2.png"]

        r_ord = client.put("/api/images/order", json={"ordered_ids": [imgs[1]["id"], imgs[0]["id"]]})
        assert r_ord.status_code == 200
        assert [i["filename"] for i in r_ord.json()["images"]] == ["page_2.png", "page_1.png"]

        # Context binding, forward cascade unbind, and 1-click undo.
        c = client.post("/api/contexts", json={"title": "代码A", "content": "x = 1"}).json()["context"]
        q = client.post("/api/items", json={"text": "1. 值？\nA. 0\nB. 1\nC. 2\nD. 3", "context_id": c["id"]}).json()["item"]
        q2 = client.post("/api/items", json={"text": "2. 值2？\nA. 0\nB. 1\nC. 2\nD. 3", "context_id": c["id"]}).json()["item"]
        assert q["context_id"] == c["id"] and q2["context_id"] == c["id"]

        body = client.patch(f"/api/items/{q['id']}", json={"context_id": None, "cascade": True}).json()
        assert body["item"]["context_id"] is None
        assert body["cascaded_ids"] == [q2["id"]]

        r_undo = client.post(
            "/api/items/bind-batch",
            json={"item_ids": body["cascaded_ids"], "context_id": body["old_context_id"], "binding_source": "auto"},
        )
        assert r_undo.json()["state"]["items"][q["id"]]["context_id"] is None
        assert r_undo.json()["state"]["items"][q2["id"]]["context_id"] == c["id"]

        assert client.post(f"/api/items/{q['id']}/confirm").status_code == 200
        assert client.post("/api/phase/switch-solver").status_code == 200
        r_exp = client.get("/api/export/answers?format=txt")
        assert r_exp.status_code == 200 and q["id"] in r_exp.text


def test_cli_parses_exam_command() -> None:
    args = build_parser().parse_args(
        ["exam", "--kb", "gpu_exam", "--ocr", "cpu", "--port", "9000", "--no-browser"]
    )
    assert (args.command, args.kb, args.ocr, args.port, args.no_browser) == ("exam", "gpu_exam", "cpu", 9000, True)


def test_web_api_crops_global_context_and_logs(tmp_path: Path) -> None:
    store = ExamStore(tmp_path / "run_web_crops")
    (store.logs_dir / "service_solver_llm.log").write_text("line1\nline2\nready\n", encoding="utf-8")

    session = ExamSession(
        kb_profile=make_kb_profile(tmp_path),
        store=store,
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: StubOcr("TRANSCRIBED_MATRIX"),
        solver_factory=lambda: (StubSolver(), lambda: None),
        service_manager=FakeServiceManager(),
        solver_text_service="solver_llm",
    )
    with TestClient(create_exam_app(session, close_on_shutdown=True)) as client:
        up = client.post("/api/images", files=[("files", ("p1.png", make_png_bytes(), "image/png"))]).json()
        img_id = up["state"]["images"][0]["id"]

        c = client.post("/api/contexts", json={"title": "考生须知", "content": "Warp=32", "is_global": True}).json()["context"]
        assert c["is_global"] is True
        assert client.patch(f"/api/contexts/{c['id']}", json={"is_global": False}).json()["context"]["is_global"] is False

        r_crop = client.post(
            "/api/crops",
            json={"source_image_id": img_id, "bbox": [0.1, 0.1, 0.5, 0.5], "target_kind": "context", "target_id": c["id"]},
        )
        assert r_crop.status_code == 200
        crop_id = r_crop.json()["crop"]["id"]
        assert client.get(f"/api/crops/{crop_id}").status_code == 200

        q = client.post("/api/items", json={"text": "1. old"}).json()["item"]
        r_ocr = client.post(
            "/api/crops/ocr",
            json={"source_image_id": img_id, "bbox": [0.1, 0.1, 0.6, 0.6], "target_kind": "question", "target_id": q["id"], "mode": "replace", "attach_crop": True},
        )
        assert r_ocr.status_code == 200
        assert r_ocr.json()["state"]["items"][q["id"]]["text"] == "TRANSCRIBED_MATRIX"

        assert client.delete(f"/api/crops/context/{c['id']}/{crop_id}").status_code == 200
        r_log = client.get("/api/services/solver_llm/logs?lines=10")
        assert r_log.status_code == 200 and "ready" in r_log.json()["log"]


def test_web_api_confirm_includes_preceding_drafts_by_default(tmp_path: Path) -> None:
    session = ExamSession(
        kb_profile=make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_web_confirm_through"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: StubOcr(),
        solver_factory=lambda: (StubSolver(), lambda: None),
        service_manager=FakeServiceManager(),
        solver_text_service="solver_llm",
    )
    with TestClient(create_exam_app(session, close_on_shutdown=True)) as client:
        q1 = client.post("/api/items", json={"text": "1. Q1?\nA. 1\nB. 2"}).json()["item"]["id"]
        q2 = client.post("/api/items", json={"text": "2. Q2?\nA. 1\nB. 2"}).json()["item"]["id"]
        q3 = client.post("/api/items", json={"text": "3. Q3?\nA. 1\nB. 2"}).json()["item"]["id"]

        r = client.post(f"/api/items/{q2}/confirm")
        assert r.status_code == 200
        data = r.json()
        assert data["confirmed"] == [q1, q2]
        assert data["state"]["items"][q1]["status"] == "queued"
        assert data["state"]["items"][q2]["status"] == "queued"
        assert data["state"]["items"][q3]["status"] == "draft"

        # Single-item opt-out still works when explicitly requested.
        q4 = client.post("/api/items", json={"text": "4. Q4?\nA. 1\nB. 2"}).json()["item"]["id"]
        r2 = client.post(f"/api/items/{q4}/confirm", json={"include_preceding": False})
        assert r2.status_code == 200
        data2 = r2.json()
        assert data2["confirmed"] == [q4]
        assert data2["state"]["items"][q3]["status"] == "draft"
        assert data2["state"]["items"][q4]["status"] == "queued"
