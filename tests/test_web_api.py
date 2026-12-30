"""FastAPI web API and CLI parser tests for `tome exam`."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

from tests.helpers import FakeServiceManager, StubOcr, StubSolver, make_kb_profile, make_png_bytes, wait_until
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
        assert "上传文件" in r_idx.text
        assert 'accept="image/*,.pdf,application/pdf"' in r_idx.text

        r_empty = client.post("/api/files", files=[("files", ("empty.png", b"", "image/png"))])
        assert r_empty.status_code == 400
        assert "未接收到有效文件" in r_empty.json()["detail"]

        png = make_png_bytes()
        r_up = client.post(
            "/api/files",
            files=[("files", ("page_2.png", png, "image/png")), ("files", ("page_1.png", png, "image/png"))],
        )
        assert r_up.status_code == 200
        imgs = r_up.json()["state"]["images"]
        assert [i["filename"] for i in imgs] == ["page_1.png", "page_2.png"]

        r_get = client.get(f"/api/files/{imgs[0]['id']}")
        assert r_get.status_code == 200
        assert client.get("/api/files/nonexistent").status_code == 404

        r_ord = client.put("/api/files/order", json={"ordered_ids": [imgs[1]["id"], imgs[0]["id"]]})
        assert r_ord.status_code == 200
        assert [i["filename"] for i in r_ord.json()["images"]] == ["page_2.png", "page_1.png"]

        r_del = client.delete(f"/api/files/{imgs[1]['id']}")
        assert r_del.status_code == 200
        assert r_del.json()["ok"] is True
        assert [i["filename"] for i in r_del.json()["state"]["images"]] == ["page_1.png"]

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
        up = client.post("/api/files", files=[("files", ("p1.png", make_png_bytes(), "image/png"))]).json()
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


def _make_mixed_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    try:
        p1 = doc.new_page(width=595, height=842)
        p1.insert_text(
            (72, 72),
            "1. Which statement about GPU warp execution is correct?\n"
            "A. 16 threads\n"
            "B. 32 threads\n"
            "C. 64 threads\n"
            "D. 128 threads",
            fontsize=12,
        )
        p2 = doc.new_page(width=595, height=842)
        p2.insert_image(p2.rect, stream=make_png_bytes((400, 300)))
        return doc.tobytes()
    finally:
        doc.close()


def test_web_api_files_pdf_mixed_upload_and_validation(tmp_path: Path) -> None:
    called_ids: list[str] = []

    class RecordingOcr(StubOcr):
        def recognize(self, path: Path, *, image_id: str):
            called_ids.append(image_id)
            return super().recognize(path, image_id=image_id)

    session = ExamSession(
        kb_profile=make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_web_pdf"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: RecordingOcr(),
        solver_factory=lambda: (StubSolver(), lambda: None),
        service_manager=FakeServiceManager(),
        solver_text_service="solver_llm",
    )
    with TestClient(create_exam_app(session, close_on_shutdown=True)) as client:
        r_corrupt = client.post(
            "/api/files",
            files=[("files", ("broken.pdf", b"%PDF-broken", "application/pdf"))],
        )
        assert r_corrupt.status_code == 400

        r_txt = client.post(
            "/api/files",
            files=[("files", ("notes.txt", b"plain text file", "text/plain"))],
        )
        assert r_txt.status_code == 400

        pdf_bytes = _make_mixed_pdf_bytes()
        png_bytes = make_png_bytes()
        r_up = client.post(
            "/api/files",
            files=[
                ("files", ("01_mixed.pdf", pdf_bytes, "application/pdf")),
                ("files", ("02_extra.png", png_bytes, "image/png")),
            ],
        )
        assert r_up.status_code == 200
        body = r_up.json()
        assert len(body["added"]) == 3
        imgs = body["state"]["images"]
        assert [im["filename"] for im in imgs] == [
            "01_mixed.pdf [P1]",
            "01_mixed.pdf [P2]",
            "02_extra.png",
        ]
        assert imgs[0]["source_kind"] == "pdf_page"
        assert imgs[0]["pdf_has_text"] is True
        assert imgs[1]["source_kind"] == "pdf_page"
        assert imgs[1]["pdf_has_text"] is False
        assert imgs[2]["source_kind"] == "image"

        r_p1 = client.get(f"/api/files/{imgs[0]['id']}")
        assert r_p1.status_code == 200
        assert len(r_p1.content) > 0

        r_start = client.post("/api/ocr/start", json={})
        assert r_start.status_code == 200
        wait_until(lambda: client.get("/api/state").json()["counts"]["images_done"] == 3)

        final_state = client.get("/api/state").json()
        by_id = {im["id"]: im for im in final_state["images"]}
        assert by_id[imgs[0]["id"]]["backend"] == "pdf_text"
        assert by_id[imgs[1]["id"]]["backend"] != "pdf_text"
        assert by_id[imgs[2]["id"]]["backend"] != "pdf_text"
        assert imgs[0]["id"] not in called_ids
        assert set(called_ids) == {imgs[1]["id"], imgs[2]["id"]}
        assert any("GPU warp execution" in it["text"] for it in final_state["items"].values())


def _make_encrypted_pdf_bytes(text: str, user_pw: str) -> bytes:
    doc = pymupdf.open()
    try:
        p = doc.new_page(width=595, height=842)
        p.insert_text((72, 72), text, fontsize=12)
        return doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=user_pw,
            owner_pw="owner-pw",
        )
    finally:
        doc.close()


def test_web_api_files_encrypted_pdf_password_flow(tmp_path: Path) -> None:
    import json

    session = ExamSession(
        kb_profile=make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_web_enc_pdf"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: StubOcr(),
        solver_factory=lambda: (StubSolver(), lambda: None),
        service_manager=FakeServiceManager(),
        solver_text_service="solver_llm",
    )
    pdf1 = _make_encrypted_pdf_bytes(
        "1. First secret question about CUDA streams?\nA. 1\nB. 2\nC. 3\nD. 4",
        user_pw="pw-one",
    )
    pdf2 = _make_encrypted_pdf_bytes(
        "2. Second secret question about tensor cores?\nA. 1\nB. 2\nC. 3\nD. 4",
        user_pw="pw-two",
    )

    with TestClient(create_exam_app(session, close_on_shutdown=True)) as client:
        r_idx = client.get("/")
        assert 'id="pdf-password-modal"' in r_idx.text

        # Missing password -> 422 structured error
        r_no_pw = client.post(
            "/api/files",
            files=[("files", ("01_locked.pdf", pdf1, "application/pdf"))],
        )
        assert r_no_pw.status_code == 422
        det = r_no_pw.json()["detail"]
        assert det["code"] == "pdf_password_required"
        assert det["filename"] == "01_locked.pdf"
        assert det["wrong_password"] is False

        # Wrong password -> 422 with wrong_password=True
        r_bad_pw = client.post(
            "/api/files",
            files=[("files", ("01_locked.pdf", pdf1, "application/pdf"))],
            data={"password": "nope"},
        )
        assert r_bad_pw.status_code == 422
        det_bad = r_bad_pw.json()["detail"]
        assert det_bad["code"] == "pdf_password_required"
        assert det_bad["wrong_password"] is True

        # Multi-PDF batch with distinct per-file passwords via JSON `passwords` map
        r_ok = client.post(
            "/api/files",
            files=[
                ("files", ("01_locked.pdf", pdf1, "application/pdf")),
                ("files", ("02_locked.pdf", pdf2, "application/pdf")),
            ],
            data={"passwords": json.dumps({"01_locked.pdf": "pw-one", "02_locked.pdf": "pw-two"})},
        )
        assert r_ok.status_code == 200
        imgs = r_ok.json()["state"]["images"]
        assert [im["filename"] for im in imgs] == ["01_locked.pdf [P1]", "02_locked.pdf [P1]"]

        # Direct parse both unlocked PDF pages without OCR
        assert client.post("/api/ocr/start", json={}).status_code == 200
        wait_until(lambda: client.get("/api/state").json()["counts"]["images_done"] == 2)
        final_state = client.get("/api/state").json()
        assert all(im["backend"] == "pdf_text" for im in final_state["images"])
        all_texts = "\n".join(it["text"] for it in final_state["items"].values())
        assert "CUDA streams" in all_texts and "tensor cores" in all_texts


def test_web_api_event_logs_entry_split_rotate_and_reocr(tmp_path: Path) -> None:
    from PIL import Image
    import io
    from tome.ocr import split_page_text

    im = Image.new("RGB", (60, 30), (255, 255, 255))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    png_data = buf.getvalue()

    calls = {"n": 0}

    class _CounterOcr:
        name = "cpu"
        service_name = ""
        exclusive_gpu = False

        def recognize(self, image_path: Path, *, image_id: str):
            calls["n"] += 1
            return split_page_text(
                f"1. Scan #{calls['n']}?\nA. 1\nB. 2\nC. 3\nD. 4",
                image_id=image_id,
                backend="cpu",
                parser="rapidocr_rules",
            )

        def close(self) -> None:
            pass

    session = ExamSession(
        kb_profile=make_kb_profile(tmp_path),
        store=ExamStore(tmp_path / "run_new_api"),
        exam_cfg=ExamConfig(auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: _CounterOcr(),
        solver_factory=lambda: (StubSolver(), lambda: None),
        service_manager=FakeServiceManager(),
    )

    with TestClient(create_exam_app(session, close_on_shutdown=True)) as client:
        r_idx = client.get("/")
        for dom_id in (
            'id="btn-open-event-log"',
            'id="btn-img-rot-ccw"',
            'id="btn-img-rot-cw"',
            'id="btn-img-rot-180"',
            'id="btn-img-reocr"',
            'id="btn-img-reocr-vlm"',
            'id="btn-img-open-raw"',
        ):
            assert dom_id in r_idx.text

        # Context split via /api/entries/split keeps both entries as context
        c_res = client.post("/api/contexts", json={"content": "前半材料\n\n后半材料"}).json()
        cid = c_res["context"]["id"]
        s_res = client.post("/api/entries/split", json={"kind": "context", "id": cid, "offset": 5})
        assert s_res.status_code == 200
        assert s_res.json()["kind"] == "context"

        # Upload -> OCR -> rotate -> re-OCR
        up = client.post("/api/files", files=[("files", ("p1.png", png_data, "image/png"))]).json()
        fid = up["added"][0]["id"]
        assert client.post("/api/ocr/start", json={}).status_code == 200
        wait_until(lambda: client.get("/api/state").json()["counts"]["images_done"] == 1)

        rot = client.post(f"/api/files/{fid}/rotate", json={"angle": 90})
        assert rot.status_code == 200
        assert rot.json()["image"]["revision"] == 1

        reocr = client.post(f"/api/files/{fid}/reocr", json={"backend": "cpu"})
        assert reocr.status_code == 200
        wait_until(
            lambda: (
                client.get("/api/state").json()["images"][0]["status"] == "done"
                and not client.get("/api/state").json()["images"][0]["rebuild_stream_on_done"]
            )
        )
        assert calls["n"] >= 2

        logs = client.get("/api/logs/events?lines=100")
        assert logs.status_code == 200
        payload = logs.json()
        assert any(e["event"] == "stream_rebuilt" for e in payload["events"])
        assert "stream_rebuilt" in payload["log"]
