"""FastAPI web API and CLI parser tests for `tome exam`."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from tome.cli import build_parser
from tome.config import ExamConfig, KBProfile
from tome.exam import ExamSession, ExamStore
from tome.models import SolveResult
from tome.ocr import DraftBlock, PageDraft
from tome.services import ServiceManager, ServiceSpec, ServiceStatus
from tome.web import create_exam_app


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (80, 60), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


class _StubOcr:
    name = "cpu"
    service_name = ""
    exclusive_gpu = False

    def recognize(self, _path: Path, *, image_id: str) -> PageDraft:
        return PageDraft(
            image_id=image_id,
            raw_text="1. Q?\nA. 1\nB. 2\nC. 3\nD. 4",
            blocks=[
                DraftBlock(kind="question", label="1", text="1. Q?\nA. 1\nB. 2\nC. 3\nD. 4")
            ],
            backend="cpu",
            parser="stub",
        )

    def close(self) -> None:
        pass


class _StubSolver:
    def solve(self, _q: str, *, stream: bool = True, on_event=None) -> SolveResult:
        return SolveResult(status="done", answer="最终答案 C", pick="C", elapsed_sec=0.05)


class _StubServices(ServiceManager):
    def __init__(self) -> None:
        super().__init__({"solver_llm": ServiceSpec(name="solver_llm")})

    def switch_to(self, target_name: str) -> ServiceStatus:
        return ServiceStatus(name=target_name, state="running", healthy=True, managed=False)

    def stop_all_managed(self) -> None:
        pass


def test_web_api_end_to_end(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb" / "demo"
    kb_dir.mkdir(parents=True)
    session = ExamSession(
        kb_profile=KBProfile(name="demo", domain="Demo", kb_dir=kb_dir, profile_path=kb_dir / "profile.yaml"),
        store=ExamStore(tmp_path / "run_web"),
        exam_cfg=ExamConfig(solver_service="solver_llm", auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: _StubOcr(),
        solver_factory=lambda: (_StubSolver(), lambda: None),
        service_manager=_StubServices(),
    )
    app = create_exam_app(session, close_on_shutdown=True)
    with TestClient(app) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "tome exam" in r_idx.text

        # Upload 2 images and reorder them.
        png = _png_bytes()
        r_up = client.post(
            "/api/images",
            files=[
                ("files", ("page_2.png", png, "image/png")),
                ("files", ("page_1.png", png, "image/png")),
            ],
        )
        assert r_up.status_code == 200
        imgs = r_up.json()["state"]["images"]
        assert [i["filename"] for i in imgs] == ["page_1.png", "page_2.png"]

        r_ord = client.put(
            "/api/images/order",
            json={"ordered_ids": [imgs[1]["id"], imgs[0]["id"]]},
        )
        assert r_ord.status_code == 200
        assert [i["filename"] for i in r_ord.json()["images"]] == ["page_2.png", "page_1.png"]

        # Create context and two bound items, verify cascade unbind & 1-click undo via API.
        c = client.post("/api/contexts", json={"title": "代码A", "content": "x = 1"}).json()["context"]
        q = client.post(
            "/api/items",
            json={"text": "1. 值？\nA. 0\nB. 1\nC. 2\nD. 3", "context_id": c["id"]},
        ).json()["item"]
        q2 = client.post(
            "/api/items",
            json={"text": "2. 值2？\nA. 0\nB. 1\nC. 2\nD. 3", "context_id": c["id"]},
        ).json()["item"]
        assert q["context_id"] == c["id"]
        assert q2["context_id"] == c["id"]

        r_unbind = client.patch(f"/api/items/{q['id']}", json={"context_id": None, "cascade": True})
        assert r_unbind.status_code == 200
        body = r_unbind.json()
        assert body["item"]["context_id"] is None
        assert body["cascaded_ids"] == [q2["id"]]
        assert body["state"]["items"][q2["id"]]["context_id"] is None

        # Undo cascade (restore q2 only).
        r_undo = client.post(
            "/api/items/bind-batch",
            json={
                "item_ids": body["cascaded_ids"],
                "context_id": body["old_context_id"],
                "binding_source": "auto",
            },
        )
        assert r_undo.status_code == 200
        assert r_undo.json()["state"]["items"][q["id"]]["context_id"] is None
        assert r_undo.json()["state"]["items"][q2["id"]]["context_id"] == c["id"]

        # Confirm item, switch to solver, and verify exports.
        assert client.post(f"/api/items/{q['id']}/confirm").status_code == 200
        assert client.post("/api/phase/switch-solver").status_code == 200

        r_exp = client.get("/api/export/answers?format=txt")
        assert r_exp.status_code == 200
        assert q["id"] in r_exp.text


def test_cli_parses_exam_command() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "exam",
            "--kb",
            "gpu_exam",
            "--ocr",
            "cpu",
            "--port",
            "9000",
            "--no-browser",
        ]
    )
    assert args.command == "exam"
    assert args.kb == "gpu_exam"
    assert args.ocr == "cpu"
    assert args.port == 9000
    assert args.no_browser is True



def test_web_api_crops_vision_mode_global_context_and_logs(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb" / "demo"
    kb_dir.mkdir(parents=True)
    store = ExamStore(tmp_path / "run_web_crops")
    (store.logs_dir / "service_solver_llm.log").write_text("line1\nline2\nready\n", encoding="utf-8")

    class _CropOcr(_StubOcr):
        def recognize_crop(self, _path: Path, *, hint: str = "") -> str:
            return "TRANSCRIBED_MATRIX"

    session = ExamSession(
        kb_profile=KBProfile(name="demo", domain="Demo", kb_dir=kb_dir, profile_path=kb_dir / "profile.yaml"),
        store=store,
        exam_cfg=ExamConfig(solver_service="solver_llm", auto_switch_after_ocr=False),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: _CropOcr(),
        solver_factory=lambda: (_StubSolver(), lambda: None),
        service_manager=_StubServices(),
    )
    app = create_exam_app(session, close_on_shutdown=True)
    with TestClient(app) as client:
        png = _png_bytes()
        up = client.post("/api/images", files=[("files", ("p1.png", png, "image/png"))]).json()
        img_id = up["state"]["images"][0]["id"]

        # Create global context + toggle global flag
        c = client.post("/api/contexts", json={"title": "考生须知", "content": "Warp=32", "is_global": True}).json()["context"]
        assert c["is_global"] is True
        c_upd = client.patch(f"/api/contexts/{c['id']}", json={"is_global": False}).json()["context"]
        assert c_upd["is_global"] is False

        # Attach crop & fetch cropped JPEG
        r_crop = client.post(
            "/api/crops",
            json={"source_image_id": img_id, "bbox": [0.1, 0.1, 0.5, 0.5], "target_kind": "context", "target_id": c["id"]},
        )
        assert r_crop.status_code == 200
        crop_id = r_crop.json()["crop"]["id"]
        assert client.get(f"/api/crops/{crop_id}").status_code == 200

        # On-demand VLM crop OCR onto a question
        q = client.post("/api/items", json={"text": "1. old"}).json()["item"]
        r_ocr = client.post(
            "/api/crops/ocr",
            json={
                "source_image_id": img_id,
                "bbox": [0.1, 0.1, 0.6, 0.6],
                "target_kind": "question",
                "target_id": q["id"],
                "mode": "replace",
                "attach_crop": True,
            },
        )
        assert r_ocr.status_code == 200
        assert r_ocr.json()["state"]["items"][q["id"]]["text"] == "TRANSCRIBED_MATRIX"

        # Delete crop
        assert client.delete(f"/api/crops/context/{c['id']}/{crop_id}").status_code == 200

        # Vision mode switch & service log tail
        r_vm = client.post("/api/solver/vision-mode", json={"mode": "always"})
        assert r_vm.status_code == 200
        assert r_vm.json()["state"]["solver_vision_mode"] == "always"

        r_log = client.get("/api/services/solver_llm/logs?lines=10")
        assert r_log.status_code == 200
        assert "ready" in r_log.json()["log"]
