"""Shared lightweight test fixtures and stubs to avoid cross-file boilerplate."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from tome.config import KBProfile
from tome.models import SolveResult
from tome.ocr import DraftBlock, PageDraft
from tome.services import ServiceManager, ServiceSpec, ServiceStatus


def write_minimal_config(
    root: Path,
    *,
    solver_text: str = "demo",
    vision: str = "",
    embedding: str = "emb",
    profiles: dict[str, dict[str, Any]] | None = None,
    services: dict[str, dict[str, Any]] | None = None,
    downloads: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a minimal valid `config.yaml` using the unified models + services schema."""
    root.mkdir(parents=True, exist_ok=True)
    profs = profiles if profiles is not None else {
        solver_text: {
            "kind": "chat",
            "base_url": "https://example.com/v1",
            "model": "demo-model",
        },
        embedding: {
            "kind": "embedding",
            "base_url": "http://127.0.0.1:3034/v1",
            "model": "mock:v1",
        },
    }
    data: dict[str, Any] = {
        "models": {
            "solver_text": solver_text,
            "vision": vision,
            "embedding": embedding,
            "profiles": profs,
        },
        "runtime": {"kb_root": "kb", "runs_dir": "runs"},
    }
    if services is not None:
        data["services"] = services
    if downloads is not None:
        data["downloads"] = downloads
    if extra:
        data.update(extra)
    cfg_path = root / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return cfg_path


def make_png_bytes(size: tuple[int, int] = (80, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def make_kb_profile(tmp_path: Path, name: str = "demo", domain: str = "Demo Course") -> KBProfile:
    kb_dir = tmp_path / "kb" / name
    kb_dir.mkdir(parents=True, exist_ok=True)
    return KBProfile(
        name=name,
        domain=domain,
        kb_dir=kb_dir,
        profile_path=kb_dir / "profile.yaml",
    )


def wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("Condition timed out")


class StubOcr:
    name = "cpu"
    service_name = ""
    exclusive_gpu = False

    def __init__(self, crop_text: str = "TRANSCRIBED_MATRIX") -> None:
        self._crop_text = crop_text

    def recognize(self, _path: Path, *, image_id: str) -> PageDraft:
        return PageDraft(
            image_id=image_id,
            raw_text="1. Q?\nA. 1\nB. 2\nC. 3\nD. 4",
            blocks=[DraftBlock(kind="question", label="1", text="1. Q?\nA. 1\nB. 2\nC. 3\nD. 4")],
            backend="cpu",
            parser="stub",
        )

    def recognize_crop(self, _path: Path, *, hint: str = "") -> str:
        return self._crop_text

    def close(self) -> None:
        pass


class StubSolver:
    def __init__(self, pick: str = "C") -> None:
        self._pick = pick

    def solve(self, _q: str, *, stream: bool = True, on_event=None) -> SolveResult:
        return SolveResult(status="done", answer=f"最终答案 {self._pick}", pick=self._pick, elapsed_sec=0.01)


class FakeServiceManager(ServiceManager):
    """In-memory ServiceManager stub supporting exclusive-GPU switching and lifecycle tracking."""

    def __init__(self, specs: dict[str, ServiceSpec] | None = None) -> None:
        default_specs = specs if specs is not None else {
            "ocr_vlm": ServiceSpec(name="ocr_vlm", exclusive_gpu=True),
            "solver_llm": ServiceSpec(name="solver_llm", exclusive_gpu=True),
            "solver_vlm": ServiceSpec(name="solver_vlm", exclusive_gpu=True),
        }
        super().__init__(default_specs, health_probe_fn=lambda _u, _t: False)
        self.actions: list[tuple[str, str]] = []
        self._running: set[str] = set()

    def ensure_started(self, name: str) -> ServiceStatus:
        spec = self._require_spec(name)
        if name not in self._running:
            self.actions.append(("start", name))
            self._running.add(name)
        st = ServiceStatus(
            name=name,
            state="running",
            healthy=True,
            managed=True,
            pid=4242,
            health_url=spec.health_url,
            exclusive_gpu=spec.exclusive_gpu,
        )
        with self._state_lock:
            self._states[name] = st
        return st

    def switch_to(self, target_name: str) -> ServiceStatus:
        target = self._require_spec(target_name)
        if target.exclusive_gpu:
            for active in list(self._running):
                if active != target_name and self._specs.get(active, target).exclusive_gpu:
                    self.stop_service(active)
        return self.ensure_started(target_name)

    def stop_service(self, name: str) -> ServiceStatus:
        spec = self._require_spec(name)
        if name in self._running:
            self._running.remove(name)
            self.actions.append(("stop", name))
        st = ServiceStatus(
            name=name,
            state="stopped",
            healthy=False,
            managed=False,
            health_url=spec.health_url,
            exclusive_gpu=spec.exclusive_gpu,
        )
        with self._state_lock:
            self._states[name] = st
        return st

    def restart_service(self, name: str) -> ServiceStatus:
        self.stop_service(name)
        return self.switch_to(name)

    def stop_all_managed(self) -> None:
        for name in list(self._running):
            self.stop_service(name)
