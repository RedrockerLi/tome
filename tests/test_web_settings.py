"""Tests for unified Web settings API, YAML persistence, solver hot-reload, and embedding ServiceManager integration."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import yaml
from fastapi.testclient import TestClient

from tome.config import (
    load_global_config,
    load_kb_profile,
    resolve_exam_config,
    resolve_service_specs,
)
from tome.embeddings import OpenAIEmbeddingBackend
from tome.exam import ExamSession, ExamStore
from tome.models import SolveResult
from tome.ocr import DraftBlock, PageDraft
from tome.services import ServiceManager, ServiceSpec, ServiceStatus
from tome.web import create_exam_app


def _write_demo_workspace(tmp_path: Path) -> tuple[Path, Path]:
    cfg_path = tmp_path / "config.yaml"
    cfg_data: dict[str, Any] = {
        "models": {
            "solver_text": "qwen-text",
            "vision": "qwen-vision",
            "embedding": "qwen-emb",
            "profiles": {
                "qwen-text": {
                    "kind": "chat",
                    "base_url": "http://localhost:8800/v1",
                    "model": "qwen-a",
                    "api_key_env": "OPENAI_API_KEY",
                    "service": "solver_llm",
                    "timeout_sec": 120,
                    "temperature": 0.0,
                    "max_tokens": 16384,
                    "max_retries": 5,
                    "extra_body": {},
                },
                "qwen-vision": {
                    "kind": "chat",
                    "base_url": "http://localhost:8800/v1",
                    "model": "qwen-a-vl",
                    "api_key_env": "OPENAI_API_KEY",
                    "service": "solver_vlm",
                    "timeout_sec": 240,
                    "temperature": 0.0,
                    "max_tokens": 16384,
                    "max_retries": 5,
                    "extra_body": {},
                },
                "qwen-emb": {
                    "kind": "embedding",
                    "base_url": "http://127.0.0.1:3034/v1",
                    "model": "qwen3-embedding-0.6b",
                    "api_key_env": "",
                    "service": "embedding_local",
                    "batch_size": 8,
                    "max_batch_chars": 4500,
                    "timeout_sec": 180,
                    "max_retries": 3,
                },
            },
        },
        "services": {
            "solver_llm": {
                "start_command": "echo start-llm",
                "stop_command": "",
                "health_url": "http://127.0.0.1:3033/health",
                "startup_timeout_sec": 60,
                "shutdown_timeout_sec": 10,
                "exclusive_gpu": True,
            },
            "solver_vlm": {
                "start_command": "echo start-vlm",
                "stop_command": "",
                "health_url": "http://127.0.0.1:3033/health",
                "startup_timeout_sec": 60,
                "shutdown_timeout_sec": 10,
                "exclusive_gpu": True,
            },
            "embedding_local": {
                "start_command": "echo start-emb",
                "stop_command": "",
                "health_url": "http://127.0.0.1:3034/health",
                "startup_timeout_sec": 60,
                "shutdown_timeout_sec": 10,
                "exclusive_gpu": False,
            },
        },
        "runtime": {"kb_root": "kb", "runs_dir": "runs"},
        "ocr": {
            "default_backend": "cpu",
            "max_image_side": 2048,
            "cpu": {"engine": "rapidocr", "package": "rapidocr"},
        },
        "exam": {
            "host": "127.0.0.1",
            "port": 8765,
            "auto_switch_after_ocr": True,
            "concurrency": 1,
        },
        "downloads": {
            "embedding": {
                "model_path": "models/embeddings/demo.gguf",
                "sha256": "deadbeef123456",
                "mirrors": ["https://hf-mirror.com"],
            }
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    kb_dir = tmp_path / "kb" / "demo_kb"
    kb_dir.mkdir(parents=True)
    prof_path = kb_dir / "profile.yaml"
    prof_data: dict[str, Any] = {
        "name": "demo_kb",
        "domain": "Demo Subject",
        "query_instruction": "Instruct: Demo\nQuery: ",
        "collections": {
            "notes": {"chunker": "record", "weight": 1.1, "description": "Notes"},
        },
        "tools": {
            "search_knowledge": {"enabled": True, "default_top_k": 5, "max_top_k": 12},
            "calculator": {"enabled": "auto", "max_calls": 2, "max_steps": 24, "gate_extra_keywords": []},
        },
        "retrieval": {
            "prefetch_enabled": True,
            "per_option_prefetch": True,
            "prefetch_top_k": 8,
            "prefetch_char_budget": 6000,
            "tool_char_budget": 4000,
            "per_snippet_chars": 1000,
            "rrf_k": 40,
            "dense_weight": 1.15,
            "lexical_weight": 1.0,
        },
        "agent": {
            "max_tool_rounds": 4,
            "time_budget_sec": 200.0,
            "wrapup_reserve_sec": 40.0,
            "choice_system_prompt": "",
            "open_system_prompt": "",
        },
        "synonyms": [["warp", "线程束"]],
    }
    prof_path.write_text(yaml.safe_dump(prof_data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return cfg_path, prof_path


class _StubOcr:
    name = "cpu"
    service_name = ""
    exclusive_gpu = False

    def recognize(self, _path: Path, *, image_id: str) -> PageDraft:
        return PageDraft(
            image_id=image_id,
            raw_text="1. Test?\nA. 1\nB. 2",
            blocks=[DraftBlock(kind="question", label="1", text="1. Test?\nA. 1\nB. 2")],
            backend="cpu",
            parser="stub",
        )

    def close(self) -> None:
        pass


class _FakeServiceManager(ServiceManager):
    def __init__(self, specs: dict[str, Any]) -> None:
        super().__init__(specs, health_probe_fn=lambda _u, _t: False)
        self.calls: list[tuple[str, str]] = []

    def ensure_started(self, name: str) -> ServiceStatus:
        self.calls.append(("ensure_started", name))
        spec = self._require_spec(name)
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
        self.calls.append(("switch_to", target_name))
        return self.ensure_started(target_name)

    def stop_service(self, name: str) -> ServiceStatus:
        self.calls.append(("stop", name))
        spec = self._require_spec(name)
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
        self.calls.append(("restart", name))
        return self.switch_to(name)

    def stop_all_managed(self) -> None:
        pass


def test_settings_roundtrip_persistence_and_hot_reload(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-value")
    cfg_path, prof_path = _write_demo_workspace(tmp_path)
    gcfg = load_global_config(root=tmp_path, config_file=cfg_path)
    kb = load_kb_profile("demo_kb", root=tmp_path, global_cfg=gcfg)
    svc_mgr = _FakeServiceManager(resolve_service_specs(gcfg))

    solver_builds: list[dict[str, Any]] = []
    solver_closes: list[int] = []

    def _solver_factory():
        idx = len(solver_builds) + 1
        solver_builds.append(
            {
                "idx": idx,
                "llm": session.llm_profile_name,
                "budget": session.kb_profile.agent.get("time_budget_sec"),
            }
        )

        class _S:
            def solve(self, _q: str, *, stream: bool = True, on_event=None) -> SolveResult:
                return SolveResult(status="done", answer="最终答案 A", pick="A", elapsed_sec=0.01)

        return _S(), lambda i=idx: solver_closes.append(i)

    session = ExamSession(
        kb_profile=kb,
        store=ExamStore(tmp_path / "run_settings"),
        exam_cfg=resolve_exam_config(gcfg),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: _StubOcr(),
        solver_factory=_solver_factory,
        service_manager=svc_mgr,
        llm_profile_name="qwen-text",
        llm_model="qwen-a",
        solver_text_service="solver_llm",
        vision_service="solver_vlm",
        global_cfg=gcfg,
    )
    app = create_exam_app(session, close_on_shutdown=True)

    with TestClient(app) as client:
        # 1. GET /api/settings returns unified 3-role models schema without leaking secrets.
        r_get = client.get("/api/settings")
        assert r_get.status_code == 200
        body = r_get.json()
        assert "sk-super-secret-value" not in r_get.text
        assert body["models"]["solver_text"] == "qwen-text"
        assert body["models"]["vision"] == "qwen-vision"
        assert body["models"]["embedding"] == "qwen-emb"
        assert body["models"]["profiles"]["qwen-text"]["api_key_configured"] is True
        assert body["models"]["profiles"]["qwen-emb"]["service"] == "embedding_local"
        assert body["tools"]["calculator"]["enabled"] == "auto"

        # 2. Warm up solver once so we can verify idle hot-reload.
        assert client.post("/api/phase/switch-solver").status_code == 200
        deadline = time.time() + 3.0
        while time.time() < deadline and len(solver_builds) < 1:
            time.sleep(0.05)
        assert len(solver_builds) == 1

        # 3. PUT /api/settings updating unified models, services, tools, exam, agent, retrieval.
        payload = {
            "stream_solve": False,
            "models": {
                "solver_text": "qwen-fast",
                "vision": "",
                "embedding": "qwen-emb",
                "profiles": {
                    "qwen-text": body["models"]["profiles"]["qwen-text"],
                    "qwen-fast": {
                        "kind": "chat",
                        "base_url": "http://localhost:8800/v1",
                        "model": "qwen-b-fast",
                        "api_key_env": "OPENAI_API_KEY",
                        "service": "solver_llm",
                        "timeout_sec": 90,
                        "temperature": 0.1,
                        "max_tokens": 8192,
                        "max_retries": 3,
                        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                    },
                    "qwen-emb": {
                        "kind": "embedding",
                        "base_url": "http://127.0.0.1:3034/v1",
                        "model": "qwen3-embedding-0.6b",
                        "api_key_env": "",
                        "service": "embedding_local",
                        "batch_size": 16,
                        "max_batch_chars": 5000,
                        "timeout_sec": 120,
                        "max_retries": 3,
                    },
                },
            },
            "services": {
                "solver_llm": {
                    "start_command": "echo start-llm-v2",
                    "stop_command": "",
                    "health_url": "http://127.0.0.1:3033/health",
                    "startup_timeout_sec": 90,
                    "shutdown_timeout_sec": 15,
                    "exclusive_gpu": True,
                },
                "solver_vlm": {
                    "start_command": "echo start-vlm",
                    "stop_command": "",
                    "health_url": "http://127.0.0.1:3033/health",
                    "startup_timeout_sec": 60,
                    "shutdown_timeout_sec": 10,
                    "exclusive_gpu": True,
                },
                "embedding_local": {
                    "start_command": "echo start-emb",
                    "stop_command": "",
                    "health_url": "http://127.0.0.1:3034/health",
                    "startup_timeout_sec": 60,
                    "shutdown_timeout_sec": 10,
                    "exclusive_gpu": False,
                },
            },
            "exam": {
                "host": "127.0.0.1",
                "port": 8766,
                "auto_switch_after_ocr": False,
                "concurrency": 2,
            },
            "tools": {
                "search_knowledge": {"enabled": True, "default_top_k": 6, "max_top_k": 15},
                "calculator": {
                    "enabled": "always",
                    "max_calls": 3,
                    "max_steps": 30,
                    "gate_extra_keywords": ["带宽", "FLOPS"],
                },
            },
            "agent": {
                "max_tool_rounds": 3,
                "time_budget_sec": 150.0,
                "wrapup_reserve_sec": 30.0,
                "choice_system_prompt": "注意检查边界条件",
            },
            "retrieval": {
                "prefetch_top_k": 10,
                "dense_weight": 1.3,
            },
        }
        r_put = client.put("/api/settings", json=payload)
        assert r_put.status_code == 200
        res = r_put.json()
        assert res["effects"]["persisted_global"] is True
        assert res["effects"]["persisted_kb"] is True
        assert res["effects"]["solver_reloaded"] is True
        assert res["effects"]["restart_server"] is True
        assert "solver_llm" in res["effects"]["restart_services"]
        assert res["state"]["llm_profile"] == "qwen-fast"
        assert res["state"]["llm_model"] == "qwen-b-fast"
        assert res["state"]["stream_solve"] is False

        # Old solver was closed and a new one was built with updated model & budget!
        assert solver_closes == [1]
        assert len(solver_builds) == 2
        assert solver_builds[1]["llm"] == "qwen-fast"
        assert solver_builds[1]["budget"] == 150.0

        # 4. Untouched fields in config.yaml and profile.yaml are strictly preserved; tools live in profile.yaml!
        saved_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert saved_cfg["runtime"] == {"kb_root": "kb", "runs_dir": "runs"}
        assert saved_cfg["downloads"]["embedding"]["sha256"] == "deadbeef123456"
        assert saved_cfg["models"]["profiles"]["qwen-emb"]["batch_size"] == 16
        assert "tools" not in saved_cfg

        saved_prof = yaml.safe_load(prof_path.read_text(encoding="utf-8"))
        assert saved_prof["synonyms"] == [["warp", "线程束"]]
        assert saved_prof["collections"]["notes"]["weight"] == 1.1
        assert saved_prof["tools"]["calculator"]["enabled"] is True
        assert saved_prof["tools"]["calculator"]["gate_extra_keywords"] == ["带宽", "FLOPS"]
        assert saved_prof["agent"]["time_budget_sec"] == 150.0
        assert saved_prof["retrieval"]["prefetch_top_k"] == 10

        # 5. Service control actions work via REST (including embedding_local).
        assert client.post("/api/services/embedding_local/start").status_code == 200
        r_restart = client.post("/api/services/solver_llm/restart")
        assert r_restart.status_code == 200
        assert r_restart.json()["service"]["state"] == "running"
        r_stop = client.post("/api/services/solver_llm/stop")
        assert r_stop.status_code == 200
        assert r_stop.json()["service"]["state"] == "stopped"
        assert client.post("/api/services/solver_llm/invalid").status_code == 400


def test_settings_validation_and_deferred_solver_reload_while_solving(tmp_path: Path) -> None:
    cfg_path, _ = _write_demo_workspace(tmp_path)
    gcfg = load_global_config(root=tmp_path, config_file=cfg_path)
    kb = load_kb_profile("demo_kb", root=tmp_path, global_cfg=gcfg)
    svc_mgr = _FakeServiceManager(resolve_service_specs(gcfg))

    solve_started = threading.Event()
    release_first = threading.Event()
    build_count = 0
    solved_by_build: list[int] = []

    def _solver_factory():
        nonlocal build_count
        build_count += 1
        my_id = build_count

        class _SlowSolver:
            def solve(self, _q: str, *, stream: bool = True, on_event=None) -> SolveResult:
                if my_id == 1:
                    solve_started.set()
                    release_first.wait(timeout=5.0)
                solved_by_build.append(my_id)
                return SolveResult(status="done", answer="最终答案 B", pick="B", elapsed_sec=0.01)

        return _SlowSolver(), lambda: None

    session = ExamSession(
        kb_profile=kb,
        store=ExamStore(tmp_path / "run_deferred"),
        exam_cfg=resolve_exam_config(gcfg),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: _StubOcr(),
        solver_factory=_solver_factory,
        service_manager=svc_mgr,
        llm_profile_name="qwen-text",
        llm_model="qwen-a",
        solver_text_service="solver_llm",
        vision_service="solver_vlm",
        global_cfg=gcfg,
    )
    app = create_exam_app(session, close_on_shutdown=True)

    with TestClient(app) as client:
        # Validation checks
        assert client.put("/api/settings", json={"models": {"profiles": {}}}).status_code == 400
        assert client.put("/api/settings", json={"exam": {"port": 99999}}).status_code == 400
        assert (
            client.put(
                "/api/settings",
                json={"tools": {"search_knowledge": {"default_top_k": 10, "max_top_k": 5}}},
            ).status_code
            == 400
        )

        # Queue 2 items and start solver; first item blocks until released.
        q1 = client.post("/api/items", json={"text": "1. Q1?\nA. 1\nB. 2"}).json()["item"]
        q2 = client.post("/api/items", json={"text": "2. Q2?\nA. 1\nB. 2"}).json()["item"]
        client.post(f"/api/items/{q1['id']}/confirm")
        client.post(f"/api/items/{q2['id']}/confirm")
        client.post("/api/phase/switch-solver")
        assert solve_started.wait(timeout=3.0)

        # While Q1 is solving, update agent budget -> deferred reload (not interrupting Q1).
        r_upd = client.put("/api/settings", json={"agent": {"max_tool_rounds": 2}})
        assert r_upd.status_code == 200
        eff = r_upd.json()["effects"]
        assert eff["solver_reloaded"] is False
        assert eff["solver_reload_pending"] is True

        # Service mutation while solving is rejected cleanly with 409.
        assert client.post("/api/services/solver_llm/stop").status_code == 409

        # Release Q1; Q2 should run on the newly rebuilt solver (#2)!
        release_first.set()
        deadline = time.time() + 5.0
        while time.time() < deadline:
            st = client.get("/api/state").json()
            if st["counts"]["items_done"] == 2:
                break
            time.sleep(0.05)

        assert solved_by_build == [1, 2]
        assert build_count == 2


def test_embedding_backend_starts_bound_service_and_supports_no_api_key() -> None:
    svc_mgr = _FakeServiceManager(
        {"embedding_local": ServiceSpec(name="embedding_local", start_command="echo emb", exclusive_gpu=False)}
    )
    seen_headers: list[dict[str, str]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(req.headers))
        payload = json.loads(req.content.decode("utf-8"))
        vecs = [{"index": i, "embedding": [3.0, 4.0]} for i in range(len(payload["input"]))]
        return httpx.Response(200, json={"data": vecs})

    http_client = httpx.Client(transport=httpx.MockTransport(_handler))
    emb = OpenAIEmbeddingBackend(
        base_url="http://127.0.0.1:3034/v1",
        model="qwen3-embedding-0.6b",
        api_key="",
        service_name="embedding_local",
        service_manager=svc_mgr,
        http_client=http_client,
    )
    try:
        mat = emb.embed_batch(["hello", "world"])
        assert mat.shape == (2, 2)
        assert abs(float(mat[0][0]) - 0.6) < 1e-5
        assert ("ensure_started", "embedding_local") in svc_mgr.calls
        assert "authorization" not in {k.lower() for k in seen_headers[0]}
    finally:
        emb.close()
        http_client.close()
