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

from tests.helpers import FakeServiceManager, StubOcr, StubSolver, wait_until, write_minimal_config
from tome.config import (
    init_kb,
    load_global_config,
    load_kb_profile,
    resolve_exam_config,
    resolve_service_specs,
    set_yaml_value,
)
from tome.embeddings import OpenAIEmbeddingBackend
from tome.exam import ExamSession, ExamStore
from tome.models import SolveResult
from tome.services import ServiceSpec
from tome.web import create_exam_app


def _setup_workspace(tmp_path: Path) -> tuple[Path, Path]:
    cfg_path = write_minimal_config(
        tmp_path,
        solver_text="qwen-text",
        vision="qwen-vision",
        embedding="qwen-emb",
        profiles={
            "qwen-text": {
                "kind": "chat",
                "base_url": "http://localhost:8800/v1",
                "model": "qwen-a",
                "api_key_env": "OPENAI_API_KEY",
                "service": "solver_llm",
            },
            "qwen-vision": {
                "kind": "chat",
                "base_url": "http://localhost:8800/v1",
                "model": "qwen-a-vl",
                "api_key_env": "OPENAI_API_KEY",
                "service": "solver_vlm",
            },
            "qwen-emb": {
                "kind": "embedding",
                "base_url": "http://127.0.0.1:3034/v1",
                "model": "qwen3-embedding-0.6b",
                "api_key_env": "",
                "service": "embedding_local",
            },
        },
        services={
            "solver_llm": {"start_command": "echo llm", "health_url": "http://127.0.0.1:3033/health", "exclusive_gpu": True},
            "solver_vlm": {"start_command": "echo vlm", "health_url": "http://127.0.0.1:3033/health", "exclusive_gpu": True},
            "embedding_local": {"start_command": "echo emb", "health_url": "http://127.0.0.1:3034/health", "exclusive_gpu": False},
        },
        downloads={"embedding": {"model_path": "models/embeddings/demo.gguf", "sha256": "deadbeef123456"}},
    )
    gcfg = load_global_config(root=tmp_path, config_file=cfg_path)
    kb = init_kb("demo_kb", domain="Demo", global_cfg=gcfg)
    set_yaml_value(kb.profile_path, "tools.python_calc.enabled", False)
    set_yaml_value(kb.profile_path, "synonyms", [["warp", "线程束"]])
    return cfg_path, kb.profile_path


def test_settings_roundtrip_persistence_and_hot_reload(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-value")
    cfg_path, prof_path = _setup_workspace(tmp_path)
    gcfg = load_global_config(root=tmp_path, config_file=cfg_path)
    kb = load_kb_profile("demo_kb", root=tmp_path, global_cfg=gcfg)
    svc_mgr = FakeServiceManager(resolve_service_specs(gcfg))

    solver_builds: list[tuple[str, float]] = []
    solver_closes: list[int] = []

    def _solver_factory():
        idx = len(solver_builds) + 1
        solver_builds.append((session.llm_profile_name, float(session.kb_profile.agent["time_budget_sec"])))
        return StubSolver("A"), lambda i=idx: solver_closes.append(i)

    session = ExamSession(
        kb_profile=kb,
        store=ExamStore(tmp_path / "run_settings"),
        exam_cfg=resolve_exam_config(gcfg),
        ocr_backend_name="cpu",
        ocr_factory=lambda _k: StubOcr(),
        solver_factory=_solver_factory,
        service_manager=svc_mgr,
        llm_profile_name="qwen-text",
        llm_model="qwen-a",
        solver_text_service="solver_llm",
        vision_service="solver_vlm",
        global_cfg=gcfg,
    )
    with TestClient(create_exam_app(session, close_on_shutdown=True)) as client:
        # 1. GET never leaks secrets and exposes unified 3-role schema + per-KB tools.
        r_get = client.get("/api/settings")
        assert r_get.status_code == 200
        body = r_get.json()
        assert "sk-super-secret-value" not in r_get.text
        assert body["models"]["profiles"]["qwen-text"]["api_key_configured"] is True
        assert body["models"]["profiles"]["qwen-emb"]["service"] == "embedding_local"
        assert body["tools"]["search_knowledge"]["max_output_chars"] == 4000
        assert "tool_char_budget" not in body["retrieval"]
        assert body["tools"]["python_calc"]["enabled"] is False
        assert "gate_extra_keywords" not in body["tools"]["python_calc"]
        assert body["tools"]["python_calc"]["python_executable"] == ""
        assert body["tools"]["python_calc"]["custom_injections"] == []
        assert "python_calc_environments" in body
        assert len(body["python_calc_environments"]) >= 1
        assert "python_calc_library_catalog" in body
        assert "python_calc_library_catalog" not in body["tools"]
        catalog_names = [item["name"] for item in body["python_calc_library_catalog"]]
        assert "numpy" in catalog_names
        assert "scipy" in catalog_names

        # Static and index responses must disable browser caching so UI updates always show immediately.
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "no-cache" in r_index.headers.get("cache-control", "").lower()
        r_js = client.get("/static/settings.js")
        assert r_js.status_code == 200
        assert "no-cache" in r_js.headers.get("cache-control", "").lower()
        assert "工具配置" in r_index.text
        assert "renderToolsTab" in r_js.text

        # 2. Warm up solver once, then PUT partial updates across global & KB settings.
        assert client.post("/api/phase/switch-solver").status_code == 200
        wait_until(lambda: len(solver_builds) >= 1)

        next_profs = dict(body["models"]["profiles"])
        next_profs["qwen-fast"] = {
            "kind": "chat",
            "base_url": "http://localhost:8800/v1",
            "model": "qwen-b-fast",
            "api_key_env": "OPENAI_API_KEY",
            "service": "solver_llm",
            "max_tokens": 8192,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        next_profs["qwen-emb"]["batch_size"] = 16
        next_svcs = dict(body["services"])
        next_svcs["solver_llm"] = {**next_svcs["solver_llm"], "start_command": "echo llm-v2"}

        # Inject a legacy retrieval.tool_char_budget on disk and verify PUT cleans it up.
        set_yaml_value(prof_path, "retrieval.tool_char_budget", 2222)

        res = client.put(
            "/api/settings",
            json={
                "stream_solve": False,
                "models": {"solver_text": "qwen-fast", "vision": "", "embedding": "qwen-emb", "profiles": next_profs},
                "services": next_svcs,
                "exam": {"port": 8766, "auto_switch_after_ocr": False, "concurrency": 2},
                "tools": {
                    "search_knowledge": {
                        "max_output_chars": 3600,
                    },
                    "python_calc": {
                        "enabled": True,
                        "timeout_sec": 8.0,
                        "memory_limit_mb": 768,
                        "max_output_chars": 1500,
                        "libraries": ["numpy", "sympy"],
                    },
                },
                "agent": {"time_budget_sec": 150.0, "max_tool_rounds": 3},
                "retrieval": {"prefetch_top_k": 10},
            },
        ).json()

        assert res["effects"]["persisted_global"] is True
        assert res["effects"]["persisted_kb"] is True
        assert res["effects"]["solver_reloaded"] is True
        assert res["effects"]["restart_server"] is True
        assert "solver_llm" in res["effects"]["restart_services"]
        assert res["state"]["llm_profile"] == "qwen-fast"
        assert res["state"]["llm_model"] == "qwen-b-fast"
        assert res["state"]["stream_solve"] is False
        assert solver_closes == [1]
        assert solver_builds[1] == ("qwen-fast", 150.0)

        # Untouched fields preserved; tools live in profile.yaml (not config.yaml).
        saved_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert saved_cfg["downloads"]["embedding"]["sha256"] == "deadbeef123456"
        assert saved_cfg["models"]["profiles"]["qwen-emb"]["batch_size"] == 16
        assert "tools" not in saved_cfg

        saved_prof = yaml.safe_load(prof_path.read_text(encoding="utf-8"))
        assert saved_prof["synonyms"] == [["warp", "线程束"]]
        assert saved_prof["tools"]["search_knowledge"]["max_output_chars"] == 3600
        assert "tool_char_budget" not in saved_prof["retrieval"]
        assert saved_prof["retrieval"]["prefetch_top_k"] == 10
        assert saved_prof["tools"]["python_calc"]["enabled"] is True
        assert saved_prof["tools"]["python_calc"]["timeout_sec"] == 8.0
        assert saved_prof["tools"]["python_calc"]["memory_limit_mb"] == 768
        assert saved_prof["tools"]["python_calc"]["max_output_chars"] == 1500
        assert saved_prof["tools"]["python_calc"]["libraries"] == ["numpy", "sympy"]
        assert "gate_extra_keywords" not in saved_prof["tools"]["python_calc"]

        # Reject invalid library name, blacklisted custom injection, and nonexistent interpreter.
        r_bad = client.put("/api/settings", json={"tools": {"python_calc": {"libraries": ["nonexistent_lib"]}}})
        assert r_bad.status_code == 400
        r_bad_inj = client.put(
            "/api/settings",
            json={"tools": {"python_calc": {"custom_injections": [{"kind": "module", "target": "os"}]}}},
        )
        assert r_bad_inj.status_code == 400
        r_bad_exe = client.put(
            "/api/settings",
            json={"tools": {"python_calc": {"python_executable": "/nonexistent/python_xyz"}}},
        )
        assert r_bad_exe.status_code == 400

        # Persist valid custom injection & verify probe + inspect-module endpoints.
        r_inj = client.put(
            "/api/settings",
            json={
                "tools": {
                    "python_calc": {
                        "custom_injections": [
                            {"kind": "symbol", "target": "math.gcd", "alias": "my_gcd", "hint": "最大公约数"}
                        ]
                    }
                }
            },
        )
        assert r_inj.status_code == 200
        saved_prof = yaml.safe_load(prof_path.read_text(encoding="utf-8"))
        assert saved_prof["tools"]["python_calc"]["custom_injections"] == [
            {"kind": "symbol", "target": "math.gcd", "alias": "my_gcd", "hint": "最大公约数"}
        ]

        r_probe = client.post(
            "/api/tools/python-calc/probe",
            json={
                "python_executable": "",
                "libraries": ["numpy"],
                "custom_injections": [
                    {"kind": "symbol", "target": "math.gcd", "alias": "my_gcd"},
                    {"kind": "module", "target": "missing_pkg_12345"},
                ],
            },
        )
        assert r_probe.status_code == 200
        probe_data = r_probe.json()
        assert probe_data["python_version"]
        assert [x["status"] for x in probe_data["custom_results"]] == ["ok", "missing_module"]

        r_insp = client.post(
            "/api/tools/python-calc/inspect-module",
            json={"python_executable": "", "module": "math", "query": "gcd", "limit": 10},
        )
        assert r_insp.status_code == 200
        assert any(s["name"] == "gcd" for s in r_insp.json()["symbols"])

        r_insp_blk = client.post(
            "/api/tools/python-calc/inspect-module",
            json={"python_executable": "", "module": "os"},
        )
        assert r_insp_blk.status_code == 400
        assert saved_prof["agent"]["time_budget_sec"] == 150.0
        assert saved_prof["retrieval"]["prefetch_top_k"] == 10

        # Service control REST actions.
        assert client.post("/api/services/embedding_local/start").status_code == 200
        assert client.post("/api/services/solver_llm/restart").json()["service"]["state"] == "running"
        assert client.post("/api/services/solver_llm/stop").json()["service"]["state"] == "stopped"
        assert client.post("/api/services/solver_llm/invalid").status_code == 400


def test_settings_validation_and_deferred_solver_reload_while_solving(tmp_path: Path) -> None:
    cfg_path, _ = _setup_workspace(tmp_path)
    gcfg = load_global_config(root=tmp_path, config_file=cfg_path)
    kb = load_kb_profile("demo_kb", root=tmp_path, global_cfg=gcfg)
    svc_mgr = FakeServiceManager(resolve_service_specs(gcfg))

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
        ocr_factory=lambda _k: StubOcr(),
        solver_factory=_solver_factory,
        service_manager=svc_mgr,
        llm_profile_name="qwen-text",
        llm_model="qwen-a",
        solver_text_service="solver_llm",
        vision_service="solver_vlm",
        global_cfg=gcfg,
    )
    with TestClient(create_exam_app(session, close_on_shutdown=True)) as client:
        assert client.put("/api/settings", json={"models": {"profiles": {}}}).status_code == 400
        assert client.put("/api/settings", json={"exam": {"port": 99999}}).status_code == 400
        assert (
            client.put("/api/settings", json={"tools": {"search_knowledge": {"default_top_k": 10, "max_top_k": 5}}}).status_code
            == 400
        )
        # Single-field partial updates cannot bypass default_top_k <= max_top_k.
        assert (
            client.put("/api/settings", json={"tools": {"search_knowledge": {"default_top_k": 20}}}).status_code
            == 400
        )
        assert (
            client.put("/api/settings", json={"tools": {"search_knowledge": {"max_top_k": 2}}}).status_code
            == 400
        )
        # search_knowledge.max_output_chars range checks.
        assert (
            client.put("/api/settings", json={"tools": {"search_knowledge": {"max_output_chars": 100}}}).status_code
            == 400
        )
        assert (
            client.put("/api/settings", json={"tools": {"search_knowledge": {"max_output_chars": 50000}}}).status_code
            == 400
        )
        # String "false" normalizes to boolean False for search_knowledge.enabled.
        r_str_off = client.put("/api/settings", json={"tools": {"search_knowledge": {"enabled": "false"}}})
        assert r_str_off.status_code == 200
        assert r_str_off.json()["settings"]["tools"]["search_knowledge"]["enabled"] is False

        q1 = client.post("/api/items", json={"text": "1. Q1?\nA. 1\nB. 2"}).json()["item"]
        q2 = client.post("/api/items", json={"text": "2. Q2?\nA. 1\nB. 2"}).json()["item"]
        client.post(f"/api/items/{q1['id']}/confirm")
        client.post(f"/api/items/{q2['id']}/confirm")
        client.post("/api/phase/switch-solver")
        assert solve_started.wait(timeout=3.0)

        # Updating while Q1 is solving defers reload until before Q2; service stop returns 409.
        eff = client.put("/api/settings", json={"agent": {"max_tool_rounds": 2}}).json()["effects"]
        assert eff["solver_reloaded"] is False
        assert eff["solver_reload_pending"] is True
        assert client.post("/api/services/solver_llm/stop").status_code == 409

        release_first.set()
        wait_until(lambda: client.get("/api/state").json()["counts"]["items_done"] == 2)
        assert solved_by_build == [1, 2]
        assert build_count == 2


def test_embedding_backend_starts_bound_service_and_supports_no_api_key() -> None:
    svc_mgr = FakeServiceManager(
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
        assert ("start", "embedding_local") in svc_mgr.actions
        assert "authorization" not in {k.lower() for k in seen_headers[0]}
    finally:
        emb.close()
        http_client.close()
