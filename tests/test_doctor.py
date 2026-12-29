"""Unit and integration tests for `tome doctor` and `GET /api/doctor`."""

from __future__ import annotations

import importlib.machinery
import io
import json
import socket
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

import tome.doctor as doctor_mod
from tests.helpers import FakeServiceManager, StubOcr, StubSolver, write_minimal_config
from tome.cli import build_parser, main as cli_main
from tome.config import ExamConfig, load_global_config, load_kb_profile
from tome.doctor import print_doctor_report, run_doctor
from tome.exam import ExamSession, ExamStore
from tome.web import create_exam_app


def _by_id(report_dict: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["id"]: c for c in report_dict["checks"]}


def _make_fake_rapidocr(tmp_path: Path, filenames: list[str]) -> Path:
    """Create a fake rapidocr package tree with specified .onnx files under models/."""
    pkg_dir = tmp_path / "fake_rapidocr_pkg"
    models_dir = pkg_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    for fname in filenames:
        (models_dir / fname).write_bytes(b"ONNX_DUMMY_WEIGHTS")
    return pkg_dir


def _patch_rapidocr(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pkg_dir: Path | None,
    has_onnxruntime: bool = True,
) -> None:
    real_find_spec = importlib.util.find_spec

    def _fake_find_spec(name: str, package: str | None = None):
        if name == "rapidocr":
            if pkg_dir is None:
                return None
            return importlib.machinery.ModuleSpec(
                name="rapidocr",
                loader=None,
                origin=str(pkg_dir / "__init__.py"),
            )
        if name == "rapidocr_onnxruntime":
            return None
        if name == "onnxruntime":
            if not has_onnxruntime:
                return None
            return importlib.machinery.ModuleSpec(name="onnxruntime", loader=None)
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)


def _setup_ready_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    kb_name: str = "demo_kb",
    embedding_model: str = "qwen3-embedding-0.6b",
    manifest_model: str | None = None,
    solver_base_url: str = "http://127.0.0.1:3033/v1",
    vision_base_url: str = "http://localhost:3033/v1",
    embedding_base_url: str = "http://[::1]:3034/v1",
    ocr_backend: str = "cpu",
    extra_services: dict[str, dict[str, Any]] | None = None,
) -> Path:
    root = tmp_path / "ws"
    root.mkdir(parents=True, exist_ok=True)

    # Fake executable binary
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    llama_bin = bin_dir / "llama-server"
    llama_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    llama_bin.chmod(0o755)

    # Fake model files
    models_dir = root / "models"
    (models_dir / "embeddings").mkdir(parents=True, exist_ok=True)
    llm_gguf = models_dir / "solver.gguf"
    mmproj_gguf = models_dir / "mmproj.gguf"
    emb_gguf = models_dir / "embeddings" / "qwen3.gguf"
    for f in (llm_gguf, mmproj_gguf, emb_gguf):
        f.write_bytes(b"GGUF")

    services: dict[str, dict[str, Any]] = {
        "solver_llm": {
            "start_command": f"{llama_bin} -m {llm_gguf} --no-mmproj --host 127.0.0.1 --port 3033",
            "health_url": "http://127.0.0.1:3033/health",
        },
        "solver_vlm": {
            "start_command": f"{llama_bin} --model {llm_gguf} --mmproj {mmproj_gguf} --host 127.0.0.1 --port 3033",
            "health_url": "http://127.0.0.1:3033/health",
        },
        "embedding_local": {
            "start_command": f"{llama_bin} -m models/embeddings/qwen3.gguf --host 127.0.0.1 --port 3034",
            "health_url": "http://127.0.0.1:3034/health",
        },
    }
    if extra_services:
        services.update(extra_services)

    profiles = {
        "local-text": {
            "kind": "chat",
            "base_url": solver_base_url,
            "model": "local-model",
            "service": "solver_llm",
        },
        "local-vision": {
            "kind": "chat",
            "base_url": vision_base_url,
            "model": "local-model",
            "service": "solver_vlm",
        },
        "qwen3-emb": {
            "kind": "embedding",
            "base_url": embedding_base_url,
            "model": embedding_model,
            "service": "embedding_local",
        },
    }
    write_minimal_config(
        root,
        solver_text="local-text",
        vision="local-vision",
        embedding="qwen3-emb",
        profiles=profiles,
        services=services,
        extra={"ocr": {"default_backend": ocr_backend}},
    )

    # Create KB profile + index
    kb_dir = root / "kb" / kb_name
    index_dir = kb_dir / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "profile.yaml").write_text(
        yaml.safe_dump({"name": kb_name, "domain": "OS"}, allow_unicode=True),
        encoding="utf-8",
    )
    (index_dir / "kb.sqlite3").write_bytes(b"SQLITE")
    (index_dir / "vectors.npz").write_bytes(b"NPZ")
    (index_dir / "manifest.json").write_text(
        json.dumps(
            {
                "kb_name": kb_name,
                "embedding_model": manifest_model if manifest_model is not None else embedding_model,
                "chunk_count": 42,
                "dim": 1024,
            }
        ),
        encoding="utf-8",
    )

    pkg_dir = _make_fake_rapidocr(tmp_path, ["PP-OCRv6_det_small.onnx", "PP-OCRv6_rec_small.onnx"])
    _patch_rapidocr(monkeypatch, pkg_dir=pkg_dir, has_onnxruntime=True)
    return root


def test_doctor_all_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _setup_ready_workspace(tmp_path, monkeypatch)
    report = run_doctor(
        root=root,
        kb_name="demo_kb",
        web_port=8765,
        port_probe_fn=lambda _h, _p: False,
    )
    data = report.to_dict()
    assert report.ok is True
    assert data["summary"] == {"pass": 7, "warn": 0, "error": 0}
    assert report.elapsed_ms < 5000
    checks = _by_id(data)
    assert set(checks) == {
        "global_config",
        "service_binaries",
        "service_models",
        "ports",
        "kb_alignment",
        "rapidocr",
        "offline_urls",
    }
    assert all(c["status"] == "ok" for c in data["checks"])
    # Verify --no-mmproj was NOT treated as a model path
    model_paths = [f["flag"] for f in checks["service_models"]["details"]["files"]]
    assert "--no-mmproj" not in model_paths


def test_doctor_missing_and_invalid_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg_dir = _make_fake_rapidocr(tmp_path, ["det.onnx", "rec.onnx"])
    _patch_rapidocr(monkeypatch, pkg_dir=pkg_dir)

    empty_root = tmp_path / "no_cfg"
    empty_root.mkdir()
    report = run_doctor(
        root=empty_root,
        config_file=empty_root / "config.yaml",
        port_probe_fn=lambda _h, _p: False,
    )
    assert report.ok is False
    checks = _by_id(report.to_dict())
    assert checks["global_config"]["status"] == "error"
    assert checks["global_config"]["hint"]

    bad_cfg = empty_root / "bad.yaml"
    bad_cfg.write_text("models: [unclosed", encoding="utf-8")
    report_bad = run_doctor(
        root=empty_root,
        config_file=bad_cfg,
        port_probe_fn=lambda _h, _p: False,
    )
    assert report_bad.ok is False
    assert _by_id(report_bad.to_dict())["global_config"]["status"] == "error"


def test_doctor_missing_gguf_and_mmproj(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _setup_ready_workspace(tmp_path, monkeypatch)
    (root / "models" / "mmproj.gguf").unlink()

    report = run_doctor(
        root=root,
        kb_name="demo_kb",
        port_probe_fn=lambda _h, _p: False,
    )
    assert report.ok is False
    checks = _by_id(report.to_dict())
    assert checks["service_binaries"]["status"] == "ok"
    assert checks["service_models"]["status"] == "error"
    assert "mmproj.gguf" in checks["service_models"]["message"]

    # Also check .bin token in unused service -> warn (not error)
    (root / "models" / "mmproj.gguf").write_bytes(b"GGUF")
    cfg_path = root / "config.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw["services"]["unused_svc"] = {
        "start_command": f"{root / 'bin' / 'llama-server'} models/missing_extra.bin",
        "health_url": "http://127.0.0.1:3099/health",
    }
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    report_warn = run_doctor(root=root, port_probe_fn=lambda _h, _p: False)
    assert report_warn.ok is True
    checks_w = _by_id(report_warn.to_dict())
    assert checks_w["service_models"]["status"] == "warn"
    assert "missing_extra.bin" in checks_w["service_models"]["message"]


def test_doctor_missing_binary_and_undefined_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _setup_ready_workspace(tmp_path, monkeypatch)
    (root / "bin" / "llama-server").unlink()

    report = run_doctor(root=root, port_probe_fn=lambda _h, _p: False)
    assert report.ok is False
    checks = _by_id(report.to_dict())
    assert checks["service_binaries"]["status"] == "error"
    assert "llama-server" in checks["service_binaries"]["message"]

    # Undefined service referenced by active role
    cfg_path = root / "config.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw["models"]["profiles"]["local-text"]["service"] = "ghost_service"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    report_ghost = run_doctor(root=root, port_probe_fn=lambda _h, _p: False)
    assert report_ghost.ok is False
    assert "ghost_service" in _by_id(report_ghost.to_dict())["service_binaries"]["message"]


def test_doctor_port_states_and_real_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _setup_ready_workspace(tmp_path, monkeypatch)

    # Bind a real ephemeral loopback socket to simulate an occupied web port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        occupied_web_port = srv.getsockname()[1]

        # Not excluded -> error
        rep_occ = run_doctor(
            root=root,
            web_port=occupied_web_port,
            port_probe_fn=lambda h, p: True if p == occupied_web_port else False,
        )
        assert rep_occ.ok is False
        p_chk = _by_id(rep_occ.to_dict())["ports"]
        assert p_chk["status"] == "error"
        assert str(occupied_web_port) in p_chk["message"]

        # Real socket probe (no mock) when web port is occupied
        rep_real = run_doctor(
            root=root,
            web_port=occupied_web_port,
            exclude_ports={3033, 3034},
        )
        assert _by_id(rep_real.to_dict())["ports"]["status"] == "error"

        # Excluded (as called from /api/doctor) -> ok
        rep_excl = run_doctor(
            root=root,
            web_port=occupied_web_port,
            exclude_ports={occupied_web_port, 3033, 3034},
        )
        assert rep_excl.ok is True
        p_excl = _by_id(rep_excl.to_dict())["ports"]
        assert p_excl["status"] == "ok"
        web_entry = next(x for x in p_excl["details"]["ports"] if x["port"] == occupied_web_port)
        assert web_entry["state"] == "excluded"

    # Service port occupied by healthy local service -> ok (service_running)
    rep_healthy = run_doctor(
        root=root,
        web_port=8765,
        port_probe_fn=lambda _h, p: p == 3034,
        health_probe_fn=lambda url: "3034" in url,
    )
    assert rep_healthy.ok is True
    p_healthy = _by_id(rep_healthy.to_dict())["ports"]
    assert p_healthy["status"] == "ok"
    assert "3034" in p_healthy["message"] and "healthy" in p_healthy["message"]
    e3034 = next(x for x in p_healthy["details"]["ports"] if x["port"] == 3034)
    assert e3034["state"] == "service_running"

    # Service port occupied by unexpected process (health check fails) -> error
    rep_conflict = run_doctor(
        root=root,
        web_port=8765,
        port_probe_fn=lambda _h, p: p == 3033,
        health_probe_fn=lambda _url: False,
    )
    assert rep_conflict.ok is False
    p_conf = _by_id(rep_conflict.to_dict())["ports"]
    assert p_conf["status"] == "error"
    e3033 = next(x for x in p_conf["details"]["ports"] if x["port"] == 3033)
    assert e3033["state"] == "occupied_conflict"

    # Web port colliding with configured service port -> error (port_collision)
    rep_collide = run_doctor(
        root=root,
        web_port=3033,
        port_probe_fn=lambda _h, _p: False,
    )
    assert rep_collide.ok is False
    p_col = _by_id(rep_collide.to_dict())["ports"]
    assert p_col["status"] == "error"
    e_col = next(x for x in p_col["details"]["ports"] if x["port"] == 3033)
    assert e_col["state"] == "port_collision"


def test_doctor_command_parsing_which_env_and_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _setup_ready_workspace(tmp_path, monkeypatch)
    # Put bin/ on PATH so bare `llama-server` resolves via shutil.which
    monkeypatch.setenv("PATH", f"{root / 'bin'}")
    cfg_path = root / "config.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw["services"]["solver_llm"]["start_command"] = (
        "CUDA_VISIBLE_DEVICES=0 llama-server --model=models/solver.gguf --port=3033"
    )
    raw["services"]["solver_vlm"]["start_command"] = [
        "llama-server",
        "-m",
        "models/solver.gguf",
        "--mmproj=models/mmproj.gguf",
        "--port",
        "3033",
    ]
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    rep = run_doctor(root=root, kb_name="demo_kb", port_probe_fn=lambda _h, _p: False)
    assert rep.ok is True
    checks = _by_id(rep.to_dict())
    assert checks["service_binaries"]["status"] == "ok"
    assert checks["service_models"]["status"] == "ok"


def test_doctor_unwraps_systemd_run_and_common_wrappers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _setup_ready_workspace(tmp_path, monkeypatch)
    bin_dir = root / "bin"
    # Create fake wrapper binaries alongside llama-server
    for wrapper_name in ("systemd-run", "nohup", "nice", "stdbuf"):
        w = bin_dir / wrapper_name
        w.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        w.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))

    cfg_path = root / "config.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    # Case 1: valid wrapper + valid target binary + wrapper `-p MemorySwapMax=0` does not pollute port parsing
    raw["services"]["solver_llm"]["start_command"] = (
        "systemd-run --user --scope -p MemorySwapMax=0 -- "
        "llama-server -m models/solver.gguf --no-mmproj --host 127.0.0.1 --port 3033"
    )
    raw["services"]["solver_vlm"]["start_command"] = (
        "nohup nice -n 5 stdbuf -oL llama-server -m models/solver.gguf --mmproj models/mmproj.gguf --port 3033"
    )
    # Remove health_url on solver_llm to verify port 3033 is parsed cleanly from wrapped target args, not `-p MemorySwapMax=0`
    raw["services"]["solver_llm"]["health_url"] = ""
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    rep_ok = run_doctor(root=root, kb_name="demo_kb", port_probe_fn=lambda _h, _p: False)
    assert rep_ok.ok is True
    checks_ok = _by_id(rep_ok.to_dict())
    assert checks_ok["service_binaries"]["status"] == "ok"
    assert checks_ok["service_models"]["status"] == "ok"
    svc_llm = next(
        s for s in checks_ok["service_binaries"]["details"]["services"] if s["service"] == "solver_llm"
    )
    assert svc_llm["executable"] == "llama-server"
    assert svc_llm["wrappers"][0]["executable"] == "systemd-run"
    assert svc_llm["wrappers"][0]["exists"] is True
    port_3033 = next(p for p in checks_ok["ports"]["details"]["ports"] if p["port"] == 3033)
    assert "solver_llm" in port_3033["services"]

    # Case 2: wrapper exists, but wrapped target binary is missing -> MUST fail service_binaries
    raw["services"]["solver_llm"]["start_command"] = (
        "systemd-run --user --scope -p MemorySwapMax=0 -- "
        "missing-llama-bin -m models/solver.gguf --port 3033"
    )
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    rep_missing_target = run_doctor(root=root, kb_name="demo_kb", port_probe_fn=lambda _h, _p: False)
    assert rep_missing_target.ok is False
    bin_chk = _by_id(rep_missing_target.to_dict())["service_binaries"]
    assert bin_chk["status"] == "error"
    assert "missing-llama-bin" in bin_chk["message"]

    # Case 3: wrapped target binary exists, but wrapper itself is missing -> MUST fail service_binaries
    raw["services"]["solver_llm"]["start_command"] = (
        "systemd-run --user --scope -p MemorySwapMax=0 -- "
        "llama-server -m models/solver.gguf --port 3033"
    )
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    (bin_dir / "systemd-run").unlink()

    rep_missing_wrapper = run_doctor(root=root, kb_name="demo_kb", port_probe_fn=lambda _h, _p: False)
    assert rep_missing_wrapper.ok is False
    bin_chk_w = _by_id(rep_missing_wrapper.to_dict())["service_binaries"]
    assert bin_chk_w["status"] == "error"
    assert "systemd-run" in bin_chk_w["message"]


def test_doctor_kb_embedding_alignment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Mismatch between manifest embedding_model and active models.embedding
    root = _setup_ready_workspace(
        tmp_path,
        monkeypatch,
        embedding_model="qwen3-embedding-0.6b",
        manifest_model="bge-large-zh-v1.5",
    )
    rep_mis = run_doctor(root=root, kb_name="demo_kb", port_probe_fn=lambda _h, _p: False)
    assert rep_mis.ok is False
    kb_chk = _by_id(rep_mis.to_dict())["kb_alignment"]
    assert kb_chk["status"] == "error"
    assert "bge-large-zh-v1.5" in kb_chk["message"]
    assert "qwen3-embedding-0.6b" in kb_chk["message"]

    # Missing manifest.json
    (root / "kb" / "demo_kb" / "index" / "manifest.json").unlink()
    rep_noman = run_doctor(root=root, kb_name="demo_kb", port_probe_fn=lambda _h, _p: False)
    assert _by_id(rep_noman.to_dict())["kb_alignment"]["status"] == "error"

    # Nonexistent KB
    rep_nokb = run_doctor(root=root, kb_name="missing_kb", port_probe_fn=lambda _h, _p: False)
    assert _by_id(rep_nokb.to_dict())["kb_alignment"]["status"] == "error"

    # When kb_name omitted, kb_alignment is not emitted
    rep_none = run_doctor(root=root, kb_name=None, port_probe_fn=lambda _h, _p: False)
    assert "kb_alignment" not in _by_id(rep_none.to_dict())


def test_doctor_rapidocr_present_and_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _setup_ready_workspace(tmp_path, monkeypatch, ocr_backend="cpu")

    # RapidOCR not installed at all -> error when default_backend=cpu
    _patch_rapidocr(monkeypatch, pkg_dir=None)
    rep_missing = run_doctor(root=root, port_probe_fn=lambda _h, _p: False)
    assert rep_missing.ok is False
    assert _by_id(rep_missing.to_dict())["rapidocr"]["status"] == "error"

    # RapidOCR installed but missing ONNX weights -> error
    empty_pkg = _make_fake_rapidocr(tmp_path / "empty_ocr", [])
    _patch_rapidocr(monkeypatch, pkg_dir=empty_pkg)
    rep_empty = run_doctor(root=root, port_probe_fn=lambda _h, _p: False)
    assert rep_empty.ok is False
    assert _by_id(rep_empty.to_dict())["rapidocr"]["status"] == "error"

    # RapidOCR missing rec model -> error
    partial_pkg = _make_fake_rapidocr(tmp_path / "partial_ocr", ["PP-OCRv6_det.onnx"])
    _patch_rapidocr(monkeypatch, pkg_dir=partial_pkg)
    rep_partial = run_doctor(root=root, port_probe_fn=lambda _h, _p: False)
    assert rep_partial.ok is False
    chk_partial = _by_id(rep_partial.to_dict())["rapidocr"]
    assert chk_partial["status"] == "error"
    assert "rec" in chk_partial["message"]

    # RapidOCR installed & weights exist, but onnxruntime missing -> error
    full_pkg = _make_fake_rapidocr(tmp_path / "full_ocr", ["det.onnx", "rec.onnx"])
    _patch_rapidocr(monkeypatch, pkg_dir=full_pkg, has_onnxruntime=False)
    rep_no_ort = run_doctor(root=root, port_probe_fn=lambda _h, _p: False)
    assert _by_id(rep_no_ort.to_dict())["rapidocr"]["status"] == "error"

    # When ocr.default_backend=vlm and rapidocr missing -> warn (non-blocking)
    root_vlm = _setup_ready_workspace(tmp_path / "vlm_ws", monkeypatch, ocr_backend="vlm")
    _patch_rapidocr(monkeypatch, pkg_dir=None)
    rep_vlm = run_doctor(root=root_vlm, port_probe_fn=lambda _h, _p: False)
    assert rep_vlm.ok is True
    assert _by_id(rep_vlm.to_dict())["rapidocr"]["status"] == "warn"


def test_doctor_offline_url_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Public/non-loopback base_url -> warn (exit 0 allowed, warning surfaced)
    root = _setup_ready_workspace(
        tmp_path,
        monkeypatch,
        solver_base_url="https://api.openai.com/v1",
        vision_base_url="http://0.0.0.0:3033/v1",
        embedding_base_url="http://127.0.0.1:3034/v1",
    )
    rep = run_doctor(root=root, port_probe_fn=lambda _h, _p: False)
    assert rep.ok is True
    url_chk = _by_id(rep.to_dict())["offline_urls"]
    assert url_chk["status"] == "warn"
    assert "api.openai.com" in url_chk["message"]
    assert rep.summary["warn"] == 1


def test_cli_doctor_flags_json_and_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = build_parser().parse_args(["doctor", "--kb", "os_exam", "--web-port", "9001", "--json"])
    assert (args.command, args.kb, args.web_port, args.json) == ("doctor", "os_exam", 9001, True)

    defaults = build_parser().parse_args(["doctor"])
    assert (defaults.kb, defaults.web_port, defaults.json) == (None, 8765, False)

    root = _setup_ready_workspace(tmp_path, monkeypatch)
    monkeypatch.chdir(root)
    monkeypatch.setattr(doctor_mod, "_default_port_probe", lambda _h, _p, timeout=0.25: False)

    # All pass -> exit 0 + valid JSON
    rc_ok = cli_main(["doctor", "--kb", "demo_kb", "--web-port", "8765", "--json"])
    assert rc_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["summary"] == {"pass": 7, "warn": 0, "error": 0}
    assert payload["kb_name"] == "demo_kb"

    # Human-readable terminal output -> exit 0
    rc_table = cli_main(["doctor", "--kb", "demo_kb"])
    assert rc_table == 0
    table_out = capsys.readouterr().out
    assert "Tome Pre-Exam Doctor" in table_out
    assert "READY" in table_out

    # Plain fallback output when Rich is unavailable
    buf = io.StringIO()
    monkeypatch.setitem(sys.modules, "rich.console", None)
    print_doctor_report(run_doctor(root=root, kb_name="demo_kb"), stream=buf)
    plain_out = buf.getvalue()
    assert "[PASS]" in plain_out
    assert "READY" in plain_out

    # Warning-only (non-loopback URL) -> exit 0
    cfg_path = root / "config.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw["models"]["profiles"]["local-text"]["base_url"] = "https://api.example.com/v1"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    rc_warn = cli_main(["doctor", "--kb", "demo_kb", "--json"])
    assert rc_warn == 0
    warn_payload = json.loads(capsys.readouterr().out)
    assert warn_payload["ok"] is True
    assert warn_payload["summary"]["warn"] >= 1

    # Error (missing gguf) -> exit 1
    (root / "models" / "solver.gguf").unlink()
    rc_err = cli_main(["doctor", "--kb", "demo_kb", "--json"])
    assert rc_err == 1
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["ok"] is False
    assert err_payload["summary"]["error"] >= 1


def test_web_api_doctor_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _setup_ready_workspace(tmp_path, monkeypatch, kb_name="demo_kb")
    gcfg = load_global_config(root=root)
    kb_prof = load_kb_profile("demo_kb", global_cfg=gcfg)

    # Occupy an ephemeral port to verify /api/doctor skips port-occupied failure for active web port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        active_web_port = srv.getsockname()[1]

        # Stub service ports free while letting active_web_port be tested via real exclusion
        real_probe = doctor_mod._default_port_probe
        monkeypatch.setattr(
            doctor_mod,
            "_default_port_probe",
            lambda h, p, timeout=0.25: real_probe(h, p, timeout=timeout) if p == active_web_port else False,
        )

        session = ExamSession(
            kb_profile=kb_prof,
            store=ExamStore(tmp_path / "run_doctor"),
            exam_cfg=ExamConfig(port=active_web_port, auto_switch_after_ocr=False),
            ocr_backend_name="cpu",
            ocr_factory=lambda _k: StubOcr(),
            solver_factory=lambda: (StubSolver(), lambda: None),
            service_manager=FakeServiceManager(),
            solver_text_service="solver_llm",
            global_cfg=gcfg,
        )
        with TestClient(
            create_exam_app(session, close_on_shutdown=True, web_port=active_web_port)
        ) as client:
            resp = client.get("/api/doctor")
            assert resp.status_code == 200
            body = resp.json()
            assert body["ok"] is True
            assert body["kb_name"] == "demo_kb"
            assert body["summary"] == {"pass": 7, "warn": 0, "error": 0}
            checks = _by_id(body)
            assert checks["kb_alignment"]["status"] == "ok"
            web_port_entry = next(
                x for x in checks["ports"]["details"]["ports"] if x["port"] == active_web_port
            )
            assert web_port_entry["state"] == "excluded"
