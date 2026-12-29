"""Installer and model-warmup helper for local offline CPU OCR (RapidOCR + ONNX models)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from typing import Any, Callable

from tome.config import GlobalConfig


def _find_rapidocr_module() -> str:
    for mod in ("rapidocr", "rapidocr_onnxruntime"):
        if importlib.util.find_spec(mod) is not None:
            return mod
    return ""


def is_cpu_ocr_installed(engine: str = "rapidocr") -> bool:
    if engine == "rapidocr":
        return bool(_find_rapidocr_module())
    return False


def _warmup_rapidocr(log: Callable[[str], None]) -> None:
    """Instantiate RapidOCR once so all ONNX model weights are cached locally before offline use."""
    try:
        from rapidocr import RapidOCR
    except ImportError:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[no-redef]
    log("[init] Warming up RapidOCR ONNX models for offline use...")
    RapidOCR()
    log("[init] RapidOCR ONNX models verified locally.")


def ensure_cpu_ocr_installed(
    global_cfg: GlobalConfig,
    *,
    force: bool = False,
    pip_index: str | None = None,
    warmup: bool = True,
    progress_cb: Callable[[str], None] | None = None,
    runner: Callable[..., Any] | None = None,
) -> bool:
    """Ensure the configured CPU OCR package and ONNX models are installed locally.

    Returns True when newly installed, False when already present.
    """
    log = progress_cb or (lambda msg: print(msg, flush=True))
    cpu_cfg = (global_cfg.ocr or {}).get("cpu") or {}
    engine = str(cpu_cfg.get("engine") or "rapidocr").strip().lower()
    if engine != "rapidocr":
        log(f"[init] Unknown CPU OCR engine '{engine}'; skipping automatic install.")
        return False

    package = str(cpu_cfg.get("package") or "rapidocr").strip()
    existing_mod = _find_rapidocr_module()
    if not force and existing_mod:
        spec = importlib.util.find_spec(existing_mod)
        loc = spec.origin if spec and spec.origin else "installed"
        log(f"[init] CPU OCR ready: {existing_mod} ({loc})")
        if warmup:
            _warmup_rapidocr(log)
        return False

    cmd = [sys.executable, "-m", "pip", "install"]
    if force:
        cmd.append("--force-reinstall")
    if pip_index and pip_index.strip():
        cmd.extend(["-i", pip_index.strip()])
    cmd.append(package)

    log(f"[init] Installing CPU OCR package: {' '.join(cmd)}")
    run_fn = runner or subprocess.run
    run_fn(cmd, check=True)
    log(f"[init] CPU OCR installed: {package}")
    if warmup and runner is None:
        _warmup_rapidocr(log)
    return True
