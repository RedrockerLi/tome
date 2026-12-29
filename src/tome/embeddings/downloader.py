"""Resumable, SHA256-verified downloader for local GGUF embedding models."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Callable

import httpx

from tome.config import GlobalConfig

DEFAULT_MIRRORS = ("https://hf-mirror.com", "https://huggingface.co")


def _fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if val < 1024.0 or unit == "GiB":
            return f"{val:.2f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.2f} GiB"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_mirrors(cfg: dict, mirror_override: str | None) -> list[str]:
    base_list = [str(m).rstrip("/") for m in (cfg.get("mirrors") or DEFAULT_MIRRORS) if str(m).strip()]
    if not base_list:
        base_list = list(DEFAULT_MIRRORS)
    if mirror_override:
        first = mirror_override.strip().rstrip("/")
        if first:
            return [first, *[m for m in base_list if m != first]]
    return base_list


def _is_valid_existing(path: Path, expected_size: int, expected_sha256: str, verify_sha256: bool, log: Callable[[str], None]) -> bool:
    if not path.is_file():
        return False
    actual_size = path.stat().st_size
    if expected_size > 0 and actual_size != expected_size:
        log(f"[model] Size mismatch on {path.name}: actual={actual_size}, expected={expected_size}; will re-download.")
        return False
    if verify_sha256 and expected_sha256:
        log(f"[model] Verifying SHA256 for {path.name}...")
        digest = _sha256_file(path)
        if digest.lower() != expected_sha256.lower():
            log(f"[model] SHA256 mismatch on {path.name} ({digest[:16]}...); will re-download.")
            return False
        log(f"[model] SHA256 OK ({digest[:16]}...).")
    return True


def download_embedding_model(
    global_cfg: GlobalConfig,
    *,
    mirror_override: str | None = None,
    verify_sha256: bool = True,
    force: bool = False,
    http_client: httpx.Client | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> Path:
    """Ensure the configured local GGUF embedding model exists and passes verification."""
    log = progress_cb or (lambda msg: print(msg, flush=True))
    cfg = (global_cfg.downloads or {}).get("embedding") or {}

    raw_model_path = str(cfg.get("model_path") or "").strip()
    if not raw_model_path:
        raise ValueError("downloads.embedding.model_path is not configured in config.yaml.")
    dest = Path(raw_model_path)
    if not dest.is_absolute():
        dest = (global_cfg.root / dest).resolve()

    repo = str(cfg.get("repo") or "").strip()
    filename = str(cfg.get("filename") or dest.name).strip()
    revision = str(cfg.get("revision") or "main").strip()
    expected_size = int(cfg.get("size_bytes") or 0)
    expected_sha256 = str(cfg.get("sha256") or "").strip()

    if not force and _is_valid_existing(dest, expected_size, expected_sha256, verify_sha256, log):
        log(f"[model] Ready: {dest} ({_fmt_bytes(dest.stat().st_size)})")
        return dest

    if not repo or not filename:
        raise ValueError(
            "downloads.embedding.repo and filename must be configured in config.yaml to download the model."
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if force:
        dest.unlink(missing_ok=True)
        part.unlink(missing_ok=True)

    mirrors = _resolve_mirrors(cfg, mirror_override)
    owns_client = http_client is None
    client = http_client or httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(60.0, connect=20.0),
    )

    last_err: Exception | None = None
    try:
        for mirror in mirrors:
            url = f"{mirror}/{repo}/resolve/{revision}/{filename}"
            existing = part.stat().st_size if part.is_file() else 0
            if expected_size > 0 and existing > expected_size:
                part.unlink(missing_ok=True)
                existing = 0

            headers = {"User-Agent": "tome-model-downloader/0.1"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
                log(f"[model] Resuming from {url} at {_fmt_bytes(existing)}")
            else:
                log(f"[model] Downloading {url}")

            try:
                with client.stream("GET", url, headers=headers) as resp:
                    if resp.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {resp.status_code} from {mirror}")
                    if existing > 0 and resp.status_code == 200:
                        existing = 0
                    mode = "ab" if (existing > 0 and resp.status_code == 206) else "wb"
                    total_expected = expected_size
                    if total_expected <= 0:
                        cl = resp.headers.get("content-length")
                        if cl and cl.isdigit():
                            total_expected = existing + int(cl)

                    downloaded = existing
                    start_bytes = downloaded
                    t0 = time.monotonic()
                    t_last = t0
                    with part.open(mode) as out_f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            out_f.write(chunk)
                            downloaded += len(chunk)
                            now = time.monotonic()
                            if total_expected > 0 and (now - t_last >= 0.5 or downloaded >= total_expected):
                                elapsed = max(0.001, now - t0)
                                speed = (downloaded - start_bytes) / elapsed
                                pct = min(100.0, downloaded * 100.0 / total_expected)
                                eta = int((total_expected - downloaded) / speed) if speed > 1 else 0
                                log(
                                    f"  {pct:5.1f}% | {_fmt_bytes(downloaded)} / {_fmt_bytes(total_expected)} | "
                                    f"{_fmt_bytes(int(speed))}/s | eta={eta}s"
                                )
                                t_last = now

                got_size = part.stat().st_size
                if expected_size > 0 and got_size != expected_size:
                    raise RuntimeError(
                        f"Incomplete download: got {got_size} bytes, expected {expected_size} bytes"
                    )

                if verify_sha256 and expected_sha256:
                    log(f"[model] Verifying SHA256 for {part.name}...")
                    digest = _sha256_file(part)
                    if digest.lower() != expected_sha256.lower():
                        part.unlink(missing_ok=True)
                        raise RuntimeError(
                            f"SHA256 mismatch: got {digest[:16]}..., expected {expected_sha256[:16]}..."
                        )
                    log(f"[model] SHA256 OK ({digest[:16]}...).")

                os.replace(part, dest)
                log(f"[model] Saved to {dest}")
                return dest
            except (httpx.HTTPError, OSError, RuntimeError) as exc:
                last_err = exc
                log(f"[model] Mirror failed ({mirror}): {exc}")
    finally:
        if owns_client:
            client.close()

    raise RuntimeError(f"Failed to download embedding model '{filename}': {last_err}")
