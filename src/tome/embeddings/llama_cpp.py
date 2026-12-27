"""Local llama-server GGUF embedding backend."""

from __future__ import annotations

import atexit
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import httpx
import numpy as np

from .base import EmbeddingBackend, l2_normalize


def _resolve_server_bin(server_bin: str) -> Path:
    cand = Path(server_bin)
    if cand.is_file():
        return cand.resolve()
    found = shutil.which(server_bin)
    if found:
        return Path(found).resolve()
    raise FileNotFoundError(
        f"llama-server executable not found: {server_bin!r}. "
        "Install llama.cpp or set embedding.llama_cpp.server_bin in config.yaml."
    )


class LlamaCppEmbeddingBackend(EmbeddingBackend):
    """Manages a local llama-server subprocess for GGUF embeddings."""

    def __init__(
        self,
        server_bin: str,
        model_path: str | Path,
        *,
        threads: int = 8,
        batch_size: int = 8,
        max_batch_chars: int = 4500,
        gpu_layers: int = 0,
        ctx_size: int = 8192,
        timeout_sec: float = 180.0,
        startup_timeout_sec: float = 90.0,
    ) -> None:
        self._server_bin = server_bin
        self._model_path = Path(model_path)
        self._threads = max(1, int(threads))
        self._batch_size = max(1, int(batch_size))
        self._max_batch_chars = max(512, int(max_batch_chars))
        self._gpu_layers = int(gpu_layers)
        self._ctx_size = max(512, int(ctx_size))
        self._timeout_sec = float(timeout_sec)
        self._startup_timeout_sec = float(startup_timeout_sec)

        self._lock = threading.Lock()
        self._token = secrets.token_hex(16)
        self._port = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_file = None
        self._log_path: Path | None = None
        self._http: httpx.Client | None = None
        atexit.register(self.close)

    @property
    def model_id(self) -> str:
        return f"llama_cpp:{self._model_path.name}"

    def _start_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._close_locked()

        exe = _resolve_server_bin(self._server_bin)
        if not self._model_path.is_file():
            raise FileNotFoundError(
                f"Embedding GGUF model not found: {self._model_path}. "
                "Run 'tome init' to download the configured embedding model."
            )

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            self._port = s.getsockname()[1]

        cmd = [
            str(exe),
            "--host", "127.0.0.1",
            "--port", str(self._port),
            "--api-key", self._token,
            "--no-webui",
            "-m", str(self._model_path),
            "--embedding",
            "--pooling", "last",
            "-c", str(self._ctx_size),
            "-b", str(self._ctx_size),
            "-ub", str(self._ctx_size),
            "-np", "1",
        ]
        if self._gpu_layers > 0:
            cmd += ["-ngl", str(self._gpu_layers)]
        else:
            cmd += ["-ngl", "0", "-t", str(self._threads), "-tb", str(self._threads)]

        env = os.environ.copy()
        env.setdefault("LLAMA_ARG_CACHE_RAM", "0")
        ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{exe.parent}:{ld}" if ld else str(exe.parent)

        fd, log_name = tempfile.mkstemp(prefix="llama_emb_", suffix=".log")
        self._log_path = Path(log_name)
        self._log_file = os.fdopen(fd, "wb")

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            env=env,
        )
        self._http = httpx.Client(
            base_url=f"http://127.0.0.1:{self._port}",
            headers={"Authorization": f"Bearer {self._token}"},
            timeout=httpx.Timeout(self._timeout_sec, connect=5.0),
        )

        deadline = time.monotonic() + self._startup_timeout_sec
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                tail = self._read_log_tail()
                code = self._proc.returncode
                self._close_locked()
                raise RuntimeError(f"llama-server exited early (code={code}). Log tail:\n{tail}")
            try:
                resp = self._http.get("/health", timeout=1.0)
                if resp.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.2)

        tail = self._read_log_tail()
        self._close_locked()
        raise RuntimeError(f"llama-server startup timed out after {self._startup_timeout_sec}s.\n{tail}")

    def _read_log_tail(self, max_bytes: int = 2000) -> str:
        if not self._log_path or not self._log_path.is_file():
            return ""
        try:
            raw = self._log_path.read_bytes()
            return raw[-max_bytes:].decode("utf-8", errors="replace")
        except OSError:
            return ""

    def _close_locked(self) -> None:
        if self._http is not None:
            try:
                self._http.close()
            except Exception:
                pass
            self._http = None
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
        if self._log_path is not None:
            try:
                self._log_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._log_path = None

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _make_sub_batches(self, texts: list[str]) -> list[list[str]]:
        batches: list[list[str]] = []
        cur: list[str] = []
        cur_chars = 0
        for text in texts:
            t = text if text else " "
            tlen = len(t)
            if cur and (len(cur) >= self._batch_size or cur_chars + tlen > self._max_batch_chars):
                batches.append(cur)
                cur = []
                cur_chars = 0
            cur.append(t)
            cur_chars += tlen
        if cur:
            batches.append(cur)
        return batches

    def _post_embeddings(self, batch: list[str]) -> np.ndarray:
        assert self._http is not None
        resp = self._http.post("/v1/embeddings", json={"input": batch})
        if resp.status_code != 200:
            raise RuntimeError(f"llama-server /v1/embeddings HTTP {resp.status_code}: {resp.text[:300]}")
        data = sorted(resp.json()["data"], key=lambda x: x["index"])
        return l2_normalize(np.asarray([item["embedding"] for item in data], dtype=np.float32))

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        with self._lock:
            self._start_locked()
            results: list[np.ndarray] = []
            for sub in self._make_sub_batches(texts):
                try:
                    results.append(self._post_embeddings(sub))
                except Exception:
                    # Fallback to single-item truncated embedding if a batch overflows context.
                    singles = [self._post_embeddings([t[:600]]) for t in sub]
                    results.append(np.vstack(singles))
            return np.vstack(results)
