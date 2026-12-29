"""Unified OpenAI-compatible /v1/embeddings HTTP backend with optional ServiceManager lifecycle."""

from __future__ import annotations

import threading
import time
from urllib.parse import urlsplit

import httpx
import numpy as np

from tome.services import ServiceManager

from .base import EmbeddingBackend, l2_normalize

_RETRYABLE = frozenset({408, 429, 500, 502, 503, 504})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _is_loopback(url: str) -> bool:
    host = (urlsplit(url).hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS or host.endswith(".localhost")


class OpenAIEmbeddingBackend(EmbeddingBackend):
    """Calls any OpenAI-compatible /embeddings endpoint with retries, sub-batching, and optional local service."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        *,
        batch_size: int = 8,
        max_batch_chars: int = 4500,
        timeout_sec: float = 180.0,
        max_retries: int = 3,
        service_name: str = "",
        service_manager: ServiceManager | None = None,
        owns_service_manager: bool = False,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        if self._base_url.endswith("/embeddings"):
            self._base_url = self._base_url[: -len("/embeddings")].rstrip("/")
        self._model = model
        self._api_key = str(api_key or "").strip()
        self._batch_size = max(1, int(batch_size))
        self._max_batch_chars = max(256, int(max_batch_chars))
        self._max_retries = max(0, int(max_retries))
        self._service_name = str(service_name or "").strip()
        self._service_manager = service_manager
        self._owns_service_manager = bool(owns_service_manager)
        self._service_lock = threading.Lock()
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(timeout_sec, connect=10.0),
            trust_env=not _is_loopback(self._base_url),
        )

    @property
    def model_id(self) -> str:
        return self._model

    @property
    def service_name(self) -> str:
        return self._service_name

    def _ensure_service_ready(self) -> None:
        if not self._service_name or self._service_manager is None:
            return
        if not self._service_manager.has_service(self._service_name):
            return
        with self._service_lock:
            self._service_manager.ensure_started(self._service_name)

    def close(self) -> None:
        if self._owns_client:
            try:
                self._client.close()
            except Exception:
                pass
        if self._owns_service_manager and self._service_manager is not None:
            try:
                self._service_manager.stop_all_managed()
            except Exception:
                pass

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

    def _embed_chunk(self, chunk: list[str]) -> np.ndarray:
        url = f"{self._base_url}/embeddings"
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload = {"model": self._model, "input": chunk}
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.post(url, headers=headers, json=payload)
                if resp.status_code == 200:
                    data = sorted(resp.json()["data"], key=lambda x: x["index"])
                    return l2_normalize(
                        np.asarray([item["embedding"] for item in data], dtype=np.float32)
                    )
                if resp.status_code in _RETRYABLE and attempt < self._max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise RuntimeError(
                    f"Embedding API HTTP {resp.status_code}: {resp.text[:300]}"
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise RuntimeError(f"Embedding API transport error: {exc}") from exc
        raise RuntimeError(f"Embedding API failed: {last_exc}")

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        self._ensure_service_ready()
        parts: list[np.ndarray] = []
        for sub in self._make_sub_batches(texts):
            try:
                parts.append(self._embed_chunk(sub))
            except RuntimeError:
                if len(sub) > 1:
                    singles = [self._embed_chunk([t[:600]]) for t in sub]
                    parts.append(np.vstack(singles))
                else:
                    raise
        return np.vstack(parts)
