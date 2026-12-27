"""Pluggable embedding backends package and factory."""

from __future__ import annotations

import os

from tome.config import GlobalConfig

from .base import EmbeddingBackend, l2_normalize
from .downloader import download_embedding_model
from .llama_cpp import LlamaCppEmbeddingBackend
from .openai_api import OpenAIEmbeddingBackend

__all__ = [
    "EmbeddingBackend",
    "LlamaCppEmbeddingBackend",
    "OpenAIEmbeddingBackend",
    "create_embedding_backend",
    "download_embedding_model",
    "l2_normalize",
]


def create_embedding_backend(
    global_cfg: GlobalConfig,
    backend_override: str | None = None,
) -> EmbeddingBackend:
    emb_cfg = global_cfg.embedding
    backend = (backend_override or emb_cfg.get("backend") or "llama_cpp").strip()
    if backend == "llama_cpp":
        cfg = emb_cfg.get("llama_cpp") or {}
        return LlamaCppEmbeddingBackend(
            server_bin=str(cfg.get("server_bin") or "llama-server"),
            model_path=str(cfg.get("model_path") or ""),
            threads=int(cfg.get("threads", 8)),
            batch_size=int(cfg.get("batch_size", 8)),
            max_batch_chars=int(cfg.get("max_batch_chars", 4500)),
            gpu_layers=int(cfg.get("gpu_layers", 0)),
            ctx_size=int(cfg.get("ctx_size", 8192)),
        )
    if backend == "openai_api":
        cfg = emb_cfg.get("openai_api") or {}
        api_key_env = str(cfg.get("api_key_env") or "EMBEDDING_API_KEY").strip()
        api_key = os.environ.get(api_key_env, "").strip() or os.environ.get("OPENAI_API_KEY", "").strip()
        return OpenAIEmbeddingBackend(
            base_url=str(cfg.get("base_url") or "https://api.openai.com/v1"),
            model=str(cfg.get("model") or "text-embedding-3-small"),
            api_key=api_key,
            batch_size=int(cfg.get("batch_size", 32)),
            timeout_sec=float(cfg.get("timeout_sec", 60.0)),
        )
    raise ValueError(f"Unknown embedding backend: {backend!r}. Expected 'llama_cpp' or 'openai_api'.")
