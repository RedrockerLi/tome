"""Unified embedding backend factory powered by OpenAI-compatible HTTP + ServiceManager."""

from __future__ import annotations

from tome.config import (
    GlobalConfig,
    resolve_embedding_profile,
    resolve_service_specs,
)
from tome.services import ServiceManager

from .base import EmbeddingBackend, l2_normalize
from .downloader import download_embedding_model
from .openai_api import OpenAIEmbeddingBackend

__all__ = [
    "EmbeddingBackend",
    "OpenAIEmbeddingBackend",
    "create_embedding_backend",
    "download_embedding_model",
    "l2_normalize",
]


def create_embedding_backend(
    global_cfg: GlobalConfig,
    profile_name: str | None = None,
    *,
    service_manager: ServiceManager | None = None,
) -> EmbeddingBackend:
    """Instantiate the configured embedding profile, binding a local ServiceManager if needed."""
    prof = resolve_embedding_profile(global_cfg, profile_name)
    mgr = service_manager
    owns_mgr = False
    if prof.service and mgr is None:
        specs = resolve_service_specs(global_cfg)
        if prof.service in specs:
            mgr = ServiceManager(specs)
            owns_mgr = True

    return OpenAIEmbeddingBackend(
        base_url=prof.base_url,
        model=prof.model,
        api_key=prof.api_key,
        batch_size=prof.batch_size,
        max_batch_chars=prof.max_batch_chars,
        timeout_sec=prof.timeout_sec,
        max_retries=prof.max_retries,
        service_name=prof.service,
        service_manager=mgr,
        owns_service_manager=owns_mgr,
    )
