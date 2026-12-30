"""Shared network, loopback, and OpenAI-compatible HTTP/SSE helpers."""

from __future__ import annotations

import json
from typing import Any, Iterable, Iterator
from urllib.parse import urlsplit

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_OFFLINE_BIND_HOSTS = frozenset({"0.0.0.0", "::"})


def is_loopback_host(host: str | None) -> bool:
    """Return True if host is a loopback address or .localhost subdomain."""
    cleaned = str(host or "").strip().lower()
    return cleaned in LOOPBACK_HOSTS or cleaned.endswith(".localhost")


def is_loopback_url(url: str) -> bool:
    """Return True if url targets a loopback host."""
    try:
        host = (urlsplit(str(url or "")).hostname or "").strip().lower()
    except ValueError:
        return False
    return is_loopback_host(host)


def is_offline_safe_host(host: str | None) -> bool:
    """Return True if hostname is strictly a local loopback or local bind address."""
    cleaned = str(host or "").strip().lower()
    return cleaned in _OFFLINE_BIND_HOSTS or is_loopback_host(cleaned)


def normalize_openai_base_url(
    raw: str,
    *,
    error_cls: type[Exception] = ValueError,
    error_prefix: str = "Invalid API base_url",
) -> str:
    """Strip trailing /chat/completions or /models and validate http(s):// scheme."""
    base = str(raw or "").strip().rstrip("/")
    for suffix in ("/chat/completions", "/models"):
        if base.endswith(suffix):
            base = base[: -len(suffix)].rstrip("/")
            break
    if not base.startswith(("http://", "https://")):
        raise error_cls(f"{error_prefix}: {raw!r}")
    return base


def extract_message_text(raw: Any) -> str:
    """Extract plain text from either a string or an OpenAI multimodal content list."""
    if raw is None:
        return ""
    if isinstance(raw, list):
        return "".join(str(part.get("text", "")) for part in raw if isinstance(part, dict))
    return str(raw)


def iter_sse_json_events(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """Yield parsed JSON dict payloads from an OpenAI-style SSE line stream until [DONE]."""
    for raw_line in lines:
        line = raw_line.strip()
        if not line or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            return
        try:
            obj = json.loads(payload)
        except ValueError:
            continue
        if isinstance(obj, dict):
            yield obj
