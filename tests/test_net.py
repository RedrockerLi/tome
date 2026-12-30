"""Unit tests for shared network and OpenAI protocol helpers (`tome.net`)."""

from __future__ import annotations

import pytest

from tome.net import (
    LOOPBACK_HOSTS,
    extract_message_text,
    is_loopback_host,
    is_loopback_url,
    is_offline_safe_host,
    iter_sse_json_events,
    normalize_openai_base_url,
)


def test_loopback_and_offline_safe_hosts() -> None:
    assert LOOPBACK_HOSTS == frozenset({"localhost", "127.0.0.1", "::1"})

    for host in ("localhost", "LOCALHOST", "127.0.0.1", "::1", "api.localhost"):
        assert is_loopback_host(host) is True
        assert is_offline_safe_host(host) is True

    for bind_host in ("0.0.0.0", "::"):
        assert is_loopback_host(bind_host) is False
        assert is_offline_safe_host(bind_host) is True

    for remote in ("", None, "example.com", "192.168.1.10", "localhost.example.com"):
        assert is_loopback_host(remote) is False
        assert is_offline_safe_host(remote) is False


def test_is_loopback_url() -> None:
    assert is_loopback_url("http://127.0.0.1:3033/v1") is True
    assert is_loopback_url("http://localhost:8000/v1") is True
    assert is_loopback_url("http://[::1]:3034/health") is True
    assert is_loopback_url("http://sub.localhost:9000") is True
    assert is_loopback_url("https://api.openai.com/v1") is False
    assert is_loopback_url("") is False
    assert is_loopback_url("http://[::1:bad/v1") is False


def test_normalize_openai_base_url() -> None:
    assert normalize_openai_base_url("http://127.0.0.1:3033/v1/") == "http://127.0.0.1:3033/v1"
    assert (
        normalize_openai_base_url("https://api.example.com/v1/chat/completions/")
        == "https://api.example.com/v1"
    )
    assert (
        normalize_openai_base_url("https://api.example.com/v1/models")
        == "https://api.example.com/v1"
    )

    with pytest.raises(ValueError, match="Invalid API base_url"):
        normalize_openai_base_url("ftp://example.com/v1")

    class CustomErr(RuntimeError):
        pass

    with pytest.raises(CustomErr, match="Bad URL"):
        normalize_openai_base_url("not-a-url", error_cls=CustomErr, error_prefix="Bad URL")


def test_extract_message_text() -> None:
    assert extract_message_text(None) == ""
    assert extract_message_text("hello") == "hello"
    assert extract_message_text(123) == "123"
    assert (
        extract_message_text(
            [
                {"type": "text", "text": "part1 "},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                "ignored-non-dict",
                {"type": "text", "text": "part2"},
            ]
        )
        == "part1 part2"
    )


def test_iter_sse_json_events() -> None:
    lines = [
        "",
        ": keepalive comment",
        "event: message",
        'data: {"id": 1, "text": "a"}',
        "data: not-json",
        'data: ["not-a-dict"]',
        'data:   {"id": 2}',
        "data: [DONE]",
        'data: {"id": 3}',
    ]
    events = list(iter_sse_json_events(lines))
    assert events == [{"id": 1, "text": "a"}, {"id": 2}]
