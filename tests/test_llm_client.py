"""Tests for OpenAICompatClient sync, SSE streaming tool calls, think stripping, retries, and errors."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import httpx
import pytest

from tome.config import LLMProfileConfig
from tome.llm.client import (
    NonRetryableAPIError,
    OpenAICompatClient,
    RetryableAPIError,
)


def _profile(
    *,
    base_url: str = "https://api.example.com/v1",
    max_retries: int = 0,
    retry_backoff_sec: float = 0.0,
    retry_max_backoff_sec: float = 60.0,
) -> LLMProfileConfig:
    return LLMProfileConfig(
        name="test",
        base_url=base_url,
        model="test-model",
        api_key="sk-test-key",
        max_retries=max_retries,
        retry_backoff_sec=retry_backoff_sec,
        retry_max_backoff_sec=retry_max_backoff_sec,
    )


def _ok_sse(text: str = "ok") -> httpx.Response:
    body = (
        f'data: {{"choices":[{{"delta":{{"content":{json.dumps(text)}}}}}]}}\n\n'
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    return httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})


def test_sync_response_with_think_and_tool_calls() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer sk-test-key"
        assert request.headers["Accept"] == "application/json"
        assert json.loads(request.content)["stream"] is False
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "<think>checking</think>Need lookup",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_knowledge",
                                        "arguments": json.dumps({"query": "bank"}),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    llm = OpenAICompatClient(_profile(), http_client=client)
    resp = llm.chat_completions([{"role": "user", "content": "hi"}], stream=False)
    assert resp.content == "Need lookup"
    assert resp.reasoning == "checking"
    assert resp.finish_reason == "tool_calls"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "search_knowledge"
    assert resp.usage.total_tokens == 15


def test_sse_stream_accumulates_tool_calls_and_reasoning() -> None:
    sse_lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"step1 "}}]}',
        'data: {"choices":[{"delta":{"content":"Let me "}}]}',
        'data: {"choices":[{"delta":{"content":"check."}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"calc","arguments":"{\\"expr\\":"}}]}}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"2+2\\"}"}}]}}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":20,"completion_tokens":8,"total_tokens":28}}',
        "data: [DONE]",
    ]
    body = "\n\n".join(sse_lines) + "\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        body_json = json.loads(request.content)
        assert body_json["stream"] is True
        assert body_json["stream_options"] == {"include_usage": True}
        assert request.headers["Accept"] == "text/event-stream"
        assert request.headers["Cache-Control"] == "no-cache"
        return httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    llm = OpenAICompatClient(_profile(), http_client=client)
    deltas: list[dict[str, str]] = []
    resp = llm.chat_completions(
        [{"role": "user", "content": "2+2"}],
        on_delta=deltas.append,
    )
    assert resp.reasoning == "step1"
    assert resp.content == "Let me check."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "calc"
    assert resp.tool_calls[0].arguments_json == '{"expr":"2+2"}'
    assert resp.usage.total_tokens == 28
    assert any(d["type"] == "content" for d in deltas)


def test_error_classification() -> None:
    def make_client(status: int) -> OpenAICompatClient:
        transport = httpx.MockTransport(
            lambda _: httpx.Response(status, json={"error": {"message": f"err {status}"}})
        )
        return OpenAICompatClient(_profile(), http_client=httpx.Client(transport=transport))

    with pytest.raises(RetryableAPIError):
        make_client(429).chat_completions([{"role": "user", "content": "x"}])
    with pytest.raises(RetryableAPIError):
        make_client(503).chat_completions([{"role": "user", "content": "x"}])
    with pytest.raises(NonRetryableAPIError):
        make_client(401).chat_completions([{"role": "user", "content": "x"}])


def test_sse_stream_mid_stream_error_raises_retryable() -> None:
    body = 'data: {"error": {"message": "upstream busy"}}\n\ndata: [DONE]\n\n'
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})
    )
    llm = OpenAICompatClient(_profile(), http_client=httpx.Client(transport=transport))
    with pytest.raises(RetryableAPIError, match="upstream busy"):
        llm.chat_completions([{"role": "user", "content": "x"}])


def test_sse_stream_empty_choices_raises_retryable() -> None:
    body = "data: [DONE]\n\n"
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})
    )
    llm = OpenAICompatClient(_profile(), http_client=httpx.Client(transport=transport))
    with pytest.raises(RetryableAPIError, match="without any choices"):
        llm.chat_completions([{"role": "user", "content": "x"}])


def test_sse_framed_http_503_body_unwrapped() -> None:
    body = (
        'data: {"error":{"code":503,"message":"All upstream keys are temporarily unavailable. '
        'Last upstream response (504)","type":"service_unavailable"}}\n\n'
    )
    transport = httpx.MockTransport(
        lambda _: httpx.Response(503, text=body, headers={"Content-Type": "text/event-stream"})
    )
    llm = OpenAICompatClient(_profile(), http_client=httpx.Client(transport=transport))
    with pytest.raises(RetryableAPIError) as exc_info:
        llm.chat_completions([{"role": "user", "content": "x"}])
    msg = str(exc_info.value)
    assert exc_info.value.status_code == 503
    assert "All upstream keys are temporarily unavailable." in msg
    assert "data:" not in msg
    assert "\n" not in msg


def test_retry_after_header_seconds_and_http_date() -> None:
    # Seconds form
    sleeps: list[float] = []
    calls = {"n": 0}

    def handler_sec(_: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                503,
                json={"error": {"message": "busy"}},
                headers={"Retry-After": "12"},
            )
        return _ok_sse("done")

    llm_sec = OpenAICompatClient(
        _profile(max_retries=1, retry_backoff_sec=2.0),
        http_client=httpx.Client(transport=httpx.MockTransport(handler_sec)),
        sleep_fn=sleeps.append,
        jitter_fn=lambda _: 0.0,
    )
    resp = llm_sec.chat_completions([{"role": "user", "content": "x"}])
    assert resp.content == "done"
    assert sleeps == [12.0]

    # HTTP-date form
    sleeps_date: list[float] = []
    calls_date = {"n": 0}
    target = datetime.now(timezone.utc) + timedelta(seconds=18)
    retry_date = format_datetime(target, usegmt=True)

    def handler_date(_: httpx.Request) -> httpx.Response:
        calls_date["n"] += 1
        if calls_date["n"] == 1:
            return httpx.Response(
                429,
                json={"error": {"message": "slow down"}},
                headers={"Retry-After": retry_date},
            )
        return _ok_sse("ok-date")

    llm_date = OpenAICompatClient(
        _profile(max_retries=1, retry_backoff_sec=1.0),
        http_client=httpx.Client(transport=httpx.MockTransport(handler_date)),
        sleep_fn=sleeps_date.append,
        jitter_fn=lambda _: 0.0,
    )
    resp_date = llm_date.chat_completions([{"role": "user", "content": "x"}])
    assert resp_date.content == "ok-date"
    assert len(sleeps_date) == 1
    assert 10.0 <= sleeps_date[0] <= 20.0


def test_request_retry_elevated_503_backoff() -> None:
    calls = {"n": 0}
    sleeps: list[float] = []
    retries: list[tuple[int, int, float]] = []

    def handler(_: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            body = 'data: {"error":{"message":"Upstream timeout: no response within 60s. Please retry."}}\n\n'
            return httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})
        if calls["n"] == 2:
            return httpx.Response(503, json={"error": {"message": "keys unavailable"}})
        return _ok_sse("recovered")

    llm = OpenAICompatClient(
        _profile(max_retries=3, retry_backoff_sec=2.0, retry_max_backoff_sec=60.0),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep_fn=sleeps.append,
        jitter_fn=lambda _: 0.0,
        on_retry=lambda idx, total, delay, _exc: retries.append((idx, total, delay)),
    )
    resp = llm.chat_completions([{"role": "user", "content": "x"}])
    assert resp.content == "recovered"
    assert calls["n"] == 3
    # Attempt 1: stream timeout (no 503 status) -> 2.0s; Attempt 2: HTTP 503 -> elevated 5.0 * 2^1 = 10.0s
    assert sleeps == [2.0, 10.0]
    assert retries == [(1, 3, 2.0), (2, 3, 10.0)]


def test_shared_cooldown_gate_across_calls() -> None:
    clock = {"now": 100.0}
    sleeps: list[float] = []
    cooldowns: list[float] = []
    calls = {"n": 0}

    def fake_monotonic() -> float:
        return clock["now"]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    def handler(_: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": {"message": "all keys unavailable"}})
        return _ok_sse("healthy")

    llm = OpenAICompatClient(
        _profile(max_retries=0, retry_backoff_sec=2.0, retry_max_backoff_sec=60.0),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep_fn=fake_sleep,
        monotonic_fn=fake_monotonic,
        jitter_fn=lambda _: 0.0,
        on_cooldown=cooldowns.append,
    )

    # First call exhausts retries on 503 and sets shared cooldown (+5.0s -> 105.0).
    with pytest.raises(RetryableAPIError) as exc_info:
        llm.chat_completions([{"role": "user", "content": "first"}])
    assert exc_info.value.status_code == 503
    assert sleeps == []

    # Second call arrives 2s later and must sleep remaining 3.0s before sending.
    clock["now"] = 102.0
    resp2 = llm.chat_completions([{"role": "user", "content": "second"}])
    assert resp2.content == "healthy"
    assert sleeps == [3.0]
    assert cooldowns == [3.0]

    # After success, cooldown is cleared so third call does not sleep.
    resp3 = llm.chat_completions([{"role": "user", "content": "third"}])
    assert resp3.content == "healthy"
    assert sleeps == [3.0]


def test_premature_sse_truncation_raises_and_retries() -> None:
    calls = {"n": 0}

    def handler(_: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            body = 'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
            return httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})
        return _ok_sse("complete")

    llm = OpenAICompatClient(
        _profile(max_retries=1, retry_backoff_sec=0.0),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    resp = llm.chat_completions([{"role": "user", "content": "x"}])
    assert resp.content == "complete"
    assert calls["n"] == 2

    # With retries disabled, premature EOF raises RetryableAPIError.
    llm_no_retry = OpenAICompatClient(
        _profile(max_retries=0),
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    text='data: {"choices":[{"delta":{"content":"partial"}}]}\n\n',
                    headers={"Content-Type": "text/event-stream"},
                )
            )
        ),
    )
    with pytest.raises(RetryableAPIError, match="prematurely"):
        llm_no_retry.chat_completions([{"role": "user", "content": "x"}])


def test_non_retryable_sse_error_code_fails_immediately() -> None:
    calls = {"n": 0}

    def handler(_: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        body = 'data: {"error":{"code":400,"message":"bad input"}}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})

    llm = OpenAICompatClient(
        _profile(max_retries=3, retry_backoff_sec=1.0),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(NonRetryableAPIError, match="bad input") as exc_info:
        llm.chat_completions([{"role": "user", "content": "x"}])
    assert exc_info.value.status_code == 400
    assert calls["n"] == 1


def test_stream_mode_json_fallback_and_error() -> None:
    def ok_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": "from json"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            },
            headers={"Content-Type": "application/json"},
        )

    llm = OpenAICompatClient(_profile(), http_client=httpx.Client(transport=httpx.MockTransport(ok_handler)))
    resp = llm.chat_completions([{"role": "user", "content": "x"}], stream=True)
    assert resp.content == "from json"
    assert resp.usage.total_tokens == 5

    def err_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"error": {"code": 503, "message": "upstream overloaded"}},
            headers={"Content-Type": "application/json"},
        )

    llm_err = OpenAICompatClient(
        _profile(), http_client=httpx.Client(transport=httpx.MockTransport(err_handler))
    )
    with pytest.raises(RetryableAPIError, match="upstream overloaded"):
        llm_err.chat_completions([{"role": "user", "content": "x"}], stream=True)


def test_loopback_trust_env_and_transport_error_connection_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, object]] = []
    real_client = httpx.Client

    def spy_client(*args, **kwargs):
        captured.append(dict(kwargs))
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", spy_client)

    local_llm = OpenAICompatClient(_profile(base_url="http://localhost:8800/v1"))
    local_llm.close()
    remote_llm = OpenAICompatClient(_profile(base_url="https://api.example.com/v1"))
    remote_llm.close()

    assert captured[0]["trust_env"] is False
    assert captured[1]["trust_env"] is True

    # Verify Connection: close is sent on retry after TransportError.
    seen_connection_headers: list[str | None] = []
    calls = {"n": 0}

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        seen_connection_headers.append(request.headers.get("connection"))
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadError("socket reset")
        return _ok_sse("after-reset")

    llm_flaky = OpenAICompatClient(
        _profile(max_retries=1, retry_backoff_sec=0.0),
        http_client=real_client(transport=httpx.MockTransport(flaky_handler)),
    )
    resp = llm_flaky.chat_completions([{"role": "user", "content": "x"}])
    assert resp.content == "after-reset"
    assert seen_connection_headers == ["keep-alive", "close"]
