"""Tests for OpenAICompatClient sync, SSE streaming tool calls, think stripping, and errors."""

from __future__ import annotations

import json

import httpx
import pytest

from tome.config import LLMProfileConfig
from tome.llm.client import (
    NonRetryableAPIError,
    OpenAICompatClient,
    RetryableAPIError,
)


def _profile() -> LLMProfileConfig:
    return LLMProfileConfig(
        name="test",
        base_url="https://api.example.com/v1",
        model="test-model",
        api_key="sk-test-key",
    )


def test_sync_response_with_think_and_tool_calls() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer sk-test-key"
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
