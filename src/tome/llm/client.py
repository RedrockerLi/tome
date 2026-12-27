"""OpenAI-compatible Chat Completions client with tool calling and SSE streaming."""

from __future__ import annotations

import json
import re
from typing import Any, Callable

import httpx

from tome.config import LLMProfileConfig
from tome.models import ChatResponse, ChatUsage, ToolCall

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


class APIError(RuntimeError):
    """Base error for LLM API calls."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RetryableAPIError(APIError):
    """Transient timeout, transport, rate-limit, or 5xx failure."""


class NonRetryableAPIError(APIError):
    """Configuration, auth, or client-side request failure."""


def extract_think_blocks(content: str, existing_reasoning: str = "") -> tuple[str, str]:
    """Extract <think>...</think> segments into reasoning and return (clean_content, reasoning)."""
    clean_existing = existing_reasoning.strip()
    if not content:
        return "", clean_existing
    found = [m.group(1).strip() for m in _THINK_RE.finditer(content) if m.group(1).strip()]
    if not found:
        return content, clean_existing
    clean = _THINK_RE.sub("", content).strip()
    parts = [p for p in (clean_existing, *found) if p]
    return clean, "\n\n".join(parts)


def _normalize_base_url(raw: str) -> str:
    base = str(raw or "").strip().rstrip("/")
    for suffix in ("/chat/completions", "/models"):
        if base.endswith(suffix):
            base = base[: -len(suffix)].rstrip("/")
            break
    if not base.startswith(("http://", "https://")):
        raise NonRetryableAPIError(f"Invalid API base_url: {raw!r}")
    return base


def _parse_usage(raw_usage: Any) -> ChatUsage:
    if not isinstance(raw_usage, dict):
        return ChatUsage()
    prompt = int(raw_usage.get("prompt_tokens") or 0)
    completion = int(raw_usage.get("completion_tokens") or 0)
    total = int(raw_usage.get("total_tokens") or (prompt + completion))
    return ChatUsage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total)


def _parse_error_message(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if err:
                return str(err)
    except ValueError:
        pass
    return resp.text[:300] if resp.text else f"HTTP {resp.status_code}"


def _raise_for_status(resp: httpx.Response) -> None:
    if 200 <= resp.status_code < 300:
        return
    msg = f"HTTP {resp.status_code}: {_parse_error_message(resp)}"
    if resp.status_code in _RETRYABLE_STATUS:
        raise RetryableAPIError(msg, status_code=resp.status_code)
    raise NonRetryableAPIError(msg, status_code=resp.status_code)


class OpenAICompatClient:
    """Thin client over any OpenAI-compatible /chat/completions endpoint."""

    def __init__(
        self,
        profile: LLMProfileConfig,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.profile = profile
        self.base_url = _normalize_base_url(profile.base_url)
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(profile.timeout_sec, connect=min(30.0, profile.timeout_sec))
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OpenAICompatClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        if not self.profile.api_key:
            raise NonRetryableAPIError(
                f"Missing API key for profile '{self.profile.name}'. "
                f"Set environment variable {self.profile.api_key_env} (or OPENAI_API_KEY)."
            )
        return {
            "Authorization": f"Bearer {self.profile.api_key}",
            "Content-Type": "application/json",
        }

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        stream: bool = True,
    ) -> dict[str, Any]:
        if not self.profile.model:
            raise NonRetryableAPIError(f"LLM profile '{self.profile.name}' has no model configured.")
        payload: dict[str, Any] = {
            "model": self.profile.model,
            "messages": messages,
            "temperature": self.profile.temperature,
            "max_tokens": self.profile.max_tokens,
            "stream": stream,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
        if self.profile.extra_body:
            payload.update(self.profile.extra_body)
        if stream:
            payload.setdefault("stream_options", {"include_usage": True})
        return payload

    def chat_completions(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        stream: bool = True,
        on_delta: Callable[[dict[str, str]], None] | None = None,
    ) -> ChatResponse:
        url = f"{self.base_url}/chat/completions"
        headers = self._headers()
        payload = self._build_payload(messages, tools=tools, tool_choice=tool_choice, stream=stream)

        try:
            if stream:
                return self._call_stream(url, headers, payload, on_delta=on_delta)
            return self._call_sync(url, headers, payload)
        except APIError:
            raise
        except httpx.TimeoutException as exc:
            raise RetryableAPIError(f"Request timed out: {exc}") from exc
        except httpx.TransportError as exc:
            raise RetryableAPIError(f"Transport error: {exc}") from exc

    def _call_sync(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> ChatResponse:
        resp = self._client.post(url, headers=headers, json=payload)
        _raise_for_status(resp)
        try:
            data = resp.json()
        except ValueError as exc:
            raise RetryableAPIError(f"Invalid JSON response from API: {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise RetryableAPIError("API returned empty choices array.")
        choice = choices[0]
        msg = choice.get("message") or {}
        raw_content = msg.get("content") or ""
        if isinstance(raw_content, list):
            raw_content = "".join(
                part.get("text", "") for part in raw_content if isinstance(part, dict)
            )
        raw_reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        clean_content, reasoning = extract_think_blocks(str(raw_content), str(raw_reasoning))

        tool_calls: list[ToolCall] = []
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            args = fn.get("arguments", "{}")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            tool_calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{idx}"),
                    name=str(fn.get("name") or ""),
                    arguments_json=args,
                )
            )

        return ChatResponse(
            content=clean_content,
            reasoning=reasoning,
            tool_calls=tool_calls,
            finish_reason=str(choice.get("finish_reason") or ("tool_calls" if tool_calls else "stop")),
            usage=_parse_usage(data.get("usage")),
        )

    def _call_stream(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        *,
        on_delta: Callable[[dict[str, str]], None] | None = None,
    ) -> ChatResponse:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tc_acc: dict[int, dict[str, str]] = {}
        finish_reason = "stop"
        usage = ChatUsage()
        saw_choice = False

        with self._client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code < 200 or resp.status_code >= 300:
                resp.read()
                _raise_for_status(resp)

            for raw_line in resp.iter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    chunk = json.loads(body)
                except ValueError:
                    continue

                err = chunk.get("error")
                if err:
                    err_msg = err.get("message") if isinstance(err, dict) else str(err)
                    raise RetryableAPIError(f"Stream error: {err_msg or err}")

                if chunk.get("usage"):
                    usage = _parse_usage(chunk["usage"])

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                saw_choice = True
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta") or {}

                r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if r_piece:
                    reasoning_parts.append(str(r_piece))
                    if on_delta:
                        on_delta({"type": "reasoning", "text": str(r_piece)})

                c_piece = delta.get("content") or ""
                if c_piece:
                    content_parts.append(str(c_piece))
                    if on_delta:
                        on_delta({"type": "content", "text": str(c_piece)})

                for tc_delta in delta.get("tool_calls") or []:
                    if not isinstance(tc_delta, dict):
                        continue
                    idx = int(tc_delta.get("index", 0))
                    slot = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc_delta.get("id"):
                        slot["id"] = str(tc_delta["id"])
                    fn = tc_delta.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["arguments"] += str(fn["arguments"])

        if not saw_choice:
            raise RetryableAPIError("API stream ended without any choices.")

        clean_content, reasoning = extract_think_blocks(
            "".join(content_parts), "".join(reasoning_parts)
        )
        tool_calls = [
            ToolCall(
                id=slot["id"] or f"call_{idx}",
                name=slot["name"],
                arguments_json=slot["arguments"] or "{}",
            )
            for idx, slot in sorted(tc_acc.items())
            if slot["name"]
        ]
        if tool_calls and finish_reason == "stop":
            finish_reason = "tool_calls"

        return ChatResponse(
            content=clean_content,
            reasoning=reasoning,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
        )
