"""OpenAI-compatible Chat Completions client with tool calling and SSE streaming."""

from __future__ import annotations

import json
import random
import re
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, NoReturn
from urllib.parse import urlsplit

import httpx

from tome.config import LLMProfileConfig
from tome.models import ChatResponse, ChatUsage, ToolCall

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>(.*)$", re.DOTALL | re.IGNORECASE)
_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
_COOLDOWN_STATUS = frozenset({429, 503})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class APIError(RuntimeError):
    """Base error for LLM API calls."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RetryableAPIError(APIError):
    """Transient timeout, transport, rate-limit, or 5xx failure."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code)
        self.retry_after = retry_after


class DeadlineExceededError(RetryableAPIError):
    """Phase-1 time budget exhausted before a request could complete."""


class NonRetryableAPIError(APIError):
    """Configuration, auth, or client-side request failure."""


def extract_think_blocks(
    content: str,
    existing_reasoning: str = "",
    *,
    allow_unclosed: bool = False,
) -> tuple[str, str]:
    """Extract <think>...</think> segments into reasoning and return (clean_content, reasoning)."""
    clean_existing = existing_reasoning.strip()
    if not content:
        return "", clean_existing
    found = [m.group(1).strip() for m in _THINK_RE.finditer(content) if m.group(1).strip()]
    clean = _THINK_RE.sub("", content) if found else content
    if allow_unclosed:
        unclosed = _UNCLOSED_THINK_RE.search(clean)
        if unclosed:
            tail = unclosed.group(1).strip()
            if tail:
                found.append(tail)
            clean = clean[: unclosed.start()]
    if not found:
        return content, clean_existing
    parts = [p for p in (clean_existing, *found) if p]
    return clean.strip(), "\n\n".join(parts)


def _normalize_base_url(raw: str) -> str:
    base = str(raw or "").strip().rstrip("/")
    for suffix in ("/chat/completions", "/models"):
        if base.endswith(suffix):
            base = base[: -len(suffix)].rstrip("/")
            break
    if not base.startswith(("http://", "https://")):
        raise NonRetryableAPIError(f"Invalid API base_url: {raw!r}")
    return base


def _is_loopback_url(base_url: str) -> bool:
    host = (urlsplit(base_url).hostname or "").strip().lower()
    return host in _LOOPBACK_HOSTS or host.endswith(".localhost")


def _collapse_ws(text: str, limit: int = 300) -> str:
    return " ".join(text.split())[:limit]


def _extract_text(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, list):
        return "".join(
            str(part.get("text", ""))
            for part in raw
            if isinstance(part, dict)
        )
    return str(raw)


def _parse_retry_after(headers: httpx.Headers) -> float | None:
    raw = headers.get("retry-after")
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        secs = float(text)
        if secs >= 0.0:
            return secs
        return None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = (dt - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, delta)


def _extract_error_from_obj(data: Any) -> tuple[str | None, int | None]:
    if not isinstance(data, dict):
        return None, None
    err = data.get("error")
    if isinstance(err, dict):
        raw_code = err.get("code")
        code = raw_code if isinstance(raw_code, int) and not isinstance(raw_code, bool) else None
        msg = err.get("message")
        if msg:
            return str(msg), code
        return None, code
    if isinstance(err, str) and err.strip():
        return err, None
    top_msg = data.get("message")
    if isinstance(top_msg, str) and top_msg.strip():
        return top_msg, None
    return None, None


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
    except ValueError:
        data = None
    if data is not None:
        msg, _ = _extract_error_from_obj(data)
        if msg:
            return _collapse_ws(msg)

    for raw_line in resp.text.splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if not body.startswith("{"):
            continue
        try:
            obj = json.loads(body)
        except ValueError:
            continue
        msg, _ = _extract_error_from_obj(obj)
        if msg:
            return _collapse_ws(msg)

    collapsed = _collapse_ws(resp.text)
    return collapsed if collapsed else f"HTTP {resp.status_code}"


def _raise_for_status(resp: httpx.Response) -> None:
    if 200 <= resp.status_code < 300:
        return
    msg = f"HTTP {resp.status_code}: {_parse_error_message(resp)}"
    if resp.status_code in _RETRYABLE_STATUS:
        raise RetryableAPIError(
            msg,
            status_code=resp.status_code,
            retry_after=_parse_retry_after(resp.headers),
        )
    raise NonRetryableAPIError(msg, status_code=resp.status_code)


def _raise_for_stream_error(err: Any) -> NoReturn:
    msg, code = _extract_error_from_obj({"error": err})
    clean = _collapse_ws(msg if msg is not None else str(err))
    if code is not None and 400 <= code < 500 and code not in _RETRYABLE_STATUS:
        raise NonRetryableAPIError(f"Stream error HTTP {code}: {clean}", status_code=code)
    raise RetryableAPIError(f"Stream error: {clean}", status_code=code)


def _parse_sync_data(data: Any) -> ChatResponse:
    if isinstance(data, dict) and data.get("error"):
        _raise_for_stream_error(data["error"])
    if not isinstance(data, dict):
        raise RetryableAPIError("Invalid JSON object returned from API.")
    choices = data.get("choices") or []
    if not choices:
        raise RetryableAPIError("API returned empty choices array.")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise RetryableAPIError("API returned malformed choice entry.")
    msg = choice.get("message") or {}
    raw_content = _extract_text(msg.get("content"))
    raw_reasoning = _extract_text(msg.get("reasoning_content") or msg.get("reasoning"))
    clean_content, reasoning = extract_think_blocks(raw_content, raw_reasoning)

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


class OpenAICompatClient:
    """Thin client over any OpenAI-compatible /chat/completions endpoint."""

    def __init__(
        self,
        profile: LLMProfileConfig,
        *,
        http_client: httpx.Client | None = None,
        max_retries: int | None = None,
        retry_backoff_sec: float | None = None,
        retry_max_backoff_sec: float | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
        jitter_fn: Callable[[float], float] | None = None,
        on_retry: Callable[[int, int, float, RetryableAPIError], None] | None = None,
        on_cooldown: Callable[[float], None] | None = None,
    ) -> None:
        self.profile = profile
        self.base_url = _normalize_base_url(profile.base_url)
        self._max_retries = max(
            0, int(profile.max_retries if max_retries is None else max_retries)
        )
        self._retry_backoff_sec = max(
            0.0,
            float(profile.retry_backoff_sec if retry_backoff_sec is None else retry_backoff_sec),
        )
        self._retry_max_backoff_sec = max(
            0.0,
            float(
                profile.retry_max_backoff_sec
                if retry_max_backoff_sec is None
                else retry_max_backoff_sec
            ),
        )
        self._sleep = sleep_fn or time.sleep
        self._monotonic = monotonic_fn or time.monotonic
        self._uses_real_clock = monotonic_fn is None
        self._jitter = jitter_fn or (lambda d: random.uniform(0.0, d * 0.15))
        self._on_retry = on_retry
        self._on_cooldown = on_cooldown
        self._cooldown_lock = threading.Lock()
        self._cooldown_until: float = 0.0

        self._owns_client = http_client is None
        timeout = profile.timeout_sec
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(
                connect=min(30.0, timeout),
                read=timeout,
                write=min(60.0, timeout),
                pool=min(30.0, timeout),
            ),
            limits=httpx.Limits(
                max_connections=32,
                max_keepalive_connections=16,
                keepalive_expiry=30.0,
            ),
            trust_env=not _is_loopback_url(self.base_url),
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OpenAICompatClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _headers(self, *, stream: bool = True, force_close: bool = False) -> dict[str, str]:
        if not self.profile.api_key:
            raise NonRetryableAPIError(
                f"Missing API key for profile '{self.profile.name}'. "
                f"Set environment variable {self.profile.api_key_env} (or OPENAI_API_KEY)."
            )
        headers = {
            "Authorization": f"Bearer {self.profile.api_key}",
            "Content-Type": "application/json",
        }
        if stream:
            headers["Accept"] = "text/event-stream"
            headers["Cache-Control"] = "no-cache"
        else:
            headers["Accept"] = "application/json"
        if force_close:
            headers["Connection"] = "close"
        return headers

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

    def _compute_retry_delay(self, retry_index: int, exc: RetryableAPIError) -> float:
        base = self._retry_backoff_sec
        cap = self._retry_max_backoff_sec
        if base > 0:
            delay = min(cap, base * (2 ** (retry_index - 1)))
            if exc.status_code in _COOLDOWN_STATUS:
                elevated_base = max(base * 2.5, 5.0)
                delay = max(delay, min(cap, elevated_base * (2 ** (retry_index - 1))))
        else:
            delay = 0.0
        if exc.retry_after is not None:
            delay = max(delay, min(max(cap, 120.0), max(0.0, exc.retry_after)))
        if delay > 0:
            delay += max(0.0, float(self._jitter(delay)))
        return delay

    def _record_cooldown(self, delay: float, exc: RetryableAPIError) -> float:
        if delay <= 0 or (exc.status_code not in _COOLDOWN_STATUS and exc.retry_after is None):
            return self._monotonic()
        with self._cooldown_lock:
            now = self._monotonic()
            target = now + delay
            if target > self._cooldown_until:
                self._cooldown_until = target
            return target

    def _clear_cooldown(self) -> None:
        with self._cooldown_lock:
            self._cooldown_until = 0.0

    def _remaining_budget(self, deadline: float | None) -> float | None:
        if deadline is None:
            return None
        return deadline - self._monotonic()

    def _request_timeout(self, deadline: float | None) -> httpx.Timeout | None:
        if deadline is None:
            return None
        remaining = deadline - self._monotonic()
        if remaining <= 0:
            raise DeadlineExceededError("Time budget exhausted before request start.")
        return httpx.Timeout(
            connect=min(30.0, remaining),
            read=min(self.profile.timeout_sec, remaining),
            write=min(60.0, remaining),
            pool=min(30.0, remaining),
        )

    def _wait_for_cooldown(
        self,
        min_now: float | None = None,
        deadline: float | None = None,
    ) -> None:
        with self._cooldown_lock:
            until = self._cooldown_until
        now = self._monotonic()
        if min_now is not None:
            now = max(now, min_now)
        wait = until - now
        if wait > 0:
            if deadline is not None and (now + wait) >= deadline:
                raise DeadlineExceededError("Time budget exhausted during upstream cooldown.")
            if self._on_cooldown is not None:
                self._on_cooldown(wait)
            self._sleep(wait)

    def chat_completions(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        stream: bool = True,
        on_delta: Callable[[dict[str, str]], None] | None = None,
        deadline: float | None = None,
    ) -> ChatResponse:
        url = f"{self.base_url}/chat/completions"
        base_headers = self._headers(stream=stream)
        payload = self._build_payload(messages, tools=tools, tool_choice=tool_choice, stream=stream)

        self._wait_for_cooldown(deadline=deadline)

        force_close = False
        for attempt in range(self._max_retries + 1):
            req_timeout = self._request_timeout(deadline)
            headers = dict(base_headers)
            if force_close:
                headers["Connection"] = "close"
            next_force_close = False
            try:
                if stream:
                    resp = self._call_stream(
                        url,
                        headers,
                        payload,
                        on_delta=on_delta,
                        deadline=deadline,
                        timeout=req_timeout,
                    )
                else:
                    resp = self._call_sync(url, headers, payload, timeout=req_timeout)
                self._clear_cooldown()
                return resp
            except (NonRetryableAPIError, DeadlineExceededError):
                raise
            except RetryableAPIError as exc:
                retry_exc = exc
            except httpx.TimeoutException as exc:
                if deadline is not None and self._monotonic() >= deadline:
                    raise DeadlineExceededError(f"Time budget exhausted on request timeout: {exc}") from exc
                retry_exc = RetryableAPIError(f"Request timed out: {exc}")
            except httpx.TransportError as exc:
                retry_exc = RetryableAPIError(f"Transport error: {exc}")
                next_force_close = True

            delay = self._compute_retry_delay(attempt + 1, retry_exc)
            cooldown_target = self._record_cooldown(delay, retry_exc)
            if attempt >= self._max_retries:
                raise retry_exc
            if deadline is not None and (self._monotonic() + delay) >= deadline:
                raise DeadlineExceededError(
                    f"Time budget exhausted before retry {attempt + 1}: {retry_exc}"
                ) from retry_exc
            if self._on_retry is not None:
                self._on_retry(attempt + 1, self._max_retries, delay, retry_exc)
            if delay > 0:
                self._sleep(delay)
            self._wait_for_cooldown(min_now=cooldown_target, deadline=deadline)
            force_close = next_force_close

        raise AssertionError("Unreachable retry loop exit")

    def _call_sync(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        *,
        timeout: httpx.Timeout | None = None,
    ) -> ChatResponse:
        resp = self._client.post(
            url,
            headers=headers,
            json=payload,
            timeout=timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT,
        )
        _raise_for_status(resp)
        try:
            data = resp.json()
        except ValueError as exc:
            raise RetryableAPIError(f"Invalid JSON response from API: {exc}") from exc
        return _parse_sync_data(data)

    def _call_stream(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        *,
        on_delta: Callable[[dict[str, str]], None] | None = None,
        deadline: float | None = None,
        timeout: httpx.Timeout | None = None,
    ) -> ChatResponse:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tc_acc: dict[int, dict[str, str]] = {}
        finish_reason = "stop"
        usage = ChatUsage()
        saw_choice = False
        saw_done = False
        saw_finish_reason = False
        truncated_by_deadline = False
        deadline_event = threading.Event()

        with self._client.stream(
            "POST",
            url,
            headers=headers,
            json=payload,
            timeout=timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT,
        ) as resp:
            if resp.status_code < 200 or resp.status_code >= 300:
                resp.read()
                _raise_for_status(resp)

            content_type = resp.headers.get("content-type", "").lower()
            if "application/json" in content_type and "text/event-stream" not in content_type:
                resp.read()
                try:
                    data = resp.json()
                except ValueError as exc:
                    raise RetryableAPIError(f"Invalid JSON response from API: {exc}") from exc
                return _parse_sync_data(data)

            timer: threading.Timer | None = None
            if deadline is not None and self._uses_real_clock:
                rem = deadline - self._monotonic()
                if rem <= 0:
                    truncated_by_deadline = True
                else:
                    def _on_deadline() -> None:
                        deadline_event.set()
                        try:
                            resp.close()
                        except Exception:
                            pass

                    timer = threading.Timer(rem, _on_deadline)
                    timer.daemon = True
                    timer.start()

            try:
                if not truncated_by_deadline:
                    for raw_line in resp.iter_lines():
                        if deadline is not None and (deadline_event.is_set() or self._monotonic() >= deadline):
                            truncated_by_deadline = True
                            break

                        line = raw_line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        body = line[5:].strip()
                        if body == "[DONE]":
                            saw_done = True
                            break
                        try:
                            chunk = json.loads(body)
                        except ValueError:
                            continue
                        if not isinstance(chunk, dict):
                            continue

                        err = chunk.get("error")
                        if err:
                            _raise_for_stream_error(err)

                        if chunk.get("usage"):
                            usage = _parse_usage(chunk["usage"])

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        if not isinstance(choice, dict):
                            continue
                        saw_choice = True
                        if choice.get("finish_reason"):
                            finish_reason = str(choice["finish_reason"])
                            saw_finish_reason = True
                        delta = choice.get("delta") or {}

                        r_piece = _extract_text(delta.get("reasoning_content") or delta.get("reasoning"))
                        if r_piece:
                            reasoning_parts.append(r_piece)
                            if on_delta:
                                on_delta({"type": "reasoning", "text": r_piece})

                        c_piece = _extract_text(delta.get("content"))
                        if c_piece:
                            content_parts.append(c_piece)
                            if on_delta:
                                on_delta({"type": "content", "text": c_piece})

                        for tc_delta in delta.get("tool_calls") or []:
                            if not isinstance(tc_delta, dict):
                                continue
                            idx = int(tc_delta.get("index") or 0)
                            slot = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                            if tc_delta.get("id"):
                                slot["id"] = str(tc_delta["id"])
                            fn = tc_delta.get("function") or {}
                            if fn.get("name"):
                                slot["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                slot["arguments"] += str(fn["arguments"])

                        if deadline is not None and (deadline_event.is_set() or self._monotonic() >= deadline):
                            truncated_by_deadline = True
                            break
            except (httpx.StreamClosed, httpx.TransportError, httpx.TimeoutException, OSError):
                if deadline_event.is_set() or (deadline is not None and self._monotonic() >= deadline):
                    truncated_by_deadline = True
                else:
                    raise
            finally:
                if timer is not None:
                    timer.cancel()

        if truncated_by_deadline:
            clean_content, reasoning = extract_think_blocks(
                "".join(content_parts),
                "".join(reasoning_parts),
                allow_unclosed=True,
            )
            return ChatResponse(
                content=clean_content,
                reasoning=reasoning,
                tool_calls=[],
                finish_reason="time_budget",
                usage=usage,
                truncated_by_deadline=True,
            )

        if not saw_choice:
            raise RetryableAPIError("API stream ended without any choices.")
        if not saw_done and not saw_finish_reason:
            raise RetryableAPIError("API stream ended prematurely before completion.")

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
            truncated_by_deadline=False,
        )
