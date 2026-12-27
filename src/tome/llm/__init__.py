"""OpenAI-compatible LLM client package."""

from .client import APIError, NonRetryableAPIError, OpenAICompatClient, RetryableAPIError

__all__ = [
    "APIError",
    "NonRetryableAPIError",
    "OpenAICompatClient",
    "RetryableAPIError",
]
