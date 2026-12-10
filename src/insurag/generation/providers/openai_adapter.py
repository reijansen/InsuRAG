from __future__ import annotations

import time
from typing import Any

from .base import (
    ProviderFailure,
    ProviderResponse,
    response_headers,
    retry_after_seconds,
)


def classify_openai_error(exc: Exception) -> ProviderFailure:
    name = type(exc).__name__.lower()
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    code = str(getattr(exc, "code", "") or "").lower()
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict):
            code += " " + str(error.get("code", "")).lower()
            code += " " + str(error.get("type", "")).lower()
    message = str(exc).lower()
    details = f"{code} {message}"
    retry_after = retry_after_seconds(response_headers(exc))

    if "timeout" in name or "timeout" in message:
        return ProviderFailure(
            "timeout", retryable=True, failover_eligible=True, retry_after=retry_after
        )
    if "connection" in name or "connection" in message:
        return ProviderFailure(
            "connection_error", retryable=True, failover_eligible=True
        )
    if status == 429 or "ratelimit" in name or "rate_limit" in code:
        if any(
            term in details
            for term in (
                "insufficient_quota",
                "billing",
                "credits",
                "quota_exceeded",
                "current quota",
                "exceeded your quota",
            )
        ):
            return ProviderFailure(
                "quota_exhausted", retryable=False, failover_eligible=True
            )
        return ProviderFailure(
            "rate_limit",
            retryable=True,
            failover_eligible=True,
            retry_after=retry_after,
        )
    if status in {408, 500, 502, 503, 504, 529}:
        return ProviderFailure(
            "service_unavailable",
            retryable=True,
            failover_eligible=True,
            retry_after=retry_after,
        )
    if status in {401, 403} or "authentication" in name:
        return ProviderFailure(
            "invalid_credentials", retryable=False, failover_eligible=False
        )
    if status == 400 or "badrequest" in name:
        return ProviderFailure(
            "invalid_request", retryable=False, failover_eligible=False
        )
    if "refusal" in name or "content_filter" in details:
        return ProviderFailure(
            "content_refusal", retryable=False, failover_eligible=False
        )
    return ProviderFailure("provider_error", retryable=False, failover_eligible=False)


class OpenAIAdapter:
    provider = "openai"

    def __init__(
        self, api_key: str | None = None, *, timeout: int = 45, client: Any = None
    ):
        self.timeout = timeout
        if client is None:
            from openai import OpenAI

            client = OpenAI(api_key=api_key, timeout=timeout, max_retries=0)
        self.client = client

    def complete(
        self,
        *,
        messages,
        model,
        temperature,
        response_format,
        timeout,
        max_output_tokens=2048,
    ):
        started = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=model,
                temperature=temperature,
                response_format=response_format,
                messages=messages,
                timeout=timeout,
                max_completion_tokens=max_output_tokens,
            )
        except Exception as exc:
            raise classify_openai_error(exc) from exc

        try:
            message = response.choices[0].message
            refusal = getattr(message, "refusal", None)
            if refusal:
                raise ProviderFailure(
                    "content_refusal", retryable=False, failover_eligible=False
                )
            content = message.content
            if not isinstance(content, str):
                content = ""
        except ProviderFailure:
            raise
        except (AttributeError, IndexError, TypeError) as exc:
            raise ProviderFailure(
                "malformed_response", retryable=False, failover_eligible=False
            ) from exc
        usage = getattr(response, "usage", None)
        return ProviderResponse(
            content=content,
            provider=self.provider,
            model=str(getattr(response, "model", None) or model),
            latency_ms=round((time.perf_counter() - started) * 1000),
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
        )
