from __future__ import annotations

import json
import re
import time
from typing import Any
from types import SimpleNamespace

from .base import (
    ProviderFailure,
    ProviderResponse,
    response_headers,
    retry_after_seconds,
)


def classify_gemini_error(exc: Exception) -> ProviderFailure:
    name = type(exc).__name__.lower()
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if not isinstance(status, int):
        status = getattr(getattr(exc, "response", None), "status_code", None)
    details = str(exc).lower()
    retry_after = retry_after_seconds(response_headers(exc))
    if (
        status in {401, 403}
        or "unauthorized" in details
        or "api key not valid" in details
    ):
        return ProviderFailure(
            "invalid_credentials", retryable=False, failover_eligible=False
        )
    model_unavailable = bool(
        re.search(
            r"\bmodels?\b.{0,100}\b(?:not found|is not found|does not exist|not available|is not available)\b",
            details,
        )
        or "model_not_found" in details
        or "not supported for generatecontent" in details
        or (status == 404 and ("model" in details or "models/" in details))
    )
    if model_unavailable:
        return ProviderFailure(
            "model_unavailable", retryable=False, failover_eligible=True
        )
    if retry_after is None:
        match = re.search(r"retry(?:\s+in|delay)[^0-9]*(\d+(?:\.\d+)?)\s*s", details)
        if match:
            retry_after = float(match.group(1))
    if "timeout" in name or "timeout" in details:
        return ProviderFailure(
            "timeout", retryable=True, failover_eligible=True, retry_after=retry_after
        )
    if "connection" in name or "connection" in details:
        return ProviderFailure(
            "connection_error", retryable=True, failover_eligible=True
        )
    if status == 429 or "resource_exhausted" in name or "resource exhausted" in details:
        if any(
            term in details
            for term in ("per day", "daily quota", "quota exceeded", "limit: 0")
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
    if status == 400:
        return ProviderFailure(
            "invalid_request", retryable=False, failover_eligible=False
        )
    if "safety" in details or "blocked" in details:
        return ProviderFailure(
            "content_refusal", retryable=False, failover_eligible=False
        )
    return ProviderFailure("provider_error", retryable=False, failover_eligible=False)


class GeminiAdapter:
    provider = "gemini"

    def __init__(self, api_key: str, *, timeout: int = 45, client: Any = None):
        self.timeout = timeout
        if client is None:
            from google import genai
            from google.genai import types

            http_options = types.HttpOptions(
                timeout=timeout * 1000,
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            client = genai.Client(api_key=api_key, http_options=http_options)
            self._types = types
        else:
            self._types = None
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
        system = "\n\n".join(
            item["content"] for item in messages if item["role"] == "system"
        )
        prompt = "\n\n".join(
            item["content"] for item in messages if item["role"] != "system"
        )
        config_options = {
            "system_instruction": system,
            "temperature": temperature,
            "response_mime_type": "application/json",
            "max_output_tokens": max_output_tokens,
        }
        if response_format.get("type") == "json_schema":
            schema = response_format.get("schema")
            if not isinstance(schema, dict):
                raise ProviderFailure(
                    "invalid_response_schema",
                    retryable=False,
                    failover_eligible=False,
                )
            config_options["response_json_schema"] = schema
        started = time.perf_counter()
        try:
            response = self.client.models.generate_content(
                model=model,
                contents=prompt,
                config=(
                    self._types.GenerateContentConfig if self._types else SimpleNamespace
                )(**config_options),
            )
        except Exception as exc:
            raise classify_gemini_error(exc) from exc
        try:
            feedback = getattr(response, "prompt_feedback", None)
            block_reason = str(getattr(feedback, "block_reason", "")).lower()
            if (
                block_reason
                and block_reason != "none"
                and "unspecified" not in block_reason
            ):
                raise ProviderFailure(
                    "content_refusal", retryable=False, failover_eligible=False
                )
            candidates = getattr(response, "candidates", None) or []
            if candidates:
                reason = str(getattr(candidates[0], "finish_reason", "")).lower()
                if "safety" in reason or "block" in reason:
                    raise ProviderFailure(
                        "content_refusal", retryable=False, failover_eligible=False
                    )
            content = response.text
            if not content:
                parsed = getattr(response, "parsed", None)
                if isinstance(parsed, dict):
                    content = json.dumps(parsed, ensure_ascii=False)
                elif callable(getattr(parsed, "model_dump", None)):
                    content = json.dumps(
                        parsed.model_dump(mode="json"), ensure_ascii=False
                    )
                else:
                    content = ""
        except ProviderFailure:
            raise
        except (AttributeError, TypeError, ValueError) as exc:
            raise ProviderFailure(
                "malformed_response", retryable=False, failover_eligible=False
            ) from exc
        usage = getattr(response, "usage_metadata", None)
        return ProviderResponse(
            content=content,
            provider=self.provider,
            model=str(getattr(response, "model_version", None) or model),
            latency_ms=round((time.perf_counter() - started) * 1000),
            input_tokens=getattr(usage, "prompt_token_count", None),
            output_tokens=getattr(usage, "candidates_token_count", None),
        )
