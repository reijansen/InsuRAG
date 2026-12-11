from __future__ import annotations

import os
import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from dotenv import load_dotenv

from .base import (
    ProviderAdapter,
    ProviderConfigurationError,
    ProviderFailure,
    ProviderResponse,
)
from .gemini_adapter import GeminiAdapter

SUPPORTED_PROVIDER = "gemini"
MAX_FALLBACK_MODELS = 5


def _looks_like_text_generation_model(model: str) -> bool:
    lowered = model.lower()
    specialized_tokens = {
        "audio",
        "image",
        "live",
        "omni",
        "transcribe",
        "translate",
        "tts",
        "video",
    }
    return lowered.startswith(("gemini-", "gemma-")) and not (
        set(lowered.split("-")) & specialized_tokens
    )


@dataclass(frozen=True)
class ProviderSlot:
    name: str
    model: str
    adapter: ProviderAdapter


@dataclass(frozen=True)
class RetryPolicy:
    retries: int = 1
    timeout: int = 45
    base_delay: float = 0.5
    max_delay: float = 8.0
    temperature: float = 0.0
    max_output_tokens: int = 2048


def _bounded_int(
    name: str, value: str | None, default: int, low: int, high: int
) -> int:
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ProviderConfigurationError("invalid_configuration") from exc
    if parsed < low or parsed > high:
        raise ProviderConfigurationError("invalid_configuration")
    return parsed


def retry_policy_from_env() -> RetryPolicy:
    raw_temperature = os.getenv("INSURAG_GENERATION_TEMPERATURE", "0")
    try:
        temperature = float(raw_temperature)
    except ValueError as exc:
        raise ProviderConfigurationError("invalid_configuration") from exc
    if not 0 <= temperature <= 2:
        raise ProviderConfigurationError("invalid_configuration")
    return RetryPolicy(
        retries=_bounded_int(
            "INSURAG_PROVIDER_RETRIES", os.getenv("INSURAG_PROVIDER_RETRIES"), 1, 0, 3
        ),
        timeout=_bounded_int(
            "INSURAG_PROVIDER_TIMEOUT",
            os.getenv("INSURAG_PROVIDER_TIMEOUT"),
            45,
            5,
            120,
        ),
        max_output_tokens=_bounded_int(
            "INSURAG_MAX_OUTPUT_TOKENS",
            os.getenv("INSURAG_MAX_OUTPUT_TOKENS"),
            2048,
            128,
            16384,
        ),
        temperature=temperature,
    )


def provider_plan(
    *,
    client=None,
    adapters: Mapping[str, ProviderAdapter] | None = None,
) -> list[ProviderSlot]:
    """Create primary and optional fallback model slots for the Gemini API."""
    load_dotenv()
    adapters = dict(adapters or {})
    if client is not None:
        model = os.getenv("GEMINI_MODEL") or "injected-gemini-model"
        return [ProviderSlot(SUPPORTED_PROVIDER, model, GeminiAdapter("", client=client))]

    primary_model = os.getenv("GEMINI_MODEL", "").strip()
    if not primary_model:
        raise ProviderConfigurationError("missing_gemini_model")

    configured_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS")
    legacy_fallback = os.getenv("GEMINI_FALLBACK_MODEL", "")
    if configured_fallbacks is not None:
        if not configured_fallbacks.strip():
            fallback_models: list[str] = []
        else:
            raw_models = configured_fallbacks.split(",")
            fallback_models = [model.strip() for model in raw_models]
            if any(not model for model in fallback_models):
                raise ProviderConfigurationError("invalid_gemini_fallback_models")
    else:
        fallback_models = [legacy_fallback.strip()] if legacy_fallback.strip() else []

    if len(fallback_models) > MAX_FALLBACK_MODELS:
        raise ProviderConfigurationError("too_many_gemini_fallback_models")
    models = [primary_model, *fallback_models]
    if len(set(models)) != len(models):
        raise ProviderConfigurationError("duplicate_gemini_model")
    if any(not model or any(char.isspace() for char in model) for model in models):
        raise ProviderConfigurationError("invalid_gemini_model")
    if not adapters and any(not _looks_like_text_generation_model(model) for model in models):
        raise ProviderConfigurationError("unsupported_gemini_model_type")

    shared_adapter = adapters.get(SUPPORTED_PROVIDER)
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    model_adapters = {
        model: adapters.get(f"{SUPPORTED_PROVIDER}:{model}") or shared_adapter
        for model in models
    }
    if any(adapter is None for adapter in model_adapters.values()) and not api_key:
        raise ProviderConfigurationError("missing_gemini_api_key")
    if any(adapter is None for adapter in model_adapters.values()):
        timeout = _bounded_int(
            "INSURAG_PROVIDER_TIMEOUT",
            os.getenv("INSURAG_PROVIDER_TIMEOUT"),
            45,
            5,
            120,
        )
        shared_adapter = GeminiAdapter(api_key, timeout=timeout)
    return [
        ProviderSlot(SUPPORTED_PROVIDER, model, model_adapters[model] or shared_adapter)
        for model in models
    ]


def complete_with_retries(
    slot: ProviderSlot,
    *,
    messages: list[dict[str, str]],
    timeout: int,
    policy: RetryPolicy,
    response_format: dict[str, object] | None = None,
    sleeper: Callable[[float], None] = time.sleep,
    random_fn: Callable[[], float] = random.random,
) -> tuple[ProviderResponse, int]:
    retries_used = 0
    retry_wait_ms = 0.0
    while True:
        try:
            response = slot.adapter.complete(
                messages=messages,
                model=slot.model,
                temperature=policy.temperature,
                response_format=response_format or {"type": "json_object"},
                timeout=timeout,
                max_output_tokens=policy.max_output_tokens,
            )
            if not isinstance(response, ProviderResponse) or not isinstance(
                response.content, str
            ):
                raise ProviderFailure(
                    "malformed_response", retryable=False, failover_eligible=False
                )
            return replace(response, retry_wait_ms=round(retry_wait_ms, 2)), retries_used
        except ProviderFailure as failure:
            if not failure.retryable or retries_used >= policy.retries:
                failure.retries_used = retries_used
                failure.metrics = {
                    **failure.metrics,
                    "retry_wait_ms": retry_wait_ms,
                }
                raise
            exponential = min(policy.max_delay, policy.base_delay * (2**retries_used))
            jittered = exponential * (0.75 + 0.5 * max(0.0, min(1.0, random_fn())))
            delay = failure.retry_after if failure.retry_after is not None else jittered
            wait_seconds = max(0.0, min(policy.max_delay, delay))
            sleeper(wait_seconds)
            retry_wait_ms += wait_seconds * 1000
            retries_used += 1
        except Exception as exc:
            raise ProviderFailure(
                "provider_error",
                retryable=False,
                failover_eligible=False,
                metrics={"retry_wait_ms": retry_wait_ms},
            ) from exc
