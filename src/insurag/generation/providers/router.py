from __future__ import annotations

import os
import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from dotenv import load_dotenv

from .base import (
    ProviderAdapter,
    ProviderConfigurationError,
    ProviderFailure,
    ProviderResponse,
)
from .gemini_adapter import GeminiAdapter
from .openai_adapter import OpenAIAdapter

SUPPORTED_PROVIDERS = {"openai", "gemini"}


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
    """Validate configuration before making a request, then create primary/fallback adapters."""
    load_dotenv()
    adapters = dict(adapters or {})
    if client is not None:
        model = os.getenv("OPENAI_MODEL") or "injected-openai-model"
        return [ProviderSlot("openai", model, OpenAIAdapter(client=client))]

    primary = os.getenv("INSURAG_PRIMARY_PROVIDER", "openai").strip().lower()
    fallback = os.getenv("INSURAG_FALLBACK_PROVIDER", "").strip().lower()
    if primary not in SUPPORTED_PROVIDERS or (
        fallback and fallback not in SUPPORTED_PROVIDERS
    ):
        raise ProviderConfigurationError("unsupported_provider")
    if fallback == primary:
        raise ProviderConfigurationError("duplicate_provider")
    provider_names = [primary] + ([fallback] if fallback else [])
    slots = []
    for name in provider_names:
        model_var = "OPENAI_MODEL" if name == "openai" else "GEMINI_MODEL"
        key_var = "OPENAI_API_KEY" if name == "openai" else "GEMINI_API_KEY"
        model = os.getenv(model_var, "").strip()
        api_key = (
            os.getenv(key_var)
            or (os.getenv("GOOGLE_API_KEY") if name == "gemini" else "")
            or ""
        ).strip()
        if not model:
            raise ProviderConfigurationError(f"missing_{model_var.lower()}")
        if name not in adapters and not api_key:
            raise ProviderConfigurationError(f"missing_{key_var.lower()}")
        adapter = adapters.get(name)
        if adapter is None:
            timeout = _bounded_int(
                "INSURAG_PROVIDER_TIMEOUT",
                os.getenv("INSURAG_PROVIDER_TIMEOUT"),
                45,
                5,
                120,
            )
            adapter = (
                OpenAIAdapter(api_key, timeout=timeout)
                if name == "openai"
                else GeminiAdapter(api_key, timeout=timeout)
            )
        slots.append(ProviderSlot(name, model, adapter))
    return slots


def complete_with_retries(
    slot: ProviderSlot,
    *,
    messages: list[dict[str, str]],
    timeout: int,
    policy: RetryPolicy,
    sleeper: Callable[[float], None] = time.sleep,
    random_fn: Callable[[], float] = random.random,
) -> tuple[ProviderResponse, int]:
    retries_used = 0
    while True:
        try:
            response = slot.adapter.complete(
                messages=messages,
                model=slot.model,
                temperature=policy.temperature,
                response_format={"type": "json_object"},
                timeout=timeout,
                max_output_tokens=policy.max_output_tokens,
            )
            if not isinstance(response, ProviderResponse) or not isinstance(
                response.content, str
            ):
                raise ProviderFailure(
                    "malformed_response", retryable=False, failover_eligible=False
                )
            return response, retries_used
        except ProviderFailure as failure:
            if not failure.retryable or retries_used >= policy.retries:
                failure.retries_used = retries_used
                raise
            exponential = min(policy.max_delay, policy.base_delay * (2**retries_used))
            jittered = exponential * (0.75 + 0.5 * max(0.0, min(1.0, random_fn())))
            delay = failure.retry_after if failure.retry_after is not None else jittered
            sleeper(max(0.0, min(policy.max_delay, delay)))
            retries_used += 1
        except Exception as exc:
            raise ProviderFailure(
                "provider_error", retryable=False, failover_eligible=False
            ) from exc
