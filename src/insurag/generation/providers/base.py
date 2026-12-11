from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol


class ProviderFailure(Exception):
    """Sanitized provider failure; raw SDK messages must not reach users or logs."""

    def __init__(
        self,
        category: str,
        *,
        retryable: bool,
        failover_eligible: bool,
        retry_after: float | None = None,
        retries_used: int = 0,
        stage: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(category)
        self.category = category
        self.retryable = retryable
        self.failover_eligible = failover_eligible
        self.retry_after = retry_after
        self.retries_used = retries_used
        self.stage = stage
        self.metrics = metrics or {}


class ProviderConfigurationError(Exception):
    def __init__(self, category: str) -> None:
        super().__init__(category)
        self.category = category


@dataclass(frozen=True)
class ProviderResponse:
    content: str
    provider: str
    model: str
    latency_ms: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    retry_wait_ms: int = 0


class ProviderAdapter(Protocol):
    def complete(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        response_format: dict[str, Any],
        timeout: int,
        max_output_tokens: int,
    ) -> ProviderResponse: ...


def retry_after_seconds(headers: Any, *, now: datetime | None = None) -> float | None:
    """Read Retry-After without retaining or exposing provider response bodies."""
    if not headers:
        return None
    value = None
    try:
        value = headers.get("retry-after") or headers.get("Retry-After")
    except AttributeError:
        return None
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            target = parsedate_to_datetime(str(value))
            if target.tzinfo is None:
                target = target.replace(tzinfo=UTC)
            return max(0.0, (target - (now or datetime.now(UTC))).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def response_headers(exc: Any) -> Any:
    response = getattr(exc, "response", None)
    return getattr(response, "headers", None)
