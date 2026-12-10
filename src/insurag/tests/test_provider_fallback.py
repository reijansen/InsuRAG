import json
import sys
import types
from datetime import UTC, datetime
from email.utils import format_datetime
from types import SimpleNamespace

import pytest

from insurag.generation.answer import Passage, generate_answer
from insurag.generation.providers.base import (
    ProviderFailure,
    ProviderResponse,
    retry_after_seconds,
)
from insurag.generation.providers.gemini_adapter import classify_gemini_error
from insurag.generation.providers.openai_adapter import classify_openai_error


class FakeAdapter:
    def __init__(self, *outcomes, provider):
        self.outcomes = list(outcomes)
        self.provider = provider
        self.calls = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, ProviderResponse):
            return outcome
        return ProviderResponse(
            content=_normalize_legacy_verifier(outcome, kwargs),
            provider=self.provider,
            model=f"{self.provider}-actual-model",
            latency_ms=10,
            input_tokens=5,
            output_tokens=3,
        )


def transient(category="service_unavailable", retry_after=None):
    return ProviderFailure(
        category, retryable=True, failover_eligible=True, retry_after=retry_after
    )


def response_for(text, *tags):
    return json.dumps(
        {
            "claims": [{"text": text, "citations": list(tags)}],
            "limitations": [],
            "abstain": False,
            "evidence_sufficiency": "sufficient",
        }
    )


def _normalize_legacy_verifier(content, kwargs):
    try:
        value = json.loads(content)
        user = json.loads(kwargs["messages"][1]["content"])
    except (TypeError, ValueError, KeyError, IndexError):
        return content
    if not isinstance(value, dict) or not isinstance(value.get("results"), list):
        return content
    if not value["results"] or "citations" in value["results"][0]:
        return content
    results = []
    for result, source_claim in zip(value["results"], user.get("claims", [])):
        classification = {
            "direct_support": "direct",
            "conflict_described": "conflicting",
        }.get(
            result.get("evidence_classification"), result.get("evidence_classification")
        )
        support = result.get("support_status")
        results.append(
            {
                "claim_id": result.get("claim_id"),
                "support_status": support,
                "evidence_classification": classification,
                "temporal_status": "unknown",
                "citations": [
                    {
                        "tag": tag,
                        "status": (
                            "conflicts"
                            if classification == "conflicting"
                            else "does_not_support"
                            if support == "unsupported"
                            else "supports"
                        ),
                    }
                    for tag in source_claim.get("citation_tags", [])
                ],
            }
        )
    value["results"] = results
    value["evidence_sufficiency"] = (
        "conflicting"
        if any(item["evidence_classification"] == "conflicting" for item in results)
        else "insufficient"
        if any(item["support_status"] != "supported" for item in results)
        else "sufficient"
    )
    return json.dumps(value)


P = [
    Passage(
        chunk_id="chunk-1",
        source_id="source-1",
        source_title="Primer",
        location={"page_start": 1, "page_end": 1},
        text="Death Benefit: 200% of Sum Insured",
    )
]


@pytest.fixture(autouse=True)
def provider_env(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_MODEL", "openai-configured")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-configured")
    monkeypatch.setenv("INSURAG_PRIMARY_PROVIDER", "openai")
    monkeypatch.setenv("INSURAG_FALLBACK_PROVIDER", "gemini")
    monkeypatch.setenv("INSURAG_PROVIDER_RETRIES", "1")
    monkeypatch.setenv(
        "INSURAG_GENERATION_LOG_PATH", str(tmp_path / "generation.jsonl")
    )


def test_primary_success_uses_one_provider_for_generation_and_check():
    openai = FakeAdapter(
        response_for("Death benefit is 200% of the sum insured.", "S1"),
        '{"results": [{"claim_id":"claim_001","support_status":"supported","evidence_classification":"direct_support"}]}',
        provider="openai",
    )
    gemini = FakeAdapter(provider="gemini")
    answer = generate_answer(
        "What is it?", P, provider_adapters={"openai": openai, "gemini": gemini}
    )
    assert answer.status == "answered"
    assert answer.generation_provider == answer.verification_provider == "openai"
    assert answer.generation_model == answer.verification_model == "openai-actual-model"
    assert answer.final_provider == "openai" and not answer.failover_used
    assert answer.retry_count == 0
    assert len(openai.calls) == 2 and not gemini.calls
    assert answer.input_tokens == 10 and answer.output_tokens == 6


def test_transient_primary_failure_retries_then_succeeds(monkeypatch):
    monkeypatch.setenv("INSURAG_FALLBACK_PROVIDER", "")
    delays = []
    openai = FakeAdapter(
        transient(),
        response_for("Death benefit is 200%.", "S1"),
        '{"results": [{"claim_id":"claim_001","support_status":"supported","evidence_classification":"direct_support"}]}',
        provider="openai",
    )
    answer = generate_answer(
        "What is it?",
        P,
        provider_adapters={"openai": openai},
        sleeper=delays.append,
        random_fn=lambda: 0.5,
    )
    assert answer.status == "answered" and answer.retry_count == 1
    assert delays == [0.5]
    assert len(openai.calls) == 3


def test_retry_after_is_honored_within_a_bounded_delay(monkeypatch):
    monkeypatch.setenv("INSURAG_FALLBACK_PROVIDER", "")
    delays = []
    openai = FakeAdapter(
        transient("rate_limit", retry_after=3.25),
        response_for("Death benefit is 200%.", "S1"),
        '{"results": [{"claim_id":"claim_001","support_status":"supported","evidence_classification":"direct_support"}]}',
        provider="openai",
    )
    answer = generate_answer(
        "What is it?",
        P,
        provider_adapters={"openai": openai},
        sleeper=delays.append,
        random_fn=lambda: 0.0,
    )
    assert answer.status == "answered" and delays == [3.25]


def test_exponential_retry_delay_is_bounded_and_deterministic(monkeypatch):
    monkeypatch.setenv("INSURAG_FALLBACK_PROVIDER", "")
    monkeypatch.setenv("INSURAG_PROVIDER_RETRIES", "2")
    delays = []
    openai = FakeAdapter(
        transient("timeout"),
        transient("timeout"),
        response_for("Death benefit is 200%.", "S1"),
        '{"results": [{"claim_id":"claim_001","support_status":"supported","evidence_classification":"direct_support"}]}',
        provider="openai",
    )
    answer = generate_answer(
        "What is it?",
        P,
        provider_adapters={"openai": openai},
        sleeper=delays.append,
        random_fn=lambda: 0.0,
    )
    assert answer.status == "answered" and answer.retry_count == 2
    assert delays == [0.375, 0.75]


def test_retry_delay_is_capped(monkeypatch):
    monkeypatch.setenv("INSURAG_FALLBACK_PROVIDER", "")
    delays = []
    openai = FakeAdapter(
        transient("rate_limit", retry_after=999),
        response_for("Death benefit is 200%.", "S1"),
        '{"results": [{"claim_id":"claim_001","support_status":"supported","evidence_classification":"direct_support"}]}',
        provider="openai",
    )
    answer = generate_answer(
        "What is it?",
        P,
        provider_adapters={"openai": openai},
        sleeper=delays.append,
        random_fn=lambda: 0.0,
    )
    assert answer.status == "answered" and delays == [8.0]


def test_retry_exhaustion_fails_over_and_records_attribution():
    openai = FakeAdapter(
        transient("rate_limit"), transient("rate_limit"), provider="openai"
    )
    gemini = FakeAdapter(
        response_for("Death benefit is 200%.", "S1"),
        '{"results": [{"claim_id":"claim_001","support_status":"supported","evidence_classification":"direct_support"}]}',
        provider="gemini",
    )
    answer = generate_answer(
        "What is it?",
        P,
        provider_adapters={"openai": openai, "gemini": gemini},
        sleeper=lambda _: None,
        random_fn=lambda: 0.5,
    )
    assert answer.status == "answered" and answer.final_provider == "gemini"
    assert answer.failover_used and answer.error_category == "rate_limit"
    assert answer.retry_count == 1
    assert answer.generation_provider == answer.verification_provider == "gemini"
    assert len(gemini.calls) == 2


def test_verification_exhaustion_discards_primary_answer_and_restarts_on_fallback():
    openai = FakeAdapter(
        response_for("Unsupported primary answer.", "S1"),
        transient("timeout"),
        transient("timeout"),
        provider="openai",
    )
    gemini = FakeAdapter(
        response_for("Death benefit is 200%.", "S1"),
        '{"results": [{"claim_id":"claim_001","support_status":"supported","evidence_classification":"direct_support"}]}',
        provider="gemini",
    )
    answer = generate_answer(
        "What is it?",
        P,
        provider_adapters={"openai": openai, "gemini": gemini},
        sleeper=lambda _: None,
        random_fn=lambda: 0.5,
    )
    assert answer.status == "answered" and answer.final_provider == "gemini"
    assert answer.failover_used and answer.retry_count == 1
    assert "Unsupported primary answer" not in answer.text
    assert answer.error_category == "timeout"


def test_non_retryable_auth_failure_does_not_fall_back():
    openai = FakeAdapter(
        ProviderFailure(
            "invalid_credentials", retryable=False, failover_eligible=False
        ),
        provider="openai",
    )
    gemini = FakeAdapter(provider="gemini")
    answer = generate_answer(
        "What is it?", P, provider_adapters={"openai": openai, "gemini": gemini}
    )
    assert (
        answer.status == "provider_error" and answer.error_code == "invalid_credentials"
    )
    assert not gemini.calls


@pytest.mark.parametrize(
    "category", ["invalid_request", "unsupported_parameter", "content_refusal"]
)
def test_non_retryable_provider_errors_do_not_retry_or_fall_back(category):
    openai = FakeAdapter(
        ProviderFailure(category, retryable=False, failover_eligible=False),
        provider="openai",
    )
    gemini = FakeAdapter(provider="gemini")
    answer = generate_answer(
        "What is it?", P, provider_adapters={"openai": openai, "gemini": gemini}
    )
    assert answer.status == "provider_error" and answer.error_code == category
    assert answer.retry_count == 0
    assert len(openai.calls) == 1 and not gemini.calls


def test_both_providers_unavailable_returns_typed_unavailable_without_partial_answer():
    openai = FakeAdapter(transient(), transient(), provider="openai")
    gemini = FakeAdapter(transient(), transient(), provider="gemini")
    answer = generate_answer(
        "What is it?",
        P,
        provider_adapters={"openai": openai, "gemini": gemini},
        sleeper=lambda _: None,
        random_fn=lambda: 0.5,
    )
    assert answer.status == "provider_unavailable" and answer.abstained
    assert (
        answer.text
        == "Answer generation is temporarily unavailable. Please try again later."
    )
    assert answer.retry_count == 2 and answer.failover_used
    assert answer.error_category == "service_unavailable"


def test_primary_partial_answer_is_discarded_when_fallback_also_fails():
    openai = FakeAdapter(
        response_for("Primary unsupported content.", "S1"),
        transient("timeout"),
        transient("timeout"),
        provider="openai",
    )
    gemini = FakeAdapter(
        transient("service_unavailable"),
        transient("service_unavailable"),
        provider="gemini",
    )
    answer = generate_answer(
        "What is it?",
        P,
        provider_adapters={"openai": openai, "gemini": gemini},
        sleeper=lambda _: None,
        random_fn=lambda: 0.5,
    )
    assert answer.status == "provider_unavailable"
    assert answer.abstained and "Primary unsupported content" not in answer.text
    assert answer.retry_count == 2 and answer.failover_used


def test_invalid_primary_output_is_not_retried_or_failed_over():
    openai = FakeAdapter("not-json", provider="openai")
    gemini = FakeAdapter(provider="gemini")
    answer = generate_answer(
        "What is it?", P, provider_adapters={"openai": openai, "gemini": gemini}
    )
    assert (
        answer.status == "validation_error" and answer.error_code == "malformed_output"
    )
    assert len(openai.calls) == 1 and not gemini.calls


def test_unsupported_primary_claim_does_not_trigger_fallback():
    openai = FakeAdapter(
        response_for("The policy guarantees a 500 peso refund.", "S1"),
        '{"results": [{"claim_id":"claim_001","support_status":"unsupported","evidence_classification":"direct_support"}]}',
        provider="openai",
    )
    gemini = FakeAdapter(provider="gemini")
    answer = generate_answer(
        "What is it?", P, provider_adapters={"openai": openai, "gemini": gemini}
    )
    assert answer.status == "validation_error" and answer.abstained
    assert answer.error_code == "unsupported_claim"
    assert len(openai.calls) == 2 and not gemini.calls


def test_fallback_output_still_uses_claim_and_evidence_validation():
    openai = FakeAdapter(transient(), transient(), provider="openai")
    gemini = FakeAdapter(
        response_for("The policy guarantees a 500 peso refund.", "S1"),
        '{"results": [{"claim_id":"claim_001","support_status":"unsupported","evidence_classification":"direct_support"}]}',
        provider="gemini",
    )
    answer = generate_answer(
        "What is it?",
        P,
        provider_adapters={"openai": openai, "gemini": gemini},
        sleeper=lambda _: None,
        random_fn=lambda: 0.5,
    )
    assert answer.status == "validation_error" and answer.abstained
    assert answer.final_provider == "gemini"
    assert answer.generation_provider == "gemini"
    assert answer.verification_provider == "gemini"
    assert answer.error_category == "service_unavailable"


def test_malformed_fallback_output_fails_validation_without_more_retries():
    openai = FakeAdapter(transient(), transient(), provider="openai")
    gemini = FakeAdapter("not-json", provider="gemini")
    answer = generate_answer(
        "What is it?",
        P,
        provider_adapters={"openai": openai, "gemini": gemini},
        sleeper=lambda _: None,
        random_fn=lambda: 0.5,
    )
    assert answer.status == "validation_error" and answer.abstained
    assert answer.failover_used and answer.generation_provider == "gemini"
    assert len(gemini.calls) == 1


def test_openai_429_classification_distinguishes_rate_limit_from_quota():
    rate_error = SimpleNamespace(
        status_code=429, code="rate_limit_exceeded", response=None
    )
    quota_error = SimpleNamespace(
        status_code=429,
        code="insufficient_quota",
        response=None,
        body={"error": {"code": "insufficient_quota"}},
    )
    rate = classify_openai_error(rate_error)
    quota = classify_openai_error(quota_error)
    assert rate.category == "rate_limit" and rate.retryable and rate.failover_eligible
    assert (
        quota.category == "quota_exhausted"
        and not quota.retryable
        and quota.failover_eligible
    )


@pytest.mark.parametrize(
    ("status", "message", "category", "retryable", "failover"),
    [
        (400, "unsupported parameter", "invalid_request", False, False),
        (401, "invalid key", "invalid_credentials", False, False),
        (503, "temporary overload", "service_unavailable", True, True),
    ],
)
def test_openai_http_error_classification(
    status, message, category, retryable, failover
):
    error = type("FakeSDKError", (Exception,), {"status_code": status})(message)
    failure = classify_openai_error(error)
    assert (failure.category, failure.retryable, failure.failover_eligible) == (
        category,
        retryable,
        failover,
    )


def test_content_refusal_is_non_retryable_and_not_failover_eligible():
    refusal_error = type("RefusalError", (Exception,), {})("refused")
    failure = classify_openai_error(refusal_error)
    assert failure.category == "content_refusal"
    assert not failure.retryable and not failure.failover_eligible


def test_gemini_resource_exhaustion_can_retry_or_fail_over_by_quota_kind():
    temporary = type("FakeAPIError", (Exception,), {"code": 429})(
        "resource exhausted: per minute"
    )
    exhausted = type("FakeAPIError", (Exception,), {"code": 429})(
        "daily quota exceeded"
    )
    transient_failure = classify_gemini_error(temporary)
    quota_failure = classify_gemini_error(exhausted)
    assert transient_failure.category == "rate_limit" and transient_failure.retryable
    assert quota_failure.category == "quota_exhausted" and not quota_failure.retryable
    assert quota_failure.failover_eligible


def test_retry_after_parser_accepts_seconds_and_caps_are_applied_by_policy():
    assert retry_after_seconds({"Retry-After": "2.5"}) == 2.5


def test_retry_after_http_date_uses_injected_clock():
    fixed_now = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
    retry_at = datetime(2030, 1, 1, 12, 0, 5, tzinfo=UTC)
    assert (
        retry_after_seconds({"Retry-After": format_datetime(retry_at)}, now=fixed_now)
        == 5
    )


def test_gemini_adapter_normalizes_request_and_response(monkeypatch):
    calls = []
    type_module = types.ModuleType("google.genai.types")
    type_module.GenerateContentConfig = lambda **kwargs: kwargs
    genai_module = types.ModuleType("google.genai")
    genai_module.types = type_module
    google_module = types.ModuleType("google")
    google_module.genai = genai_module
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.genai", genai_module)
    monkeypatch.setitem(sys.modules, "google.genai.types", type_module)

    class ModelAPI:
        @staticmethod
        def generate_content(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                text='{"results": [{"claim_id":"claim_001","support_status":"supported","evidence_classification":"direct_support"}]}',
                model_version="gemini-real",
                candidates=[],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=4, candidates_token_count=2
                ),
            )

    from insurag.generation.providers.gemini_adapter import GeminiAdapter

    adapter = GeminiAdapter("fake-key", client=SimpleNamespace(models=ModelAPI()))
    response = adapter.complete(
        messages=[
            {"role": "system", "content": "Rules"},
            {"role": "user", "content": "Data"},
        ],
        model="gemini-configured",
        temperature=0,
        response_format={"type": "json_object"},
        timeout=30,
    )
    assert calls[0]["contents"] == "Data"
    assert calls[0]["config"]["system_instruction"] == "Rules"
    assert calls[0]["config"]["response_mime_type"] == "application/json"
    assert response.provider == "gemini" and response.model == "gemini-real"
    assert response.input_tokens == 4 and response.output_tokens == 2


def test_fallback_configuration_is_validated_before_any_provider_call(monkeypatch):
    from insurag.generation.providers.router import (
        ProviderConfigurationError,
        provider_plan,
    )

    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-configured")
    openai = FakeAdapter(provider="openai")
    with pytest.raises(ProviderConfigurationError) as error:
        provider_plan(adapters={"openai": openai})
    assert error.value.category == "missing_gemini_api_key"
    assert not openai.calls


def test_invalid_configuration_is_typed_without_provider_calls(monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL")
    openai = FakeAdapter(provider="openai")
    answer = generate_answer("What is it?", P, provider_adapters={"openai": openai})
    assert answer.status == "configuration_error"
    assert answer.error_code == "missing_openai_model"
    assert not openai.calls


def test_retry_configuration_is_bounded(monkeypatch):
    from insurag.generation.providers.router import (
        ProviderConfigurationError,
        retry_policy_from_env,
    )

    monkeypatch.setenv("INSURAG_PROVIDER_RETRIES", "9")
    with pytest.raises(ProviderConfigurationError):
        retry_policy_from_env()


def test_generation_controls_are_configurable_and_passed_to_provider(monkeypatch):
    from insurag.generation.providers.router import (
        ProviderSlot,
        complete_with_retries,
        retry_policy_from_env,
    )

    monkeypatch.setenv("INSURAG_GENERATION_TEMPERATURE", "0.25")
    monkeypatch.setenv("INSURAG_MAX_OUTPUT_TOKENS", "3072")
    policy = retry_policy_from_env()
    assert policy.temperature == 0.25
    assert policy.max_output_tokens == 3072

    adapter = FakeAdapter("{}", provider="openai")
    complete_with_retries(
        ProviderSlot("openai", "fake-model", adapter),
        messages=[],
        timeout=policy.timeout,
        policy=policy,
        sleeper=lambda _: None,
        random_fn=lambda: 0.5,
    )
    assert adapter.calls[0]["temperature"] == 0.25
    assert adapter.calls[0]["max_output_tokens"] == 3072
