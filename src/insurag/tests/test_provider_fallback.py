import json
import sys
import types
from datetime import UTC, datetime
from email.utils import format_datetime
from types import SimpleNamespace

import pytest

from insurag.generation.answer import (
    EVIDENCE_RESPONSE_SCHEMA,
    GENERATION_RESPONSE_SCHEMA,
    Passage,
    generate_answer,
)
from insurag.generation.providers.base import ProviderFailure, ProviderResponse, retry_after_seconds
from insurag.generation.providers.gemini_adapter import GeminiAdapter, classify_gemini_error


def generated(text="Death benefit is 200% of the sum insured."):
    return json.dumps(
        {
            "claims": [{"text": text, "citations": ["S1"]}],
            "limitations": [],
            "abstain": False,
            "evidence_sufficiency": "sufficient",
        }
    )


VERIFIED = json.dumps(
    {
        "results": [
            {
                "claim_id": "claim_001",
                "support_status": "supported",
                "evidence_classification": "direct",
                "temporal_status": "unknown",
                "citations": [{"tag": "S1", "status": "supports"}],
            }
        ],
        "evidence_sufficiency": "sufficient",
    }
)

P = [
    Passage(
        chunk_id="chunk-1",
        source_id="source-1",
        source_title="Primer",
        location={"page_start": 1, "page_end": 1},
        text="Death Benefit: 200% of Sum Insured",
    )
]


class FakeAdapter:
    provider = "gemini"

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, ProviderResponse):
            return outcome
        return ProviderResponse(
            content=outcome,
            provider=self.provider,
            model=kwargs["model"],
            latency_ms=10,
            input_tokens=5,
            output_tokens=3,
        )


def transient(category="service_unavailable", retry_after=None):
    return ProviderFailure(
        category,
        retryable=True,
        failover_eligible=True,
        retry_after=retry_after,
    )


@pytest.fixture(autouse=True)
def provider_env(monkeypatch, tmp_path):
    monkeypatch.setattr("insurag.generation.providers.router.load_dotenv", lambda: None)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-primary-test")
    monkeypatch.delenv("GEMINI_FALLBACK_MODELS", raising=False)
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-fallback-test")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setenv("INSURAG_PROVIDER_RETRIES", "1")
    monkeypatch.setenv("INSURAG_GENERATION_LOG_PATH", str(tmp_path / "generation.jsonl"))


def run_with(adapters, **kwargs):
    return generate_answer(
        "What is it?",
        P,
        provider_adapters=adapters,
        sleeper=lambda _: None,
        random_fn=lambda: 0.5,
        **kwargs,
    )


def test_primary_model_success_uses_one_model_for_generation_and_verification():
    primary = FakeAdapter(generated(), VERIFIED)
    fallback = FakeAdapter()
    answer = run_with(
        {
            "gemini:gemini-primary-test": primary,
            "gemini:gemini-fallback-test": fallback,
        }
    )
    assert answer.status == "answered"
    assert answer.generation_provider == answer.verification_provider == "gemini"
    assert answer.generation_model == answer.verification_model == "gemini-primary-test"
    assert answer.primary_model == "gemini-primary-test"
    assert answer.provider_call_count == 2
    assert not answer.failover_used
    assert [call["model"] for call in primary.calls] == ["gemini-primary-test"] * 2
    assert primary.calls[0]["response_format"] == {
        "type": "json_schema",
        "schema": GENERATION_RESPONSE_SCHEMA,
    }
    assert primary.calls[1]["response_format"] == {
        "type": "json_schema",
        "schema": EVIDENCE_RESPONSE_SCHEMA,
    }
    assert not fallback.calls


def test_primary_transient_failure_retries_then_succeeds_without_fallback():
    primary = FakeAdapter(transient(), generated(), VERIFIED)
    fallback = FakeAdapter()
    answer = run_with(
        {
            "gemini:gemini-primary-test": primary,
            "gemini:gemini-fallback-test": fallback,
        }
    )
    assert answer.status == "answered" and not answer.failover_used
    assert answer.retry_count == 1
    assert answer.provider_call_count == 3
    assert len(primary.calls) == 3 and not fallback.calls


def test_exhausted_primary_transient_failure_fails_over_to_fallback_model():
    primary = FakeAdapter(transient(), transient())
    fallback = FakeAdapter(generated(), VERIFIED)
    answer = run_with(
        {
            "gemini:gemini-primary-test": primary,
            "gemini:gemini-fallback-test": fallback,
        }
    )
    assert answer.status == "answered" and answer.failover_used
    assert answer.final_provider == "gemini"
    assert answer.generation_model == answer.verification_model == "gemini-fallback-test"
    assert answer.primary_model == "gemini-primary-test"
    assert answer.provider_call_count == 4
    assert len(primary.calls) == 2 and len(fallback.calls) == 2


def test_verification_failure_discards_primary_and_restarts_from_fallback_model():
    primary = FakeAdapter(generated(), transient(), transient())
    fallback = FakeAdapter(generated(), VERIFIED)
    answer = run_with(
        {
            "gemini:gemini-primary-test": primary,
            "gemini:gemini-fallback-test": fallback,
        }
    )
    assert answer.status == "answered" and answer.failover_used
    assert answer.generation_model == answer.verification_model == "gemini-fallback-test"
    assert len(primary.calls) == 3 and len(fallback.calls) == 2
    assert answer.provider_call_count == 5


@pytest.mark.parametrize(
    "failure",
    [
        ProviderFailure("invalid_credentials", retryable=False, failover_eligible=False),
        ProviderFailure("invalid_request", retryable=False, failover_eligible=False),
        ProviderFailure("content_refusal", retryable=False, failover_eligible=False),
        ProviderFailure("malformed_response", retryable=False, failover_eligible=False),
    ],
)
def test_nonretryable_primary_failures_do_not_trigger_model_fallback(failure):
    primary = FakeAdapter(failure)
    fallback = FakeAdapter(generated(), VERIFIED)
    answer = run_with(
        {
            "gemini:gemini-primary-test": primary,
            "gemini:gemini-fallback-test": fallback,
        }
    )
    assert answer.status == "provider_error"
    assert not answer.failover_used and not fallback.calls


def test_malformed_primary_output_is_validation_error_without_fallback():
    primary = FakeAdapter("not-json")
    fallback = FakeAdapter(generated(), VERIFIED)
    answer = run_with(
        {
            "gemini:gemini-primary-test": primary,
            "gemini:gemini-fallback-test": fallback,
        }
    )
    assert answer.status == "validation_error" and answer.abstained
    assert not answer.failover_used and not fallback.calls


def test_malformed_fallback_output_still_fails_grounding_validation():
    primary = FakeAdapter(transient(), transient())
    fallback = FakeAdapter("not-json")
    answer = run_with(
        {
            "gemini:gemini-primary-test": primary,
            "gemini:gemini-fallback-test": fallback,
        }
    )
    assert answer.status == "validation_error" and answer.abstained
    assert answer.failover_used and answer.generation_model == "gemini-fallback-test"
    assert not answer.claims and not answer.citations


def test_both_models_unavailable_returns_typed_unavailable_without_partial_answer():
    primary = FakeAdapter(transient(), transient())
    fallback = FakeAdapter(transient(), transient())
    answer = run_with(
        {
            "gemini:gemini-primary-test": primary,
            "gemini:gemini-fallback-test": fallback,
        }
    )
    assert answer.status == "provider_unavailable"
    assert answer.abstained and not answer.claims and not answer.citations
    assert answer.error_category == "service_unavailable"


def test_fallback_model_must_differ_from_primary(monkeypatch):
    from insurag.generation.providers.router import ProviderConfigurationError, provider_plan

    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-primary-test")
    with pytest.raises(ProviderConfigurationError) as error:
        provider_plan(adapters={"gemini": FakeAdapter()})
    assert error.value.category == "duplicate_gemini_model"


def test_fallback_list_order_takes_precedence_over_legacy_setting(monkeypatch):
    from insurag.generation.providers.router import provider_plan

    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "gemini-second, gemini-third")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "legacy-fourth")
    slots = provider_plan(adapters={"gemini": FakeAdapter()})
    assert [slot.model for slot in slots] == [
        "gemini-primary-test", "gemini-second", "gemini-third"
    ]


def test_requested_gemini_and_gemma_model_chain_is_accepted_in_order(monkeypatch):
    from insurag.generation.providers.router import provider_plan

    monkeypatch.setenv("GEMINI_MODEL", "gemini-4-hydrogen")
    monkeypatch.setenv(
        "GEMINI_FALLBACK_MODELS",
        "gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite,"
        "gemini-3.1-flash-lite,gemma-4-31b-it",
    )
    slots = provider_plan(adapters={"gemini": FakeAdapter()})
    assert [slot.model for slot in slots] == [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemma-4-31b-it",
    ]


@pytest.mark.parametrize(
    ("fallbacks", "category"),
    [
        ("gemini-next,,gemini-last", "invalid_gemini_fallback_models"),
        ("gemini-primary-test", "duplicate_gemini_model"),
        ("one,two,three,four,five,six", "too_many_gemini_fallback_models"),
    ],
)
def test_fallback_list_configuration_is_validated(monkeypatch, fallbacks, category):
    from insurag.generation.providers.router import ProviderConfigurationError, provider_plan

    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", fallbacks)
    with pytest.raises(ProviderConfigurationError) as error:
        provider_plan(adapters={"gemini": FakeAdapter()})
    assert error.value.category == category


def test_model_specific_not_found_is_failover_eligible_but_not_retryable():
    failure = classify_gemini_error(
        type("FakeSDKError", (Exception,), {"code": 404})("model not found: fake-model")
    )
    assert failure.category == "model_unavailable"
    assert not failure.retryable and failure.failover_eligible


def test_model_chain_skips_unavailable_and_quota_exhausted_models(monkeypatch):
    monkeypatch.setenv(
        "GEMINI_FALLBACK_MODELS", "gemini-second-test,gemini-third-test"
    )
    primary = FakeAdapter(
        ProviderFailure("model_unavailable", retryable=False, failover_eligible=True)
    )
    second = FakeAdapter(
        ProviderFailure("quota_exhausted", retryable=False, failover_eligible=True)
    )
    third = FakeAdapter(generated(), VERIFIED)
    answer = run_with(
        {
            "gemini:gemini-primary-test": primary,
            "gemini:gemini-second-test": second,
            "gemini:gemini-third-test": third,
        }
    )
    assert answer.status == "answered" and answer.failover_used
    assert answer.primary_model == "gemini-primary-test"
    assert answer.generation_model == answer.verification_model == "gemini-third-test"
    assert len(primary.calls) == 1 and len(second.calls) == 1
    assert len(third.calls) == 2


def test_exhausted_model_chain_returns_unavailable_with_last_model_metadata(monkeypatch):
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "gemini-second-test,gemini-third-test")
    failures = lambda: ProviderFailure(
        "quota_exhausted", retryable=False, failover_eligible=True
    )
    adapters = {
        f"gemini:{model}": FakeAdapter(failures())
        for model in ("gemini-primary-test", "gemini-second-test", "gemini-third-test")
    }
    answer = run_with(adapters)
    assert answer.status == "provider_unavailable"
    assert answer.abstained and not answer.claims and not answer.citations
    assert answer.error_category == "quota_exhausted"
    assert answer.primary_model == "gemini-primary-test"
    assert answer.generation_model == "gemini-third-test"
    assert answer.failover_used
    assert answer.provider_call_count == 3
    assert "insufficient" not in " ".join(answer.limitations).lower()


def test_invalid_fallback_model_type_is_typed_before_provider_request(monkeypatch):
    from insurag.generation.providers.router import ProviderConfigurationError, provider_plan

    monkeypatch.setattr("insurag.generation.providers.router.load_dotenv", lambda: None)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-primary-test")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "gemini-image-model-image")
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    with pytest.raises(ProviderConfigurationError) as error:
        provider_plan()
    assert error.value.category == "unsupported_gemini_model_type"


def test_missing_gemini_key_is_typed_before_provider_request(monkeypatch):
    monkeypatch.setattr("insurag.generation.providers.router.load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    answer = generate_answer("What is it?", P)
    assert answer.status == "configuration_error"
    assert answer.error_code == "missing_gemini_api_key"


@pytest.mark.parametrize(
    ("status", "message", "category", "retryable", "failover"),
    [
        (400, "unsupported parameter", "invalid_request", False, False),
        (401, "invalid key", "invalid_credentials", False, False),
        (503, "temporary overload", "service_unavailable", True, True),
        (429, "daily quota exceeded", "quota_exhausted", False, True),
    ],
)
def test_gemini_error_classification(status, message, category, retryable, failover):
    error = type("FakeSDKError", (Exception,), {"code": status})(message)
    failure = classify_gemini_error(error)
    assert (failure.category, failure.retryable, failure.failover_eligible) == (
        category,
        retryable,
        failover,
    )


def test_gemini_adapter_normalizes_request_and_response(monkeypatch):
    calls = []
    type_module = types.ModuleType("google.genai.types")
    type_module.GenerateContentConfig = lambda **kwargs: SimpleNamespace(**kwargs)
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
                text=VERIFIED,
                model_version="gemini-real",
                candidates=[],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=4, candidates_token_count=2
                ),
            )

    adapter = GeminiAdapter("fake-key", client=SimpleNamespace(models=ModelAPI()))
    response = adapter.complete(
        messages=[
            {"role": "system", "content": "Rules"},
            {"role": "user", "content": "Data"},
        ],
        model="gemini-configured",
        temperature=0,
        response_format={
            "type": "json_schema",
            "schema": {"type": "object", "required": ["result"]},
        },
        timeout=30,
    )
    assert calls[0]["contents"] == "Data"
    assert calls[0]["config"].system_instruction == "Rules"
    assert calls[0]["config"].response_mime_type == "application/json"
    assert calls[0]["config"].response_json_schema == {
        "type": "object",
        "required": ["result"],
    }
    assert response.provider == "gemini" and response.model == "gemini-real"
    assert response.input_tokens == 4 and response.output_tokens == 2


def test_gemini_adapter_serializes_sdk_parsed_json_when_text_is_missing():
    payload = {"claims": [], "limitations": [], "abstain": True}
    client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(
                text=None,
                parsed=payload,
                model_version=kwargs["model"],
                candidates=[],
                usage_metadata=None,
            )
        )
    )
    response = GeminiAdapter("fake-key", client=client).complete(
        messages=[
            {"role": "system", "content": "Rules"},
            {"role": "user", "content": "Data"},
        ],
        model="gemini-configured",
        temperature=0,
        response_format={
            "type": "json_schema",
            "schema": {"type": "object"},
        },
        timeout=30,
    )
    assert json.loads(response.content) == payload


def test_retry_after_parser_accepts_seconds_and_http_date():
    assert retry_after_seconds({"Retry-After": "2.5"}) == 2.5
    now = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
    retry_at = datetime(2030, 1, 1, 12, 0, 5, tzinfo=UTC)
    assert retry_after_seconds({"Retry-After": format_datetime(retry_at)}, now=now) == 5


def test_retry_after_is_honored_but_capped_by_retry_policy():
    from insurag.generation.providers.router import (
        ProviderSlot,
        RetryPolicy,
        complete_with_retries,
    )

    adapter = FakeAdapter(transient(retry_after=90), "ok")
    delays = []
    response, retries = complete_with_retries(
        ProviderSlot("gemini", "gemini-test", adapter),
        messages=[],
        timeout=30,
        policy=RetryPolicy(retries=1, max_delay=8),
        sleeper=delays.append,
        random_fn=lambda: 0.5,
    )
    assert response.content == "ok" and retries == 1
    assert delays == [8]
    assert response.retry_wait_ms == 8000
