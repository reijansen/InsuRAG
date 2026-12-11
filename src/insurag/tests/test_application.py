from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from insurag.application import (
    ApplicationConfig,
    ApplicationConfigurationError,
    QueryResult,
    QueryService,
    build_query_service,
    select_evidence_context,
)
from insurag.generation.answer import Answer, Citation, Claim, Passage
from insurag.generation.providers.base import ProviderResponse

ROOT = Path(__file__).resolve().parents[3]


def chunk(
    chunk_id: str,
    *,
    text: str = "The stated benefit limit is PHP 100,000.",
    page: int = 2,
) -> dict:
    return {
        "chunk_id": chunk_id,
        "source_id": "policy-source",
        "source_title": "Policy guide",
        "location": {"page_start": page, "page_end": page, "section": "Benefits"},
        "text": text,
        "source_type": "product_primer",
        "document_version": "2026 edition",
        "corpus_freeze_id": "frozen-test-corpus",
        "metadata": {
            "effective_date": "2026-01-01",
            "source_status": "current",
            "issuing_authority": "Insurer",
        },
    }


class FakeRetriever:
    def __init__(self, results: list[dict] | Exception):
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def search(self, question: str, *, top_k: int) -> list[dict]:
        self.calls.append((question, top_k))
        if isinstance(self.results, Exception):
            raise self.results
        return self.results[:top_k]


class FakeAdapter:
    def __init__(self, *responses: str):
        self.responses = deque(responses)
        self.calls = []

    def complete(self, **kwargs) -> ProviderResponse:
        self.calls.append(kwargs)
        return ProviderResponse(
            content=self.responses.popleft(),
            provider="gemini",
            model=kwargs["model"],
            latency_ms=2,
            input_tokens=10,
            output_tokens=5,
        )


def generated_answer(*claims: dict) -> str:
    return json.dumps(
        {
            "claims": list(claims),
            "limitations": [],
            "abstain": False,
            "evidence_sufficiency": "sufficient",
        }
    )


def verified(*results: dict, sufficiency: str = "sufficient") -> str:
    return json.dumps({"evidence_sufficiency": sufficiency, "results": list(results)})


def verification(
    claim_id: str, status: str, *, tag: str = "S1", classification: str = "direct"
) -> dict:
    citation_status = "supports" if status == "supported" else "does_not_support"
    return {
        "claim_id": claim_id,
        "support_status": status,
        "evidence_classification": classification,
        "temporal_status": "unknown",
        "citations": [{"tag": tag, "status": citation_status}],
    }


def setup_provider(monkeypatch, adapter: FakeAdapter) -> None:
    monkeypatch.setenv("GEMINI_MODEL", "fake-model")
    monkeypatch.setenv("INSURAG_PROVIDER_RETRIES", "0")
    monkeypatch.setenv("INSURAG_GENERATION_LOG", "0")
    monkeypatch.setattr(
        "insurag.generation.answer.provider_plan",
        lambda **_: [
            SimpleNamespace(name="gemini", model="fake-model", adapter=adapter)
        ],
    )


def service_for(
    records: list[dict],
    hits: list[dict] | Exception,
    *,
    context_budget: int = 18000,
    generator=None,
) -> QueryService:
    config = ApplicationConfig(
        retrieval_strategy="bm25",
        top_k=5,
        context_max_chars=context_budget,
        corpus_path=Path("chunks.jsonl"),
        freeze_path=Path("freeze.json"),
    )
    arguments = {"config": config, "retriever": FakeRetriever(hits), "chunks": records}
    if generator is not None:
        arguments["generator"] = generator
    return QueryService(**arguments)


def test_end_to_end_answer_retrieves_verifies_and_resolves_source_metadata(
    monkeypatch,
) -> None:
    record = chunk("benefit-p002-c001")
    adapter = FakeAdapter(
        generated_answer(
            {"text": "The stated benefit limit is PHP 100,000.", "citations": ["S1"]}
        ),
        verified(verification("claim_001", "supported")),
    )
    setup_provider(monkeypatch, adapter)
    service = service_for([record], [{**record, "rank": 1, "score": 0.91}])

    result = service.query("  What is the benefit limit?  ")

    assert result.status == "answered"
    assert result.question == "What is the benefit limit?"
    assert (
        result.answer is not None
        and result.answer.citation_validation_status == "valid"
    )
    assert result.answer.claims[0].verification_status == "verified"
    citation = result.answer.citations[0]
    assert (citation.passage_id, citation.source_id, citation.source_title) == (
        "benefit-p002-c001",
        "policy-source",
        "Policy guide",
    )
    assert citation.location == record["location"]
    assert citation.document_type == "product_primer"
    assert citation.document_version == "2026 edition"
    assert citation.effective_date == "2026-01-01"
    assert citation.corpus_freeze_id == "frozen-test-corpus"
    assert result.passage_ranks == {"benefit-p002-c001": 1}
    assert result.metadata["retrieval_strategy"] == "bm25"
    for timing in (
        "retrieval_ms",
        "context_selection_ms",
        "generation_and_verification_ms",
        "generation_request_ms",
        "verification_request_ms",
        "provider_retry_wait_ms",
    ):
        assert isinstance(result.metadata[timing], (int, float))
        assert result.metadata[timing] >= 0
    assert len(adapter.calls) == 2
    generation_input = json.loads(adapter.calls[0]["messages"][1]["content"])
    assert generation_input["question"] == "What is the benefit limit?"
    context = generation_input["evidence"]
    evidence_data = json.loads(
        context.split("\n", 1)[1].rsplit("\n</EVIDENCE_DATA>", 1)[0]
    )
    assert evidence_data[0]["passage_id"] == "benefit-p002-c001"


def test_query_result_includes_service_initialization_and_lookup_timings():
    record = chunk("benefit-p002-c001")
    service = service_for(
        [record],
        [],
        generator=lambda *_: Answer(
            text="I can't answer this from the documents I have.",
            claims=[],
            limitation_claims=[],
            citations=[],
            cited_tags=[],
            invalid_tags=[],
            limitations=[],
            abstained=True,
            status="abstained",
            model="fake",
            prompt_version="test",
            evidence_sufficiency="unavailable",
            citation_validation_status="valid",
        ),
    )
    service.initialization_metadata = {
        "query_service_initialization_ms": 12.0,
        "corpus_embedding_cache": "hit",
    }
    service.runtime_metadata = {
        "corpus_signature_ms": 2.0,
        "service_cache_lookup_ms": 3.0,
    }

    result = service.query("Not found?")

    assert result.metadata["query_service_initialization_ms"] == 12.0
    assert result.metadata["corpus_embedding_cache"] == "hit"
    assert result.metadata["corpus_signature_ms"] == 2.0
    assert result.metadata["service_cache_lookup_ms"] == 3.0


def test_empty_retrieval_abstains_without_provider_request(monkeypatch) -> None:
    adapter = FakeAdapter()
    setup_provider(monkeypatch, adapter)
    record = chunk("benefit-p002-c001")
    result = service_for([record], []).query("What is excluded?")

    assert result.status == "insufficient_evidence"
    assert result.answer is not None and result.answer.abstained
    assert adapter.calls == []


def test_partially_supported_claims_are_not_all_presented_as_facts(monkeypatch) -> None:
    record = chunk("benefit-p002-c001")
    adapter = FakeAdapter(
        generated_answer(
            {"text": "The stated benefit limit is PHP 100,000.", "citations": ["S1"]},
            {"text": "The benefit is paid within one day.", "citations": ["S1"]},
        ),
        verified(
            verification("claim_001", "supported"),
            verification("claim_002", "unsupported"),
        ),
    )
    setup_provider(monkeypatch, adapter)
    result = service_for([record], [{**record, "rank": 1}]).query(
        "What is the benefit?"
    )

    assert result.status == "partially_answered"
    assert result.answer is not None
    assert [claim.claim_id for claim in result.answer.claims] == ["claim_001"]
    assert "paid within one day" not in result.answer.text


def test_invalid_citation_is_not_returned_as_an_answer(monkeypatch) -> None:
    record = chunk("benefit-p002-c001")
    adapter = FakeAdapter(
        generated_answer(
            {"text": "The benefit limit is PHP 100,000.", "citations": ["S99"]}
        ),
    )
    setup_provider(monkeypatch, adapter)
    result = service_for([record], [{**record, "rank": 1}]).query("What is the limit?")

    assert result.status == "error"
    assert result.answer is not None and result.answer.status == "validation_error"
    assert result.answer.citations == []
    assert result.answer.abstained


def test_conflicting_and_temporal_answer_metadata_reaches_result(monkeypatch) -> None:
    first = chunk("benefit-p002-c001", text="Limit is PHP 100,000.", page=2)
    second = chunk("benefit-p003-c002", text="Limit is PHP 50,000.", page=3)
    answer = Answer(
        text="The passages state different limits. [S1, S2]\n\nGeneral information only.",
        claims=[],
        limitation_claims=[],
        citations=[],
        cited_tags=[],
        invalid_tags=[],
        limitations=[],
        abstained=False,
        status="answered",
        model="fake",
        prompt_version="v4",
        evidence_sufficiency="conflicting",
        citation_validation_status="valid",
    )
    result = service_for(
        [first, second],
        [{**first, "rank": 1}, {**second, "rank": 2}],
        generator=lambda *_: answer,
    ).query("What is the limit?")

    assert result.status == "conflicting_evidence"
    assert result.metadata["evidence_sufficiency"] == "conflicting"
    assert any("conflicting evidence" in warning for warning in result.warnings)
    assert result.passages[1].location["page_start"] == 3


def test_retrieval_failure_returns_safe_error_without_generation() -> None:
    called = False

    def generator(*_):
        nonlocal called
        called = True
        raise AssertionError("generation must not run")

    record = chunk("benefit-p002-c001")
    result = service_for(
        [record], RuntimeError("private provider/path detail"), generator=generator
    ).query("question")

    assert result.status == "error"
    assert (
        result.error_message
        and "private provider/path detail" not in result.error_message
    )
    assert not called


def test_context_budget_keeps_whole_ranked_passages_and_tracks_exclusions() -> None:
    first = Passage(
        chunk_id="first",
        source_id="s",
        source_title="Source",
        location={"page_start": 1},
        text="A short supported passage.",
    )
    second = Passage(
        chunk_id="second",
        source_id="s",
        source_title="Source",
        location={"page_start": 2},
        text="A much longer passage " * 100,
    )
    budget = (
        len(
            __import__(
                "insurag.generation.answer", fromlist=["build_context"]
            ).build_context([first])
        )
        + 10
    )

    selected, ranks, excluded = select_evidence_context(
        [first, second], {"first": 1, "second": 2}, budget
    )

    assert [passage.chunk_id for passage in selected] == ["first"]
    assert ranks == {"first": 1}
    assert excluded == [
        {"passage_id": "second", "reason": "context character budget exceeded"}
    ]


def test_invalid_retrieval_configuration_fails_before_building_retriever(
    monkeypatch,
) -> None:
    monkeypatch.setenv("INSURAG_RETRIEVAL_STRATEGY", "magic")
    with pytest.raises(
        ApplicationConfigurationError, match="must be bm25, dense, or hybrid"
    ):
        ApplicationConfig.from_env()


def test_missing_corpus_is_a_typed_setup_error(tmp_path) -> None:
    config = ApplicationConfig(
        retrieval_strategy="bm25",
        corpus_path=tmp_path / "missing.jsonl",
        freeze_path=tmp_path / "freeze.json",
    )
    with pytest.raises(
        ApplicationConfigurationError, match="frozen corpus could not be loaded"
    ):
        build_query_service(config)


def test_streamlit_chat_displays_answer_and_inspectable_citation() -> None:
    from streamlit.testing.v1 import AppTest

    passage = Passage(
        chunk_id="benefit-p002-c001",
        source_id="policy-source",
        source_title="Policy guide",
        location={"page_start": 2, "page_end": 2},
        text="The benefit limit is PHP 100,000.",
    )
    citation = Citation(
        tag="S1",
        passage_id=passage.chunk_id,
        source_id=passage.source_id,
        source_title=passage.source_title,
        location=passage.location,
    )
    answer = Answer(
        text="The benefit limit is PHP 100,000. [S1]\n\nGeneral information only.",
        claims=[
            Claim(
                claim_id="claim_001",
                text="The benefit limit is PHP 100,000.",
                citations=[citation],
                verification_status="verified",
            )
        ],
        citations=[citation],
        cited_tags=["S1"],
        invalid_tags=[],
        limitations=[],
        abstained=False,
        status="answered",
        model="fake-model",
        prompt_version="v4",
        evidence_sufficiency="sufficient",
        citation_validation_status="valid",
    )
    result = QueryResult(
        question="What is the benefit limit?",
        status="answered",
        answer=answer,
        passages=[passage],
        passage_ranks={passage.chunk_id: 1},
        metadata={
            "retrieval_strategy": "dense",
            "retrieved_count": 1,
            "included_count": 1,
            "latency_ms": 3,
            "failover_used": False,
        },
    )

    class StubService:
        def query(
            self, question: str, *, top_k: int | None = None, context: str | None = None
        ):
            assert question == "What is the benefit limit?"
            assert top_k is None
            assert context == ""
            return result

    app_file = str(ROOT / "app" / "streamlit_app.py")
    at = AppTest.from_file(app_file).run()
    assert not at.exception
    with patch("app.runtime.get_query_service", return_value=StubService()):
        at.chat_input[0].set_value("What is the benefit limit?").run()
    assert not at.exception
    rendered = " ".join(element.value for element in at.markdown)
    assert "The benefit limit is PHP 100,000" in rendered
    assert "Policy guide" in rendered


def test_optional_context_focuses_retrieval_without_rewriting_generation_question() -> (
    None
):
    record = chunk("benefit-p002-c001")
    generation_questions = []

    def abstaining_generator(question, _passages):
        generation_questions.append(question)
        return Answer(
            text="I can't answer this from the documents I have.",
            claims=[],
            limitation_claims=[],
            citations=[],
            cited_tags=[],
            invalid_tags=[],
            limitations=[],
            abstained=True,
            status="abstained",
            model="fake",
            prompt_version="v4",
            evidence_sufficiency="unavailable",
            citation_validation_status="valid",
        )

    service = service_for([record], [], generator=abstaining_generator)
    result = service.query("What is documented?", context="Focus on health benefits")

    assert service.retriever.calls == [
        ("What is documented? Focus on health benefits", 5)
    ]
    assert generation_questions == ["What is documented?"]
    assert result.question == "What is documented?"


def ui_answer(
    status: str,
    *,
    evidence_sufficiency: str = "unavailable",
    text: str = "A checked answer from the supplied passages.",
) -> Answer:
    return Answer(
        text=text,
        claims=[],
        limitation_claims=[],
        citations=[],
        cited_tags=[],
        invalid_tags=[],
        limitations=[],
        abstained=status in {
            "abstained",
            "validation_error",
            "provider_error",
            "provider_unavailable",
            "configuration_error",
        },
        status=status,
        model="fake-model",
        prompt_version="test",
        evidence_sufficiency=evidence_sufficiency,
        citation_validation_status="valid",
    )


@pytest.mark.parametrize(
    ("answer_status", "result_status", "sufficiency", "alert_text"),
    [
        (
            "partially_answered",
            "partially_answered",
            "partially_sufficient",
            "Only the portions supported",
        ),
        (
            "abstained",
            "insufficient_evidence",
            "unavailable",
            "materials do not establish",
        ),
        (
            "answered",
            "conflicting_evidence",
            "conflicting",
            "sources conflict",
        ),
        (
            "provider_unavailable",
            "error",
            "unavailable",
            "temporarily unavailable",
        ),
        (
            "validation_error",
            "error",
            "unavailable",
            "did not pass evidence or citation validation",
        ),
        (
            "configuration_error",
            "error",
            "unavailable",
            "not configured",
        ),
    ],
)
def test_streamlit_displays_pipeline_answer_states(
    answer_status: str,
    result_status: str,
    sufficiency: str,
    alert_text: str,
) -> None:
    from streamlit.testing.v1 import AppTest

    answer = ui_answer(answer_status, evidence_sufficiency=sufficiency)
    result = QueryResult(
        question="A test question?", status=result_status, answer=answer
    )

    class StubService:
        def query(self, question: str, *, top_k=None, context=None):
            return result

    app_file = str(ROOT / "app" / "streamlit_app.py")
    with patch("app.runtime.get_query_service", return_value=StubService()):
        at = AppTest.from_file(app_file).run()
        at.chat_input[0].set_value("A test question?").run()

    assert not at.exception
    rendered_alerts = " ".join(
        str(element.value)
        for collection in (at.info, at.warning, at.error)
        for element in collection
    )
    assert alert_text in rendered_alerts
    if answer_status in {"validation_error", "provider_unavailable", "configuration_error"}:
        assert not any("checked answer" in item.value for item in at.markdown)


def test_streamlit_retry_reuses_question_context_without_duplicate_turn() -> None:
    from streamlit.testing.v1 import AppTest

    unavailable = ui_answer("provider_unavailable")
    recovered = ui_answer("answered", evidence_sufficiency="sufficient")
    results = [
        QueryResult(
            question="Which terms are documented?",
            status="error",
            answer=unavailable,
        ),
        QueryResult(
            question="Which terms are documented?",
            status="answered",
            answer=recovered,
        ),
    ]
    calls: list[tuple[str, str | None]] = []

    class StubService:
        def query(self, question: str, *, top_k=None, context=None):
            calls.append((question, context))
            return results.pop(0)

    app_file = str(ROOT / "app" / "streamlit_app.py")
    with patch("app.runtime.get_query_service", return_value=StubService()):
        at = AppTest.from_file(app_file).run()
        at.text_area(key="chat_context").set_value("Focus on exclusions").run()
        at.chat_input[0].set_value("Which terms are documented?").run()
        assert not at.exception
        assistant_message = next(
            item
            for item in at.session_state["messages"]
            if item.get("role") == "assistant"
        )
        at.button(key=f"retry-{assistant_message['message_id']}").click().run()

    assert not at.exception
    assert calls == [
        ("Which terms are documented?", "Focus on exclusions"),
        ("Which terms are documented?", "Focus on exclusions"),
    ]
    messages = at.session_state["messages"]
    assert [item["role"] for item in messages] == ["user", "assistant"]
    assert messages[-1]["result"].status == "answered"
    assert any("checked answer" in item.value for item in at.markdown)


def test_streamlit_ignores_blank_question_without_query_or_provider_call() -> None:
    from streamlit.testing.v1 import AppTest

    calls = 0

    class StubService:
        def query(self, *_args, **_kwargs):
            nonlocal calls
            calls += 1
            raise AssertionError("blank input must not query")

    app_file = str(ROOT / "app" / "streamlit_app.py")
    with patch("app.runtime.get_query_service", return_value=StubService()):
        at = AppTest.from_file(app_file).run()
        at.chat_input[0].set_value("   ").run()

    assert not at.exception
    assert calls == 0
    assert at.session_state["messages"] == []


def test_runtime_secrets_include_plural_gemini_fallback_configuration() -> None:
    from app.runtime import SECRET_ENV_NAMES

    assert "GEMINI_FALLBACK_MODELS" in SECRET_ENV_NAMES
