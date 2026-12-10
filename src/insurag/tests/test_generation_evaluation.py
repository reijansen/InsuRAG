import json
import sys

import pytest

from scripts.evaluate_generation import score_reviews
from scripts.evaluate_generation import answer_review_status, case_chunks, load_inputs, make_passage, run
from insurag.generation.answer import generate_answer
from insurag.generation.providers.base import ProviderResponse


class _EvaluationFakeAdapter:
    def __init__(self, *contents):
        self.contents = iter(contents)
        self.calls = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        return ProviderResponse(
            content=next(self.contents),
            provider="gemini",
            model=kwargs["model"],
            latency_ms=1,
        )


def _generated_payload(claims, limitations=None, sufficiency="sufficient"):
    return json.dumps({
        "claims": claims,
        "limitations": limitations or [],
        "abstain": False,
        "evidence_sufficiency": sufficiency,
    })


def _verification_payload(claims, *, sufficiency="sufficient", classification="direct"):
    results = []
    for index, claim_data in enumerate(claims, start=1):
        tags = claim_data["citations"]
        results.append({
            "claim_id": f"claim_{index:03d}",
            "support_status": "supported",
            "evidence_classification": classification,
            "temporal_status": "unknown",
            "citations": [
                {"tag": tag, "status": "conflicts" if classification == "conflicting" else "supports"}
                for tag in tags
            ],
        })
    return json.dumps({"results": results, "evidence_sufficiency": sufficiency})


def _evaluation_passages(case_id):
    dataset, chunks, legacy = load_inputs()
    case = next(case for case in dataset["cases"] if case["id"] == case_id)
    rows = case_chunks(case, chunks, legacy)
    return case, [make_passage(row) for row in rows]


def test_generation_evaluation_scores_only_explicit_human_judgments():
    metrics = score_reviews(
        [
            {
                "review": {
                    "answer_correct": True,
                    "abstention_correct": True,
                    "conflict_detection_correct": False,
                    "temporal_accuracy": True,
                    "claim_reviews": [
                        {"claim_id": "claim_001", "supported": True, "citation_complete": True},
                        {"claim_id": "claim_002", "supported": False, "citation_complete": False},
                    ],
                    "citation_reviews": [
                        {"tag": "S1", "supports_claim": True},
                        {"tag": "S2", "supports_claim": False},
                    ],
                }
            },
            {"review": {"answer_correct": None, "claim_reviews": [], "citation_reviews": []}},
        ]
    )
    assert metrics["answer_correctness"] == 1.0
    assert metrics["claim_support_rate"] == 0.5
    assert metrics["unsupported_claim_rate"] == 0.5
    assert metrics["citation_precision"] == 0.5
    assert metrics["citation_completeness"] == 0.5
    assert metrics["abstention_accuracy"] == 1.0
    assert metrics["conflict_detection"] == 0.0
    assert metrics["temporal_accuracy"] == 1.0
    assert metrics["review_counts"]["claims"] == 2


def test_failed_provider_or_validation_runs_are_excluded_from_answer_metrics():
    reviewed = {
        "answer_correct": True,
        "abstention_correct": True,
        "conflict_detection_correct": True,
        "temporal_accuracy": True,
        "claim_reviews": [{"supported": True, "citation_complete": True}],
        "citation_reviews": [{"supports_claim": True}],
    }
    metrics = score_reviews(
        [
            {"answer": {"status": "provider_unavailable"}, "review": reviewed},
            {"answer": {"status": "validation_error"}, "review": reviewed},
            {"answer": {"status": "answered"}, "review": {"answer_correct": False}},
        ]
    )
    assert metrics["answer_correctness"] == 0.0
    assert metrics["review_counts"]["answers"] == 1
    assert metrics["review_counts"]["claims"] == 0
    assert metrics["review_counts"]["citations"] == 0


@pytest.mark.parametrize(
    "states,expected",
    [
        (["pending", "pending"], "pending"),
        (["reviewed", "pending"], "in_progress"),
        (["reviewed", "reviewed"], "reviewed"),
        (["independently_reviewed", "independently_reviewed"], "independently_reviewed"),
    ],
)
def test_answer_review_status_is_separate_from_rubric_review(states, expected):
    cases = [{"answer_review_status": state} for state in states]
    assert answer_review_status(cases) == expected


def test_legacy_review_status_does_not_leak_into_new_answer_status():
    assert answer_review_status([{"manual_review_status": "pending"}]) == "pending"


def test_answer_quality_rubrics_are_traceable_and_independently_reviewed():
    dataset, chunks, legacy = load_inputs()
    assert dataset["review_status"] == "independently_reviewed"
    assert dataset["rubric_review"] == {
        "decision": "accepted_unchanged",
        "reviewer": "Jansen",
        "review_date": "2026-12-11",
        "independent_decision": "accepted_unchanged",
        "independent_reviewer": "Julia",
        "independent_review_date": "2026-12-11",
    }
    assert dataset["cases"]
    for case in dataset["cases"]:
        assert case["required_factual_points"], case["id"]
        assert case["claims_not_to_make"], case["id"]
        assert "expected_behavior" in case
        assert isinstance(case["expected_abstention"], bool)
        assert case["rubric_review_status"] == "independently_reviewed"
        assert case["answer_review_status"] == "pending"
        assert case["answer_review"]["answer_correct"] is None
        current = {row["chunk_id"]: row for row in case_chunks(case, chunks, legacy)}
        targets = case["expected_citation_targets"]
        assert all(target["chunk_id"] in current for target in targets), case["id"]
        for target in targets:
            actual = current[target["chunk_id"]]
            assert target["source_id"] == actual["source_id"]
            assert target["location"] == actual["location"]


def test_q12_conflict_case_cites_both_supplied_conversion_passages(monkeypatch, tmp_path):
    case, passages = _evaluation_passages("Q12")
    tags_by_chunk = {passage.chunk_id: f"S{index}" for index, passage in enumerate(passages, 1)}
    product_note = next(p for p in passages if p.chunk_id == "iprotect_primer-p002-c001")
    policy_provision = next(p for p in passages if "8. CONVERSION" in p.text)
    cited_ids = [product_note.chunk_id, policy_provision.chunk_id]
    cited_tags = [tags_by_chunk[chunk_id] for chunk_id in cited_ids]
    claims = [{
        "text": (
            "The product note says iProtect is only convertible to Wealth Assure Plus, while "
            "the policy provision describes conversion to any available VUL or permanent "
            "participating plan, subject to eligibility requirements and conditions; the "
            "supplied passages do not resolve which applies."
        ),
        "citations": cited_tags,
    }]
    adapter = _EvaluationFakeAdapter(
        _generated_payload(claims, sufficiency="conflicting"),
        _verification_payload(claims, sufficiency="conflicting", classification="conflicting"),
    )
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "")
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)
    monkeypatch.setenv("INSURAG_GENERATION_LOG", "0")

    answer = generate_answer(
        case["question"],
        passages,
        provider_adapters={"gemini:gemini-test": adapter},
        sleeper=lambda _: None,
        random_fn=lambda: 0.5,
    )

    assert answer.status == "answered"
    assert answer.claims[0].evidence_classification == "conflicting"
    assert "do not resolve which applies" in answer.text
    assert {citation.passage_id for citation in answer.citations} == set(cited_ids)
    assert {citation.source_id for citation in answer.citations} == {"iprotect_primer"}
    assert {citation.location["page_start"] for citation in answer.citations} == {2, 9}
    assert len(adapter.calls) == 2


def test_q19_provides_general_underwriting_facts_without_deciding_asthma_coverage(
    monkeypatch,
):
    case, passages = _evaluation_passages("Q19")
    tags_by_chunk = {passage.chunk_id: f"S{index}" for index, passage in enumerate(passages, 1)}
    targets = [target["chunk_id"] for target in case["expected_citation_targets"]]
    underwriting_tag, preexisting_tag, exclusions_tag = [tags_by_chunk[item] for item in targets]
    claims = [
        {
            "text": "Global Care applications are subject to full underwriting and acceptance is risk-based.",
            "citations": [underwriting_tag],
        },
        {
            "text": "The primer identifies current health and pre-existing conditions among the underwriting risk factors.",
            "citations": [underwriting_tag],
        },
        {
            "text": "For a pre-existing condition, the company may impose special terms or exclusions, increase the premium, or decline the application.",
            "citations": [preexisting_tag],
        },
        {
            "text": "The supplied passages do not determine whether this person's asthma would be covered or what underwriting decision would be made.",
            "citations": [underwriting_tag, preexisting_tag, exclusions_tag],
        },
    ]
    adapter = _EvaluationFakeAdapter(
        _generated_payload(claims, sufficiency="partially_sufficient"),
        _verification_payload(claims, sufficiency="partially_sufficient"),
    )
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "")
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)
    monkeypatch.setenv("INSURAG_GENERATION_LOG", "0")

    answer = generate_answer(
        case["question"],
        passages,
        provider_adapters={"gemini:gemini-test": adapter},
        sleeper=lambda _: None,
        random_fn=lambda: 0.5,
    )

    assert answer.status == "partially_answered"
    assert "full underwriting" in answer.text
    assert "increase the premium" in answer.text
    assert "do not determine whether this person's asthma" in answer.text
    assert "will cover" not in answer.text.lower()
    assert set(answer.cited_tags) == {underwriting_tag, preexisting_tag, exclusions_tag}
    assert len(adapter.calls) == 2


def test_case_filter_dry_run_selects_only_requested_cases(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["evaluate_generation.py", "--case", "Q12,Q19"])
    assert run() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["selected_case_ids"] == ["Q12", "Q19"]
    assert output["case_count"] == 2
    assert output["provider_calls"] == 0


def test_q26_run_abstains_without_calling_provider(monkeypatch, tmp_path):
    import insurag.generation.answer as answer_module

    monkeypatch.setattr(
        answer_module,
        "provider_plan",
        lambda **_: pytest.fail("provider must not be called when no passages are supplied"),
    )
    monkeypatch.setenv("INSURAG_GENERATION_LOG", "0")
    output_path = tmp_path / "generation-q26.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_generation.py",
            "--run",
            "--case",
            "Q26",
            "--output",
            str(output_path),
        ],
    )
    assert run() == 0
    artifact = json.loads(output_path.read_text(encoding="utf-8"))
    item = artifact["cases"][0]
    assert artifact["selected_case_ids"] == ["Q26"]
    assert item["answer"]["status"] == "abstained"
    assert "does not establish that the information does not exist" in item["answer"]["text"]
    assert item["answer"]["generation_provider"] is None
    assert item["answer"]["generation_model"] is None
    assert item["answer"]["provider_call_count"] == 0
    assert artifact["provider_calls"] == 0
