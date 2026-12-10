import pytest

from scripts.evaluate_generation import score_reviews
from scripts.evaluate_generation import case_chunks, load_inputs
from scripts.evaluate_generation import answer_review_status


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
