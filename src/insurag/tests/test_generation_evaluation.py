from scripts.evaluate_generation import score_reviews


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
