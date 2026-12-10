from __future__ import annotations

import pytest

from scripts.compare_hybrid_reranker import rerank_candidates
from scripts.analyze_reranker_report import analyze_report
from scripts.benchmark_reranker_latency import distribution, stratified_sample


def test_reranker_uses_score_order_and_preserves_hybrid_order_for_ties() -> None:
    candidates = [
        {"chunk_id": "a", "rank": 1},
        {"chunk_id": "b", "rank": 2},
        {"chunk_id": "c", "rank": 3},
    ]
    ranked = rerank_candidates(candidates, [0.4, 0.9, 0.4], 3)
    assert [item["chunk_id"] for item in ranked] == ["b", "a", "c"]
    assert [item["reranker_rank"] for item in ranked] == [1, 2, 3]


def test_reranker_limits_output_to_final_top_k() -> None:
    candidates = [{"chunk_id": str(i), "rank": i + 1} for i in range(5)]
    ranked = rerank_candidates(candidates, [0.1, 0.2, 0.3, 0.4, 0.5], 2)
    assert [item["chunk_id"] for item in ranked] == ["4", "3"]


def test_reranker_rejects_score_count_mismatch() -> None:
    with pytest.raises(ValueError):
        rerank_candidates([{"chunk_id": "a", "rank": 1}], [], 1)


def test_analysis_separates_pool_misses_from_reranker_misses_and_scores_by_ndcg():
    report = {"dataset_id": "d", "questions": [
        {
            "question_id": "q1", "primary_slice": "legal", "answerability": "answerable",
            "candidate_pool_ids": ["c1", "c2"], "reranked_top_k": [{"chunk_id": "c2"}],
            "hybrid": {"ndcg": 0.5}, "hybrid_reranked": {"ndcg": 1.0},
        },
        {
            "question_id": "q2", "primary_slice": "legal", "answerability": "answerable",
            "candidate_pool_ids": ["c1"], "reranked_top_k": [{"chunk_id": "c1"}],
            "hybrid": {"ndcg": 0.5}, "hybrid_reranked": {"ndcg": 0.5},
        },
        {
            "question_id": "q3", "primary_slice": "unanswerable_partial", "answerability": "unanswerable",
            "candidate_pool_ids": [], "reranked_top_k": [],
            "hybrid": {"ndcg": None}, "hybrid_reranked": {"ndcg": None},
        },
    ]}
    questions = [
        {"id": "q1", "answerability": "answerable", "relevant_keys": {("chunk", "c2")}},
        {"id": "q2", "answerability": "answerable", "relevant_keys": {("chunk", "c2")}},
        {"id": "q3", "answerability": "unanswerable", "relevant_keys": set()},
    ]
    chunks = [
        {"chunk_id": "c1", "source_id": "s", "location": {"page_start": 1}},
        {"chunk_id": "c2", "source_id": "s", "location": {"page_start": 2}},
    ]

    result = analyze_report(report, questions, chunks)

    assert result["overall"]["improved"] == 1
    assert result["overall"]["unchanged"] == 1
    assert result["overall"]["degraded"] == 0
    assert result["overall"]["scored_questions"] == 2
    assert result["questions"][0]["candidate_pool_relevant_key_recall"] == 1.0
    assert result["questions"][0]["relevant_keys_in_pool_but_not_reranked_top5"] == []
    assert result["questions"][1]["relevant_keys_missing_from_pool"] == [("chunk", "c2")]
    assert result["questions"][2]["outcome_by_ndcg_at_5"] == "not_scored"


def test_latency_helpers_use_deterministic_slice_order_and_distribution():
    questions = [
        {"id": "a1", "primary_slice": "a"},
        {"id": "a2", "primary_slice": "a"},
        {"id": "b1", "primary_slice": "b"},
        {"id": "c1", "primary_slice": "c"},
    ]
    assert [item["id"] for item in stratified_sample(questions, 3)] == ["a1", "b1", "c1"]
    assert distribution([1.0, 2.0, 3.0])["median_seconds"] == 2.0
    assert distribution([])["runs"] == 0
