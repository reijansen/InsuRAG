from __future__ import annotations

import pytest

from scripts.compare_hybrid_reranker import rerank_candidates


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
