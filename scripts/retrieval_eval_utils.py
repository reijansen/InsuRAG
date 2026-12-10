"""Shared provenance and metric helpers for retrieval evaluation scripts."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from typing import Any


def question_set_sha256(dataset: dict[str, Any]) -> str:
    """Hash the canonical question payload so the exact evaluated set is identifiable."""
    payload = json.dumps(dataset.get("questions"), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def review_provenance(dataset: dict[str, Any], record: dict[str, Any] | None) -> dict[str, Any]:
    """Return verified review state, rejecting contradictory dataset/record metadata."""
    dataset_status = dataset.get("review_status")
    if dataset_status not in {"partially_reviewed", "independently_reviewed"}:
        raise ValueError(f"unsupported evaluation-set review_status: {dataset_status!r}")

    questions = dataset.get("questions")
    if not isinstance(questions, list):
        raise ValueError("evaluation set questions must be a list")
    counts = Counter(q.get("answerability") for q in questions if isinstance(q, dict))
    per_question = [q for q in questions if isinstance(q, dict)]
    if len(per_question) != len(questions):
        raise ValueError("evaluation set contains a non-object question")
    source_reviewer = dataset.get("source_reviewer", "Julia")
    independent_reviewer = dataset.get("independent_reviewer", "Jansen")
    is_new_review_schema = "source_reviewer" in dataset or "independent_reviewer" in dataset
    for question in per_question:
        expected_question_status = (
            "independently_reviewed"
            if is_new_review_schema and dataset_status == "independently_reviewed"
            else "draft_reviewed"
        )
        if (question.get("review_status") != expected_question_status
                or question.get("reviewer") != source_reviewer
                or (is_new_review_schema and question.get("independent_reviewer") != independent_reviewer)):
            raise ValueError(
                f"question {question.get('id')!r} does not retain the declared source-review status"
            )

    independently_validated = False
    if record is not None:
        if record.get("dataset_id") != dataset.get("dataset_id"):
            raise ValueError("review record dataset_id does not match the evaluation set")
        if record.get("corpus_freeze_id") != dataset.get("corpus_freeze_id"):
            raise ValueError("review record corpus_freeze_id does not match the evaluation set")
        entries = record.get("entries")
        if not isinstance(entries, list):
            raise ValueError("review record entries must be a list")
        dataset_ids = {q.get("id") for q in per_question}
        entry_ids = [e.get("question_id") for e in entries if isinstance(e, dict)]
        if len(entry_ids) != len(entries) or len(entry_ids) != len(set(entry_ids)) or set(entry_ids) != dataset_ids:
            raise ValueError("review record entries do not match evaluation question IDs")

        completed = record.get("independent_review_status") in {"completed", "complete"}
        if completed:
            if is_new_review_schema:
                record_source = record.get("source_reviewer")
                record_independent = record.get("independent_reviewer")
                valid_entries = all(
                    e.get("decision") == "retained"
                    and e.get("independent_review_outcome") == "accepted"
                    and e.get("reviewer") == source_reviewer
                    and e.get("independent_reviewer") == independent_reviewer
                    for e in entries
                )
            else:
                record_source = record.get("reviewer")
                record_independent = record.get("independent_reviewer")
                valid_entries = all(e.get("review_status") == "independently_reviewed" for e in entries)
            if (dataset_status != "independently_reviewed"
                    or record_independent != independent_reviewer
                    or record_source != source_reviewer
                    or not valid_entries):
                raise ValueError("completed independent review metadata is inconsistent")
            independently_validated = True
        else:
            if (
                record.get("independent_review_status") != "pending"
                or dataset_status != "partially_reviewed"
                or record.get("review_status") != "reviewed_pending_independent"
                or record.get("reviewer") != "Julia"
                or record.get("independent_reviewer") not in (None, "")
                or any(e.get("review_status") != "reviewed_pending_independent" for e in entries)
            ):
                raise ValueError("pending independent review metadata is inconsistent")

    return {
        "review_status": dataset_status,
        "independent_review_validated": independently_validated,
        "source_review": source_reviewer if per_question else None,
        "independent_reviewer": independent_reviewer if independently_validated else None,
        "question_counts": {key: counts.get(key, 0) for key in ("answerable", "ambiguous", "unanswerable")},
        "question_set_sha256": question_set_sha256(dataset),
    }


def binary_ndcg(relevant_items: set[Any], ranked_items: list[set[Any]], top_k: int) -> float | None:
    """nDCG@k with binary, one-time gain per required evidence key; None if no gold keys."""
    if not relevant_items:
        return None
    found: set[Any] = set()
    dcg = 0.0
    for rank, item_keys in enumerate(ranked_items[:top_k], start=1):
        newly_found = item_keys & relevant_items - found
        if newly_found:
            dcg += 1.0 / math.log2(rank + 1)
            found.update(newly_found)
    ideal_count = min(len(relevant_items), top_k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return dcg / idcg if idcg else 0.0


def metric_summary(reports: list[dict[str, Any]], top_k: int, *, labels: tuple[str, ...] = ("answerable", "ambiguous")) -> dict[str, dict[str, Any]]:
    """Macro-average answerable metrics with explicit eligible and total denominators."""
    scored = [r for r in reports if r["scored"]]
    result: dict[str, dict[str, Any]] = {}
    for label in (*labels, "overall"):
        items = scored if label == "overall" else [r for r in scored if r["answerability"] == label]
        result[label] = {
            "eligible_questions": len(items),
            "recall_at_k": sum(r["recall"] for r in items) / len(items) if items else None,
            "mrr": sum(r["reciprocal_rank"] for r in items) / len(items) if items else None,
            "ndcg_at_k": sum(r["ndcg"] for r in items) / len(items) if items else None,
        }
    result["denominators"] = {
        label: {
            "total_questions": sum(r["answerability"] == label for r in reports),
            "eligible_questions": result[label]["eligible_questions"] if label in result else 0,
        }
        for label in (*labels, "unanswerable")
    }
    result["denominators"]["overall"] = {
        "total_questions": len(reports), "eligible_questions": result["overall"]["eligible_questions"]
    }
    result["metric_definition"] = {
        "relevance_grades": "binary; each required evidence key has gain 1",
        "recall_at_k": "unique required evidence keys retrieved in top-k / all required evidence keys",
        "mrr": "reciprocal rank of first retrieved required evidence key; misses contribute 0",
        "ndcg_at_k": "binary gain 1 per ranked result recovering a new required evidence key; ideal ranking contains min(relevant,k) keys",
        "averaging": "macro-average per eligible question",
        "top_k": top_k,
    }
    return result
