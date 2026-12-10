"""Validate the draft v2 retrieval evaluation set without changing reviewed data."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/annotations/eval_set_v2_draft.json"
CORPUS = ROOT / "data/processed/chunks/corpus_chunks.jsonl"
REVIEW_RECORD = ROOT / "data/annotations/eval_set_v2_review_record.json"
TARGETS = {
    "product_primer": 32, "faqs": 12, "philhealth_case_rates": 16,
    "regulatory_law": 10, "persona_eligibility": 15,
    "unanswerable_partial": 15,
}


def _load_chunks(path: Path = CORPUS) -> dict[str, dict[str, Any]]:
    return {item["chunk_id"]: item for item in (
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    )}


def validate(dataset: dict[str, Any], chunks: dict[str, dict[str, Any]],
             review: dict[str, Any] | None = None) -> list[str]:
    errors: list[str] = []
    reviewed = dataset.get("review_status") == "independently_reviewed"
    questions = dataset.get("questions")
    if not isinstance(questions, list):
        return ["questions must be a list"]
    if dataset.get("question_count") != len(questions) or len(questions) != 100:
        errors.append(f"expected 100 questions, found {len(questions)}")
    ids = [q.get("id") for q in questions]
    if len(ids) != len(set(ids)):
        errors.append("question IDs must be unique")
    counts = Counter(q.get("primary_slice") for q in questions)
    if dict(counts) != TARGETS:
        errors.append(f"slice allocation mismatch: {dict(counts)}")
    for qi, q in enumerate(questions):
        label = f"questions[{qi}] ({q.get('id')})"
        if reviewed:
            if q.get("review_status") != "independently_reviewed" or not q.get("reviewer") or not q.get("independent_reviewer"):
                errors.append(f"{label}: completed source and independent review metadata is missing")
        elif q.get("review_status") != "draft_unreviewed" or q.get("reviewer") is not None:
            errors.append(f"{label}: draft candidate has inconsistent review metadata")
        if q.get("answerability") not in {"answerable", "ambiguous", "unanswerable"}:
            errors.append(f"{label}: invalid answerability")
        if q.get("evidence_status") not in {"sufficient", "partially_sufficient", "insufficient", "unavailable"}:
            errors.append(f"{label}: invalid evidence_status")
        refs = q.get("evidence_references", [])
        ref_ids = [ref.get("chunk_id") for ref in refs]
        if len(ref_ids) != len(set(ref_ids)):
            errors.append(f"{label}: duplicate evidence references")
        for ri, ref in enumerate(refs):
            cid = ref.get("chunk_id")
            chunk = chunks.get(cid)
            if chunk is None:
                errors.append(f"{label}.evidence_references[{ri}]: unknown current chunk {cid!r}")
                continue
            for key in ("source_id", "location"):
                if ref.get(key) != chunk.get(key):
                    errors.append(f"{label}.evidence_references[{ri}]: {key} does not match current chunk {cid!r}")
        expected_support = [r.get("chunk_id") for r in refs if r.get("role") == "required"]
        if q.get("supporting_chunk_ids") != expected_support:
            errors.append(f"{label}: supporting IDs disagree with required evidence references")
        context_ids = [r.get("chunk_id") for r in refs if r.get("role") != "required"]
        if q.get("context_chunk_ids") != context_ids:
            errors.append(f"{label}: context IDs disagree with evidence references")
        if q.get("evidence_status") == "sufficient" and not expected_support:
            errors.append(f"{label}: sufficient evidence requires at least one supporting passage")
    if review is not None:
        if review.get("dataset_id") != dataset.get("dataset_id"):
            errors.append("review record dataset_id does not match candidate dataset")
        if reviewed:
            entries = review.get("entries")
            if (review.get("source_review_status") != "complete"
                    or review.get("independent_review_status") != "complete"
                    or not isinstance(entries, list) or len(entries) != len(questions)):
                errors.append("completed dataset must have complete source and independent review entries for every question")
            elif ({entry.get("question_id") for entry in entries if isinstance(entry, dict)} != set(ids)
                    or any(not isinstance(entry, dict)
                           or entry.get("decision") != "retained"
                           or entry.get("independent_review_outcome") != "accepted"
                           or entry.get("reviewer") != review.get("source_reviewer")
                           or entry.get("independent_reviewer") != review.get("independent_reviewer")
                           for entry in entries)):
                errors.append("review entries must contain accepted source and independent decisions for every question")
        elif review.get("source_review_status") != "pending" or review.get("independent_review_status") != "pending":
            errors.append("review record status does not match unreviewed candidate dataset")
    return errors


def require_reviewed(dataset: dict[str, Any], review: dict[str, Any]) -> None:
    """Raise before benchmark execution unless both reviews cover every item."""
    count = len(dataset.get("questions", []))
    entries = review.get("entries", [])
    if (dataset.get("review_status") != "independently_reviewed"
            or dataset.get("independent_review_status") != "independently_reviewed"
            or review.get("source_review_status") != "complete"
            or review.get("independent_review_status") != "complete"
            or not isinstance(entries, list) or len(entries) != count):
        raise ValueError("benchmark blocked: source and independent review must be complete for every question")
    if (not review.get("source_reviewer") or not review.get("independent_reviewer")
            or {entry.get("question_id") for entry in entries} != {q.get("id") for q in dataset.get("questions", [])}
            or any(entry.get("decision") != "retained" or entry.get("independent_review_outcome") != "accepted"
                   or entry.get("reviewer") != review.get("source_reviewer")
                   or entry.get("independent_reviewer") != review.get("independent_reviewer")
                   for entry in entries)):
        raise ValueError("benchmark blocked: every question needs an accepted source and independent review decision")


def main() -> int:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    review = json.loads(REVIEW_RECORD.read_text(encoding="utf-8")) if REVIEW_RECORD.exists() else None
    errors = validate(dataset, _load_chunks(), review)
    if errors:
        print("validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    if dataset.get("review_status") == "independently_reviewed":
        print(f"validated {len(dataset['questions'])} independently reviewed questions")
        print("source and independent reviews: complete")
    else:
        print(f"validated {len(dataset['questions'])} draft candidate questions")
        print("source review: pending; independent review: pending; benchmark execution: gated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
