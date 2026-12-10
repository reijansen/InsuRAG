from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.evaluate_profile_screening import evaluate
from scripts.prepare_eval_v2_draft import build_dataset
from scripts.prepare_profile_screening_eval_draft import build as build_profile_dataset
from scripts.validate_eval_set_v2 import _load_chunks, require_reviewed, validate
from scripts.retrieval_eval_utils import review_provenance

ROOT = Path(__file__).resolve().parents[1]


def test_v2_candidate_set_has_planned_counts_and_exact_current_references() -> None:
    dataset = build_dataset()
    assert validate(dataset, _load_chunks()) == []
    assert dataset["question_count"] == 100
    assert dataset["primary_slice_counts"] == dataset["primary_slice_targets"]
    assert all("expected_behavior" in question for question in dataset["questions"])


def test_v2_candidate_rejects_wrong_source_or_location() -> None:
    dataset = build_dataset()
    dataset["questions"][0]["evidence_references"][0]["source_id"] = "fabricated"
    errors = validate(dataset, _load_chunks())
    assert any("source_id does not match" in error for error in errors)


def test_v2_benchmark_gate_rejects_pending_review() -> None:
    dataset = build_dataset()
    review = json.loads((ROOT / "data/annotations/eval_set_v2_review_record.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="benchmark blocked"):
        require_reviewed(dataset, review)


def test_completed_v2_review_provenance_accepts_jansen_and_julia() -> None:
    dataset = json.loads((ROOT / "data/annotations/eval_set_v2_draft.json").read_text(encoding="utf-8"))
    review = json.loads((ROOT / "data/annotations/eval_set_v2_review_record.json").read_text(encoding="utf-8"))
    result = review_provenance(dataset, review)
    assert result["independent_review_validated"] is True
    assert result["source_review"] == "Jansen"
    assert result["independent_reviewer"] == "Julia"


def test_profile_dataset_retains_unreviewed_source_labels_and_boundary_pairs() -> None:
    dataset = build_profile_dataset()
    assert dataset["case_count"] == 52
    source = [case for case in dataset["cases"] if case["case_origin"] == "existing persona candidate"]
    synthetic = [case for case in dataset["cases"] if case["case_origin"] == "synthetic structured rule boundary"]
    assert len(source) == 40
    assert all(case["source_review_status"] == "independently_reviewed" for case in source)
    assert all(case["review_status"] == "draft_unreviewed" for case in source)
    assert len(synthetic) == 12
    assert dataset["metrics"] is None


def test_profile_evaluation_refuses_unreviewed_draft() -> None:
    dataset = build_profile_dataset()
    review = json.loads((ROOT / "data/annotations/profile_screening_eval_v1_review_record.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="evaluation blocked"):
        evaluate(dataset, review)
