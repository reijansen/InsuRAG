from __future__ import annotations

from scripts.validate_eval_set import (
    _resolve_chunk_reference,
    _validate_passage_reference,
)


def _chunks(*records: dict) -> dict[str, dict]:
    return {record["chunk_id"]: record for record in records}


def test_exact_current_chunk_id_is_valid() -> None:
    chunks = _chunks({"chunk_id": "current-1", "source_id": "policy", "location": {"page_start": 2, "page_end": 2}})
    errors: list[str] = []

    assert _resolve_chunk_reference("current-1", chunks, {}, errors, "questions[0]")
    assert errors == []


def test_legacy_id_is_valid_when_every_mapped_page_is_present() -> None:
    chunks = _chunks(
        {"chunk_id": "new-1", "source_id": "policy", "location": {"page_start": 2, "page_end": 3}},
        {"chunk_id": "new-2", "source_id": "policy", "location": {"page_start": 4, "page_end": 4}},
    )
    legacy = {"old-id": {"source_id": "policy", "location": {"page_start": 2, "page_end": 4}}}
    errors: list[str] = []

    assert _resolve_chunk_reference("old-id", chunks, legacy, errors, "questions[0]")
    assert errors == []


def test_legacy_mapping_fails_when_a_page_is_missing() -> None:
    chunks = _chunks({"chunk_id": "new-1", "source_id": "policy", "location": {"page_start": 2, "page_end": 2}})
    legacy = {"old-id": {"source_id": "policy", "location": {"page_start": 2, "page_end": 4}}}
    errors: list[str] = []

    assert not _resolve_chunk_reference("old-id", chunks, legacy, errors, "questions[4]")
    assert any("p.3, p.4" in error for error in errors)


def test_invalid_legacy_entry_is_reported() -> None:
    chunks = _chunks({"chunk_id": "new-1", "source_id": "policy", "location": {"page_start": 2, "page_end": 2}})
    legacy = {"old-id": {"source_id": "policy", "location": {"page_start": 0, "page_end": 2}}}
    errors: list[str] = []

    assert not _resolve_chunk_reference("old-id", chunks, legacy, errors, "questions[4]")
    assert any("invalid legacy mapping" in error for error in errors)


def test_review_passage_reference_checks_legacy_source_and_location() -> None:
    chunks = _chunks({"chunk_id": "new-1", "source_id": "policy", "location": {"page_start": 2, "page_end": 3}})
    legacy = {"old-id": {"source_id": "policy", "location": {"page_start": 2, "page_end": 3}}}
    ref = {"chunk_id": "old-id", "source_id": "policy", "location": {"page_start": 2, "page_end": 3}}
    errors: list[str] = []

    assert _validate_passage_reference(ref, chunks, legacy, errors, "review entries[0]")
    assert errors == []

    wrong_source = {**ref, "source_id": "other-policy"}
    assert not _validate_passage_reference(wrong_source, chunks, legacy, errors, "review entries[0]")
    assert any("source_id does not match legacy locator" in error for error in errors)

    wrong_location = {**ref, "location": {"page_start": 2, "page_end": 4}}
    assert not _validate_passage_reference(wrong_location, chunks, legacy, errors, "review entries[0]")
    assert any("location does not match legacy locator" in error for error in errors)


def test_review_passage_reference_checks_current_metadata_exactly() -> None:
    chunks = _chunks({"chunk_id": "current-1", "source_id": "policy", "location": {"page_start": 2, "page_end": 2, "section": "Benefits"}})
    legacy = {"current-1": {"source_id": "policy", "location": {"page_start": 2, "page_end": 2}}}
    errors: list[str] = []
    ref = {"chunk_id": "current-1", "source_id": "policy", "location": {"page_start": 2, "page_end": 2}}

    assert _validate_passage_reference(ref, chunks, legacy, errors, "review entries[0]")
    assert not _validate_passage_reference({**ref, "location": {"page_start": 3, "page_end": 3}}, chunks, legacy, errors, "review entries[0]")
    assert any("location does not match" in error for error in errors)
