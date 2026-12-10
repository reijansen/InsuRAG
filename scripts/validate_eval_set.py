"""Validate the retrieval-evaluation annotations and optional human review record."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ANSWERABILITY = {"answerable", "ambiguous", "unanswerable"}
QUESTION_TYPES = {"FACT", "PROFILE", "CONFLICT", "FOLLOWUP", "ABSTAIN", "LAW", "PHILHEALTH"}
REQUIRED_FIELDS = {
    "id", "type", "question", "answerability", "expected_behavior",
    "supporting_chunk_ids", "evidence_locations", "review_status", "reviewer",
}
REVIEW_FIELDS = {
    "question", "answerability", "expected_behavior", "supporting_chunk_ids", "evidence_locations",
}
DEFAULT_LEGACY_LOCATION_MAP = ROOT / "data" / "processed" / "chunks" / "legacy_chunk_locations.json"


def _valid_page_range(location: Any) -> tuple[int, int] | None:
    if not isinstance(location, dict):
        return None
    start = location.get("page_start")
    end = location.get("page_end", start)
    if (not isinstance(start, int) or isinstance(start, bool) or start < 1
            or not isinstance(end, int) or isinstance(end, bool) or end < start):
        return None
    return start, end


def _resolve_chunk_reference(
    chunk_id: Any,
    chunks: dict[str, dict[str, Any]],
    legacy_locations: dict[str, Any],
    errors: list[str],
    where: str,
    *,
    source_id: Any = None,
    location: Any = None,
) -> bool:
    """Validate a current ID or prove a legacy ID by complete source-page coverage."""
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        errors.append(f"{where} has an invalid chunk_id: {chunk_id!r}")
        return False
    if chunk_id in chunks:
        chunk = chunks[chunk_id]
        if source_id is not None and source_id != chunk.get("source_id"):
            errors.append(f"{where} source_id does not match the current corpus record")
            return False
        if location is not None and location != chunk.get("location"):
            legacy = legacy_locations.get(chunk_id)
            legacy_location = legacy.get("location") if isinstance(legacy, dict) else None
            legacy_source = legacy.get("source_id") if isinstance(legacy, dict) else None
            if (location != legacy_location or legacy_source != chunk.get("source_id")
                    or source_id != legacy_source or _valid_page_range(legacy_location) is None):
                errors.append(f"{where} location does not match the current corpus record or legacy locator")
                return False
            start, end = _valid_page_range(legacy_location)  # type: ignore[misc]
            required_pages = set(range(start, end + 1))
            covered_pages: set[int] = set()
            for current in chunks.values():
                if current.get("source_id") != legacy_source:
                    continue
                current_range = _valid_page_range(current.get("location"))
                if current_range:
                    covered_pages.update(set(range(current_range[0], current_range[1] + 1)) & required_pages)
            if required_pages - covered_pages:
                missing = ", ".join(f"p.{page}" for page in sorted(required_pages - covered_pages))
                errors.append(f"{where} legacy locator pages are missing from current corpus: {legacy_source} {missing}")
                return False
        return True

    legacy = legacy_locations.get(chunk_id)
    if not isinstance(legacy, dict):
        errors.append(f"{where} references unknown chunk: {chunk_id!r} (no legacy mapping)")
        return False
    legacy_source = legacy.get("source_id")
    legacy_location = legacy.get("location")
    page_range = _valid_page_range(legacy_location)
    if not isinstance(legacy_source, str) or not legacy_source.strip() or page_range is None:
        errors.append(f"{where} has invalid legacy mapping for {chunk_id!r}: expected source_id and valid page range")
        return False
    if source_id is not None and source_id != legacy_source:
        errors.append(f"{where} source_id does not match legacy locator for {chunk_id!r}")
        return False
    if location is not None and location != legacy_location:
        errors.append(f"{where} location does not match legacy locator for {chunk_id!r}")
        return False

    required_pages = set(range(page_range[0], page_range[1] + 1))
    covered_pages: set[int] = set()
    for chunk in chunks.values():
        if chunk.get("source_id") != legacy_source:
            continue
        current_range = _valid_page_range(chunk.get("location"))
        if current_range:
            covered_pages.update(set(range(current_range[0], current_range[1] + 1)) & required_pages)
    missing = sorted(required_pages - covered_pages)
    if missing:
        pages = ", ".join(f"p.{page}" for page in missing)
        errors.append(f"{where} legacy chunk {chunk_id!r} maps to pages missing from current corpus: {legacy_source} {pages}")
        return False
    return True


def _validate_passage_reference(
    ref: dict[str, Any], chunks: dict[str, dict[str, Any]], legacy_locations: dict[str, Any],
    errors: list[str], where: str,
) -> bool:
    source_id = ref.get("source_id")
    if not isinstance(source_id, str) or not source_id.strip():
        errors.append(f"{where} is missing or has an invalid source_id")
        return False
    if "location" not in ref:
        errors.append(f"{where} is missing location")
        return False
    return _resolve_chunk_reference(
        ref.get("chunk_id"), chunks, legacy_locations, errors, where,
        source_id=source_id, location=ref["location"],
    )


def _read_json(path: Path, description: str, errors: list[str]) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"cannot read {description} {path}: {exc}")
        return None
    if not isinstance(value, dict):
        errors.append(f"{description} {path} must contain a JSON object")
        return None
    return value


def _same_projection(question: dict[str, Any], projection: Any) -> bool:
    return (
        isinstance(projection, dict)
        and REVIEW_FIELDS.issubset(projection)
        and all(question.get(field) == projection.get(field) for field in REVIEW_FIELDS)
    )


def _validate_review_record(
    record_path: Path,
    labels: dict[str, Any],
    questions: list[dict[str, Any]],
    chunks: dict[str, dict[str, Any]],
    legacy_locations: dict[str, Any],
    errors: list[str],
) -> bool:
    initial_error_count = len(errors)
    record = _read_json(record_path, "review record", errors)
    if record is None:
        return False

    if record.get("schema_version") != 1:
        errors.append("review record schema_version must be 1")
    if record.get("dataset_id") != labels.get("dataset_id"):
        errors.append("review record dataset_id does not match the evaluation set")
    if record.get("corpus_freeze_id") != labels.get("corpus_freeze_id"):
        errors.append("review record corpus_freeze_id does not match the evaluation set")
    if record.get("review_status") not in {"reviewed_pending_independent", "independently_reviewed"}:
        errors.append("review record must use reviewed_pending_independent or independently_reviewed")
    if record.get("reviewer") != "Julia":
        errors.append("review record reviewer must be Julia")
    if record.get("independent_review_status") not in {"pending", "completed"}:
        errors.append("independent_review_status must be pending or completed")
    if record.get("independent_review_status") == "completed":
        if record.get("independent_reviewer") != "Jansen":
            errors.append("independent_reviewer must be Jansen")
        if record.get("review_status") != "independently_reviewed" or labels.get("review_status") != "independently_reviewed":
            errors.append("completed independent review requires independently_reviewed status in both files")
    elif (record.get("review_status") != "reviewed_pending_independent"
          or labels.get("review_status") != "partially_reviewed"
          or record.get("independent_reviewer") not in (None, "")):
        errors.append("pending independent review requires reviewed_pending_independent/partially_reviewed statuses and no independent reviewer")
    if labels.get("review_status") not in {"partially_reviewed", "independently_reviewed"}:
        errors.append("evaluation set has an invalid review_status")

    entries = record.get("entries")
    if not isinstance(entries, list):
        errors.append("review record entries must be a list")
        return False

    annotation_by_id = {question.get("id"): question for question in questions}
    entry_by_id: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(entries):
        prefix = f"review entries[{index}]"
        if not isinstance(entry, dict):
            errors.append(f"{prefix} must be an object")
            continue
        question_id = entry.get("question_id")
        if not isinstance(question_id, str) or question_id not in annotation_by_id:
            errors.append(f"{prefix} has unknown question_id: {question_id!r}")
            continue
        if question_id in entry_by_id:
            errors.append(f"review record has duplicate question_id: {question_id}")
        entry_by_id[question_id] = entry
        if entry.get("reviewer") != "Julia":
            errors.append(f"{prefix} reviewer must be Julia")
        if entry.get("review_status") not in {"reviewed_pending_independent", "independently_reviewed"}:
            errors.append(f"{prefix} has an invalid review_status")
        expected_entry_status = (
            "independently_reviewed"
            if record.get("independent_review_status") == "completed"
            else "reviewed_pending_independent"
        )
        if entry.get("review_status") != expected_entry_status:
            errors.append(f"{prefix} review_status conflicts with the record's independent-review state")
        if entry.get("decision") not in {"retained", "revised"}:
            errors.append(f"{prefix} decision must be retained or revised")
        for field in ("rationale", "unresolved_uncertainty"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                errors.append(f"{prefix} must include a non-empty {field}")

        annotation = annotation_by_id[question_id]
        if annotation.get("review_status") != "draft_reviewed" or annotation.get("reviewer") != "Julia":
            errors.append(
                f"{prefix} has no matching Julia source-review state in the evaluation set"
            )
        if not _same_projection(annotation, entry.get("revised")):
            errors.append(f"{prefix} revised values do not match the current annotation")
        prior = entry.get("prior")
        if not isinstance(prior, dict) or not REVIEW_FIELDS.issubset(prior):
            errors.append(f"{prefix} prior snapshot must include {sorted(REVIEW_FIELDS)}")
        elif entry.get("decision") == "retained" and any(
            prior.get(field) != annotation.get(field) for field in REVIEW_FIELDS
        ):
            errors.append(f"{prefix} is marked retained but prior values differ from current annotation")

        refs = entry.get("source_passages_inspected")
        if not isinstance(refs, list) or not refs:
            errors.append(f"{prefix} must list inspected source passages or chunks")
            refs = []
        ref_ids: set[str] = set()
        required_ids: set[str] = set()
        for ref_index, ref in enumerate(refs):
            ref_prefix = f"{prefix} source_passages_inspected[{ref_index}]"
            if not isinstance(ref, dict):
                errors.append(f"{ref_prefix} must be an object")
                continue
            chunk_id = ref.get("chunk_id")
            if not _validate_passage_reference(ref, chunks, legacy_locations, errors, ref_prefix):
                continue
            ref_ids.add(chunk_id)
            role = ref.get("role")
            if role not in {"required", "corroborating_or_context_only", "related_but_insufficient"}:
                errors.append(f"{ref_prefix} has invalid role: {role!r}")
            if role == "required":
                required_ids.add(chunk_id)
        annotated_ids = annotation.get("supporting_chunk_ids", [])
        if not isinstance(annotated_ids, list):
            annotated_ids = []
        if set(annotated_ids) != required_ids:
            errors.append(f"{prefix} required passage roles do not match supporting_chunk_ids")
        if not set(annotated_ids).issubset(ref_ids):
            errors.append(f"{prefix} supporting chunks must be among inspected source passages")

        files = entry.get("source_files_inspected")
        if not isinstance(files, list) or not files:
            errors.append(f"{prefix} must list source files inspected")
            files = []
        for file_index, source_file in enumerate(files):
            file_prefix = f"{prefix} source_files_inspected[{file_index}]"
            if not isinstance(source_file, dict) or not isinstance(source_file.get("path"), str):
                errors.append(f"{file_prefix} must include a path")
                continue
            paths = [source_file["path"], *source_file.get("additional_paths", [])]
            for source_path in paths:
                if not (ROOT / source_path).is_file():
                    errors.append(f"{file_prefix} source file does not exist: {source_path}")

    missing_entries = set(annotation_by_id) - set(entry_by_id)
    if missing_entries:
        errors.append(f"review record is missing question entries: {sorted(missing_entries)}")
    return len(errors) == initial_error_count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=ROOT / "data" / "annotations" / "eval_set.json")
    parser.add_argument("--chunks", type=Path, default=ROOT / "data" / "processed" / "chunks" / "corpus_chunks.jsonl")
    parser.add_argument("--freeze", type=Path, default=ROOT / "data" / "corpus_freeze.json")
    parser.add_argument("--legacy-location-map", type=Path, default=DEFAULT_LEGACY_LOCATION_MAP)
    parser.add_argument("--review-record", type=Path, help="optional Jansen review record JSON to validate")
    args = parser.parse_args(argv)

    errors: list[str] = []
    labels = _read_json(args.labels, "evaluation set", errors)
    freeze = _read_json(args.freeze, "corpus freeze", errors)
    chunks: dict[str, dict[str, Any]] = {}
    try:
        for line_number, line in enumerate(args.chunks.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{args.chunks}: line {line_number}: invalid JSON: {exc.msg}")
                continue
            if not isinstance(chunk, dict) or not isinstance(chunk.get("chunk_id"), str):
                errors.append(f"{args.chunks}: line {line_number}: chunk must contain a string chunk_id")
                continue
            if chunk["chunk_id"] in chunks:
                errors.append(f"{args.chunks}: duplicate chunk_id {chunk['chunk_id']!r}")
            chunks[chunk["chunk_id"]] = chunk
    except OSError as exc:
        errors.append(f"cannot read chunk corpus {args.chunks}: {exc}")

    if labels is None or freeze is None:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    legacy_document = _read_json(args.legacy_location_map, "legacy chunk-location map", errors)
    legacy_locations = legacy_document.get("chunk_locations") if legacy_document else {}
    if not isinstance(legacy_locations, dict):
        errors.append("legacy chunk-location map must contain a chunk_locations object")
        legacy_locations = {}
    if labels.get("corpus_freeze_id") != freeze.get("freeze_id"):
        errors.append("corpus_freeze_id does not match data/corpus_freeze.json")

    questions = labels.get("questions")
    if not isinstance(questions, list):
        errors.append("questions must be a list")
        questions = []

    seen_ids: set[str] = set()
    for index, question in enumerate(questions):
        prefix = f"questions[{index}]"
        if not isinstance(question, dict):
            errors.append(f"{prefix} must be an object")
            continue
        missing = REQUIRED_FIELDS - set(question)
        if missing:
            errors.append(f"{prefix} missing fields: {sorted(missing)}")
        question_id = question.get("id")
        if question_id in seen_ids:
            errors.append(f"duplicate question id: {question_id}")
        if isinstance(question_id, str):
            seen_ids.add(question_id)
        if question.get("type") not in QUESTION_TYPES:
            errors.append(f"{prefix} has unknown type: {question.get('type')}")
        if question.get("answerability") not in ANSWERABILITY:
            errors.append(f"{prefix} has unknown answerability: {question.get('answerability')}")
        if not isinstance(question.get("supporting_chunk_ids"), list):
            errors.append(f"{prefix} supporting_chunk_ids must be a list")
        else:
            if len(question["supporting_chunk_ids"]) != len(set(question["supporting_chunk_ids"])):
                errors.append(f"{prefix} supporting_chunk_ids contains duplicates")
            for chunk_id in question["supporting_chunk_ids"]:
                _resolve_chunk_reference(chunk_id, chunks, legacy_locations, errors, prefix)
        review_status = question.get("review_status")
        reviewer = question.get("reviewer")
        if review_status == "draft_reviewed":
            if reviewer != "Julia":
                errors.append(f"{prefix} draft_reviewed questions must be reviewed by Julia")
        elif review_status == "draft_unreviewed":
            if reviewer is not None:
                errors.append(f"{prefix} draft_unreviewed questions must have a null reviewer")
        else:
            errors.append(f"{prefix} has unknown review_status: {review_status!r}")

    review_validated = False
    if args.review_record and labels is not None:
        review_validated = _validate_review_record(
            args.review_record, labels, questions, chunks, legacy_locations, errors
        )

    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1

    counts = {value: 0 for value in ANSWERABILITY}
    for question in questions:
        counts[question["answerability"]] += 1
    print(f"validated {len(questions)} evaluation questions")
    print("answerability:", ", ".join(f"{key}={value}" for key, value in counts.items()))
    print(f"dataset: {labels.get('dataset_id')} | freeze: {labels.get('corpus_freeze_id')} | "
          f"review status: {labels.get('review_status')}")
    print("question counts: " + ", ".join(f"{key}={counts[key]}" for key in sorted(counts)))
    print(f"Julia source review present: {all(q.get('review_status') == 'draft_reviewed' and q.get('reviewer') == 'Julia' for q in questions if isinstance(q, dict))}")
    print(f"Jansen independent review validated: {review_validated}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
