"""Prepare or run the separate answer-generation review set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from insurag.generation.answer import Passage, generate_answer  # noqa: E402


DATASET = ROOT / "data/annotations/generation_eval_set.json"
CHUNKS = ROOT / "data/processed/chunks/corpus_chunks.jsonl"
MANIFEST = ROOT / "data/processed/chunks/chunking_manifest.json"
LEGACY_LOCATIONS = ROOT / "data/processed/chunks/legacy_chunk_locations.json"


def load_inputs() -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if dataset.get("corpus_freeze_id") != manifest.get("corpus_freeze_id"):
        raise ValueError("Generation evaluation and chunk corpus freeze IDs differ.")
    chunks: dict[str, dict[str, Any]] = {}
    with CHUNKS.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                chunks[row["chunk_id"]] = row
    legacy = json.loads(LEGACY_LOCATIONS.read_text(encoding="utf-8"))
    return dataset, chunks, legacy.get("chunk_locations", {})


def case_chunks(
    case: dict[str, Any], chunks: dict[str, dict[str, Any]], legacy: dict[str, Any]
) -> list[dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for chunk_id in case["supporting_chunk_ids"]:
        if chunk_id in chunks:
            selected[chunk_id] = chunks[chunk_id]
            continue
        locator = legacy.get(chunk_id)
        if not isinstance(locator, dict):
            raise ValueError(f"Evaluation references unknown chunk ID: {chunk_id}")
        location = locator.get("location") or {}
        source_id = locator.get("source_id")
        start = location.get("page_start")
        end = location.get("page_end", start)
        if not isinstance(start, int) or not isinstance(end, int):
            raise ValueError(f"Legacy chunk {chunk_id} has no page locator.")
        matched = False
        for row in chunks.values():
            row_location = row.get("location") or {}
            row_start = row_location.get("page_start")
            row_end = row_location.get("page_end", row_start)
            if (
                row.get("source_id") == source_id
                and isinstance(row_start, int)
                and isinstance(row_end, int)
                and row_start <= end
                and row_end >= start
            ):
                selected[row["chunk_id"]] = row
                matched = True
        if not matched:
            raise ValueError(f"No current corpus chunk matches legacy locator {chunk_id}.")
    return list(selected.values())


def make_passage(row: dict[str, Any]) -> Passage:
    metadata = row.get("metadata") or {}
    source_status = metadata.get("source_status")
    if source_status not in {"current", "historical", "superseded"}:
        source_status = None
    return Passage(
        source_id=row["source_id"],
        source_title=row.get("source_title"),
        chunk_id=row["chunk_id"],
        location=row.get("location"),
        text=row["text"],
        document_type=metadata.get("document_type") or row.get("source_type"),
        document_version=row.get("document_version"),
        publication_date=metadata.get("publication_date"),
        effective_date=metadata.get("effective_date"),
        amendment_date=metadata.get("amendment_date"),
        source_status=source_status,
        issuing_authority=metadata.get("issuing_authority"),
        corpus_freeze_id=row.get("corpus_freeze_id"),
    )


def _rate(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def answer_review_status(cases: list[dict[str, Any]]) -> str:
    states = [
        case.get("answer_review_status", case.get("manual_review_status", "pending"))
        for case in cases
    ]
    if not states or all(state == "pending" for state in states):
        return "pending"
    if all(state == "independently_reviewed" for state in states):
        return "independently_reviewed"
    if all(state in {"reviewed", "independently_reviewed"} for state in states):
        return "reviewed"
    if any(state in {"reviewed", "independently_reviewed", "in_progress"} for state in states):
        return "in_progress"
    return "pending"


def score_reviews(cases: list[dict[str, Any]]) -> dict[str, Any]:
    answer_correct: list[bool] = []
    claim_supported: list[bool] = []
    claim_citation_complete: list[bool] = []
    citation_support: list[bool] = []
    abstention_correct: list[bool] = []
    conflict_detection: list[bool] = []
    temporal_accuracy: list[bool] = []
    for case in cases:
        answer_status = (case.get("answer") or {}).get("status")
        if answer_status in {
            "provider_unavailable",
            "provider_error",
            "configuration_error",
            "validation_error",
        }:
            continue
        review = case.get("review") or {}
        for key, target in (
            ("answer_correct", answer_correct),
            ("abstention_correct", abstention_correct),
            ("conflict_detection_correct", conflict_detection),
            ("temporal_accuracy", temporal_accuracy),
        ):
            if isinstance(review.get(key), bool):
                target.append(review[key])
        for item in review.get("claim_reviews", []):
            if isinstance(item.get("supported"), bool):
                claim_supported.append(item["supported"])
            if isinstance(item.get("citation_complete"), bool):
                claim_citation_complete.append(item["citation_complete"])
        for item in review.get("citation_reviews", []):
            if isinstance(item.get("supports_claim"), bool):
                citation_support.append(item["supports_claim"])
    support_rate = _rate(claim_supported)
    return {
        "answer_correctness": _rate(answer_correct),
        "claim_support_rate": support_rate,
        "citation_precision": _rate(citation_support),
        "citation_completeness": _rate(claim_citation_complete),
        "unsupported_claim_rate": 1 - support_rate if support_rate is not None else None,
        "abstention_accuracy": _rate(abstention_correct),
        "conflict_detection": _rate(conflict_detection),
        "temporal_accuracy": _rate(temporal_accuracy),
        "review_counts": {
            "answers": len(answer_correct),
            "claims": len(claim_supported),
            "citations": len(citation_support),
            "abstentions": len(abstention_correct),
            "conflicts": len(conflict_detection),
            "temporal_cases": len(temporal_accuracy),
        },
    }


def run() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="store_true",
        help="Call the configured provider for selected cases and save answers for review.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output artifact (defaults to generation-evaluation-v3.json for --run).",
    )
    parser.add_argument(
        "--case",
        action="append",
        dest="cases",
        metavar="ID[,ID...]",
        help="Select case IDs; may be repeated or comma-separated (for example Q12,Q19).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing --output artifact.",
    )
    parser.add_argument(
        "--score",
        type=Path,
        help="Score human judgments added to a generated evaluation artifact.",
    )
    args = parser.parse_args()
    if args.score:
        if args.run or args.cases or args.output or args.overwrite:
            parser.error("--score cannot be combined with run, case selection, or output options")
        artifact = json.loads(args.score.read_text(encoding="utf-8"))
        artifact["metrics"] = score_reviews(artifact.get("cases", []))
        cases = artifact.get("cases", [])
        artifact.setdefault("rubric_review_status", artifact.get("review_status"))
        artifact.pop("review_status", None)
        artifact["answer_review_status"] = answer_review_status(cases)
        args.score.write_text(
            json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(artifact["metrics"], indent=2))
        return 0
    if not args.run and (args.output or args.overwrite):
        parser.error("--output and --overwrite are only valid with --run")
    output = args.output or ROOT / "scripts/outputs/generation-evaluation-v3.json"
    if args.run and output.exists() and not args.overwrite:
        parser.error(f"output already exists; choose another path or pass --overwrite: {output}")
    dataset, chunks, legacy = load_inputs()
    all_cases = dataset["cases"]
    selected_ids = None
    if args.cases:
        selected_ids = list(
            dict.fromkeys(
                case_id.strip()
                for group in args.cases
                for case_id in group.split(",")
                if case_id.strip()
            )
        )
        if not selected_ids:
            parser.error("--case requires at least one case ID")
        known_ids = {case["id"] for case in all_cases}
        unknown_ids = [case_id for case_id in selected_ids if case_id not in known_ids]
        if unknown_ids:
            parser.error(f"unknown case ID(s): {', '.join(unknown_ids)}")
    cases = (
        [case for case in all_cases if case["id"] in selected_ids]
        if selected_ids is not None
        else all_cases
    )
    resolved_cases = {case["id"]: case_chunks(case, chunks, legacy) for case in cases}
    if not args.run:
        print(
            json.dumps(
                {
                    "dataset_id": dataset["dataset_id"],
                    "rubric_review_status": dataset["review_status"],
                    "corpus_freeze_id": dataset["corpus_freeze_id"],
                    "case_count": len(cases),
                    "selected_case_ids": [case["id"] for case in cases],
                    "provider_calls": 0,
                    "rubric_review": dataset.get("rubric_review"),
                    "answer_review_status": "pending",
                    "note": "Rubrics are reviewed; generated answers still need human review before answer-quality metrics are available. Use --run to call configured providers for selected cases.",
                },
                indent=2,
            )
        )
        return 0

    rows = []
    for case in cases:
        passages = [make_passage(row) for row in resolved_cases[case["id"]]]
        answer = generate_answer(case["question"], passages)
        rows.append(
            {
                "case_id": case["id"],
                "question": case["question"],
                "answerability": case["answerability"],
                "expected_behavior": case["expected_behavior"],
                "answer": answer.model_dump(mode="json"),
                "answer_review_status": "pending",
                "review": {
                    "answer_correct": None,
                    "abstention_correct": None,
                    "conflict_detection_correct": None,
                    "temporal_accuracy": None,
                    "claim_reviews": [],
                    "citation_reviews": [],
                },
            }
        )
    artifact = {
        "dataset_id": dataset["dataset_id"],
        "corpus_freeze_id": dataset["corpus_freeze_id"],
        "rubric_review_status": dataset["review_status"],
        "answer_review_status": "pending",
        "prompt_version": rows[0]["answer"]["prompt_version"] if rows else None,
        "selected_case_ids": [case["id"] for case in cases],
        "provider_calls": sum(
            row["answer"].get("provider_call_count", 0) for row in rows
        ),
        "cases": rows,
        "metrics": score_reviews(rows),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} generation cases to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
