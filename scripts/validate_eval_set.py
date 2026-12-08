"""Validate the draft retrieval-evaluation label set."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANSWERABILITY = {"answerable", "ambiguous", "unanswerable"}
QUESTION_TYPES = {"FACT", "PROFILE", "CONFLICT", "FOLLOWUP", "ABSTAIN", "LAW", "PHILHEALTH"}
REQUIRED_FIELDS = {
    "id", "type", "question", "answerability", "expected_behavior",
    "supporting_chunk_ids", "evidence_locations", "review_status", "reviewer",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=ROOT / "data" / "annotations" / "eval_set.json")
    parser.add_argument("--chunks", type=Path, default=ROOT / "data" / "processed" / "chunks" / "corpus_chunks.jsonl")
    parser.add_argument("--freeze", type=Path, default=ROOT / "data" / "corpus_freeze.json")
    args = parser.parse_args()

    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    chunk_ids = set()
    for line in args.chunks.read_text(encoding="utf-8").splitlines():
        if line.strip():
            chunk_ids.add(json.loads(line)["chunk_id"])

    errors = []
    if labels.get("corpus_freeze_id") != freeze.get("freeze_id"):
        errors.append("corpus_freeze_id does not match data/corpus_freeze.json")

    questions = labels.get("questions")
    if not isinstance(questions, list):
        errors.append("questions must be a list")
        questions = []

    seen_ids = set()
    for index, question in enumerate(questions):
        prefix = f"questions[{index}]"
        missing = REQUIRED_FIELDS - set(question)
        if missing:
            errors.append(f"{prefix} missing fields: {sorted(missing)}")
        question_id = question.get("id")
        if question_id in seen_ids:
            errors.append(f"duplicate question id: {question_id}")
        seen_ids.add(question_id)
        if question.get("type") not in QUESTION_TYPES:
            errors.append(f"{prefix} has unknown type: {question.get('type')}")
        if question.get("answerability") not in ANSWERABILITY:
            errors.append(f"{prefix} has unknown answerability: {question.get('answerability')}")
        if not isinstance(question.get("supporting_chunk_ids"), list):
            errors.append(f"{prefix} supporting_chunk_ids must be a list")
        else:
            for chunk_id in question["supporting_chunk_ids"]:
                if chunk_id not in chunk_ids:
                    errors.append(f"{prefix} references unknown chunk: {chunk_id}")

        if question.get("review_status") != "draft_unreviewed":
            errors.append(f"{prefix} must remain draft_unreviewed until second review")
        if question.get("reviewer") is not None:
            errors.append(f"{prefix} reviewer must be null until a real reviewer is recorded")

    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1

    counts = {value: 0 for value in ANSWERABILITY}
    for question in questions:
        counts[question["answerability"]] += 1
    print(f"validated {len(questions)} draft questions")
    print("answerability:", ", ".join(f"{key}={value}" for key, value in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
