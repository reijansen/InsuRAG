"""Score reviewed synthetic structured profile-rule cases; never scores drafts."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from insurag.profile.model import Profile
from insurag.profile.screening import screen
DATASET = ROOT / "data/annotations/profile_screening_eval_v1_draft.json"
REVIEW = ROOT / "data/annotations/profile_screening_eval_v1_review_record.json"
OUTPUT = ROOT / "outputs/profile_screening_eval_v1.json"


def evaluate(dataset: dict[str, Any], review: dict[str, Any]) -> dict[str, Any]:
    cases = dataset.get("cases", [])
    entries = review.get("entries", [])
    expected = {entry.get("case_id"): entry for entry in entries if isinstance(entry, dict)}
    if (dataset.get("review_status") != "reviewed"
            or dataset.get("independent_review_status") != "independently_reviewed"
            or review.get("source_review_status") != "complete"
            or review.get("independent_review_status") != "complete"
            or not review.get("source_reviewer") or not review.get("independent_reviewer")
            or len(entries) != len(cases)
            or set(expected) != {case.get("case_id") for case in cases}
            or any(entry.get("decision") != "approved" or not entry.get("expected_status")
                   for entry in expected.values())):
        raise ValueError("evaluation blocked: complete source and independent review is required for every case")

    results = []
    for case in cases:
        if case.get("case_origin") != "synthetic structured rule boundary":
            continue
        gold = expected[case["case_id"]]["expected_status"]
        actual = screen(Profile(**case["input"]["profile"]), case["product"]).status
        results.append({"case_id": case["case_id"], "expected_status": gold,
                        "actual_status": actual, "correct": gold == actual})
    if not results:
        raise ValueError("no reviewed synthetic structured rule cases found")
    correct = sum(row["correct"] for row in results)
    return {
        "dataset_id": dataset["dataset_id"],
        "review_status": "independently_reviewed",
        "evaluated_scope": "synthetic structured age/residence rule cases only",
        "case_count": len(results),
        "exact_status_accuracy": correct / len(results),
        "confusion_counts": {
            f"{row['expected_status']}->{row['actual_status']}": sum(
                1 for candidate in results
                if candidate["expected_status"] == row["expected_status"]
                and candidate["actual_status"] == row["actual_status"]
            ) for row in results
        },
        "results": results,
        "limitations": [
            "This measures only deterministic structured age/residence checks.",
            "It does not measure natural-language extraction, suitability, coverage, approval, or final eligibility.",
        ],
    }


def main() -> int:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    review = json.loads(REVIEW.read_text(encoding="utf-8"))
    try:
        report = evaluate(dataset, review)
    except ValueError as exc:
        print(str(exc))
        return 2
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"evaluated {report['case_count']} reviewed structured cases; exact status accuracy={report['exact_status_accuracy']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
