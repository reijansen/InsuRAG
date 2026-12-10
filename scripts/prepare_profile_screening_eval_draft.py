"""Prepare a review-gated profile screening evaluation candidate file."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PERSONAS = ROOT / "data/annotations/personas_reviewed.json"
OUTPUT = ROOT / "data/annotations/profile_screening_eval_v1_draft.json"

# Paired cases differ in one rule input and test only the existing structured
# age/residence checks. Expected results are proposed from the cited rule text.
PAIRS = [
    ("AGE-AB65", "Company A Abundance 65", {"age": 45, "residence": "Philippines"}, "consistent_with_stated_rules",
     {"age": 46, "residence": "Philippines"}, "conflicts_with_stated_rule", "abundance_primer", "p.2, Issue Age (until age 65 cover)"),
    ("AGE-IP70", "Company A iProtect", {"age": 70}, "consistent_with_stated_rules",
     {"age": 71}, "conflicts_with_stated_rule", "iprotect_primer", "p.2, Issue Age - Insured"),
    ("AGE-GC70", "Company A Global Care", {"age": 70, "residence": "Philippines"}, "consistent_with_stated_rules",
     {"age": 71, "residence": "Philippines"}, "conflicts_with_stated_rule", "global_care_primer", "Underwriting Guidelines 1, policy owner issue age"),
    ("RES-GC", "Company A Global Care", {"age": 40, "residence": "Philippines"}, "consistent_with_stated_rules",
     {"age": 40, "residence": "Singapore"}, "conflicts_with_stated_rule", "global_care_primer", "Underwriting Guidelines 7, residency"),
    ("UNKNOWN-AGE", "Company A Global Care", {"age": 40, "residence": None}, "unknown_or_conditional",
     {"age": 40, "residence": "Philippines"}, "consistent_with_stated_rules", "global_care_primer", "Underwriting Guidelines 7, residency"),
    ("UNKNOWN-PRODUCT", "Company A iProtect", {"age": None}, "unknown_or_conditional",
     {"age": 35}, "consistent_with_stated_rules", "iprotect_primer", "p.2, Issue Age - Insured"),
]


def build() -> dict[str, Any]:
    source = json.loads(PERSONAS.read_text(encoding="utf-8"))
    cases = []
    for persona in source:
        cases.append({
            "case_id": f"SRC-{persona['persona_id']}",
            "case_origin": "existing persona candidate",
            "input": {"user_query": persona["user_query"], "profile": persona["gold_profile"]},
            "proposed_expected_action": persona.get("expected_action"),
            "proposed_rule_labels": {
                "consistent_with_stated_rules": persona.get("eligible_by_stated_rules", []),
                "conflicts_with_stated_rule": persona.get("ineligible_by_stated_rules", []),
                "unknown_or_conditional": persona.get("unknown_or_conditional", []),
            },
            "source_persona_id": persona["persona_id"],
            "source_review_status": persona.get("review_status", "unknown"),
            "review_status": "draft_unreviewed",
        })
    for pair_id, product, a, outcome_a, b, outcome_b, source_id, location in PAIRS:
        for suffix, profile, outcome in (("A", a, outcome_a), ("B", b, outcome_b)):
            cases.append({
                "case_id": f"SYN-{pair_id}-{suffix}",
                "case_origin": "synthetic structured rule boundary",
                "paired_case_id": pair_id,
                "product": product,
                "input": {"profile": profile},
                "proposed_expected_status": outcome,
                "rule_reference": {"source_id": source_id, "location": location},
                "review_status": "draft_unreviewed",
            })
    return {
        "schema_version": 1,
        "dataset_id": "insurag_profile_screening_eval_v1_draft",
        "review_status": "draft_unreviewed",
        "independent_review_status": "pending",
        "scope": "Structured Profile fields and deterministic age/residence rules only. The repository has no natural-language profile fact extractor; extraction accuracy is out of scope and must not be reported.",
        "limitations": [
            "The 40 existing persona records are draft_unreviewed and their labels are proposed, not gold judgments.",
            "Synthetic boundary expectations require review against cited source passages and the stated rules.",
            "A consistent rule result is not insurer approval, suitability, coverage, or final eligibility.",
        ],
        "metrics": None,
        "evaluation_gate": "Do not score until source and independent review are complete and validated.",
        "case_count": len(cases),
        "cases": cases,
    }


if __name__ == "__main__":
    if OUTPUT.exists():
        existing = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if existing.get("review_status") != "draft_unreviewed":
            raise SystemExit(
                f"Refusing to overwrite reviewed screening data at {OUTPUT.relative_to(ROOT)}. "
                "Create a separate candidate file for a new draft."
            )
    OUTPUT.write_text(json.dumps(build(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote draft profile screening cases to {OUTPUT.relative_to(ROOT)}")
