from pathlib import Path

from insurag.profile.model import Profile
from insurag.profile.screening import RULES, screen

ROOT = Path(__file__).resolve().parents[3]


def test_missing_fields_remain_unknown_instead_of_being_assumed():
    result = screen(Profile(), "Company A iProtect")
    assert result.status == "unknown_or_conditional"
    assert result.findings[0].result == "unknown"
    assert result.findings[0].detail == "age not provided"


def test_unconfigured_product_stays_unknown_and_has_no_invented_rule():
    result = screen(Profile(age=35), "Unlisted product")
    assert result.status == "unknown_or_conditional"
    assert result.findings == []


def test_health_and_goal_fields_do_not_create_unsourced_screening_findings():
    plain = screen(Profile(age=35), "Company A iProtect")
    detailed = screen(
        Profile(age=35, health_conditions="asthma", goal="family protection"),
        "Company A iProtect",
    )
    assert detailed.status == plain.status
    assert [item.model_dump() for item in detailed.findings] == [
        item.model_dump() for item in plain.findings
    ]


def test_policy_owner_and_insured_age_boundary_is_explicitly_documented():
    # Profile.age is defined as insured age, while this source rule refers to owner age.
    # The current schema has no separate owner-age value; see the documented follow-up gap.
    assert "insured" in (Profile.__doc__ or "").lower()
    owner_rule = next(
        rule for rule in RULES
        if rule["product"] == "Company A Global Care" and rule["field"] == "age"
    )
    assert "policy owner" in owner_rule["location"].lower()
    docs = (ROOT / "docs" / "answer_quality_and_reranker_readiness.md").read_text(encoding="utf-8")
    assert "policy-owner age" in docs.lower()
    assert "insured-person age" in docs.lower()


def test_streamlit_copy_does_not_claim_suitability_approval_or_coverage():
    app = (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    assert "does not determine coverage, approval, eligibility, or " in app
    assert "it is not a " in app
    assert "saved profile or proof of eligibility." in app
