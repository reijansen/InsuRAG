import json
from pathlib import Path

import pytest

from insurag.profile.model import Profile
from insurag.profile.screening import RULES, screen

ROOT = Path(__file__).resolve().parents[3]
PERSONAS = ROOT / "data" / "annotations" / "personas_reviewed.json"
SOURCES = ROOT / "data" / "raw" / "product_sources.json"
SCREENED = {r["product"] for r in RULES}

needs_personas = pytest.mark.skipif(
    not PERSONAS.exists(), reason="personas_reviewed.json is not on this branch"
)


def _load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _profile(persona):
    gp = persona["gold_profile"]
    age = gp.get("age", gp.get("insured_age"))
    return Profile(age=age, residence=gp.get("residence"))


def _cases(label_field):
    if not PERSONAS.exists():
        return []
    return [
        (p["persona_id"], prod)
        for p in _load(PERSONAS)
        for prod in p.get(label_field, [])
        if prod in SCREENED  # skips labels like "... + WPD rider" that no rule covers
    ]


def _persona(pid):
    return next(p for p in _load(PERSONAS) if p["persona_id"] == pid)


@needs_personas
@pytest.mark.parametrize("pid,product", _cases("ineligible_by_stated_rules"))
def test_labeled_ineligible_conflicts(pid, product):
    assert screen(_profile(_persona(pid)), product).status == "conflicts_with_stated_rule"


@needs_personas
@pytest.mark.parametrize("pid,product", _cases("eligible_by_stated_rules"))
def test_labeled_eligible_has_no_conflict(pid, product):
    assert screen(_profile(_persona(pid)), product).status != "conflicts_with_stated_rule"


@needs_personas
@pytest.mark.parametrize("pid,product", _cases("unknown_or_conditional"))
def test_labeled_conditional_has_no_conflict(pid, product):
    assert screen(_profile(_persona(pid)), product).status != "conflicts_with_stated_rule"


def test_every_rule_has_source_and_location():
    for r in RULES:
        assert r.get("source_id") and r.get("location"), r


@pytest.mark.skipif(not SOURCES.exists(), reason="product_sources.json not on this branch")
def test_rule_sources_exist_in_source_log():
    ids = {s["source_id"] for s in _load(SOURCES)}
    for r in RULES:
        assert r["source_id"] in ids, r


def test_result_never_claims_approval():
    result = screen(Profile(age=30), "Company A iProtect")
    assert "underwriting" in result.note.lower()