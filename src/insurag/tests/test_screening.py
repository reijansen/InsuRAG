from insurag.profile.model import Profile
from insurag.profile.screening import screen
from insurag.profile.screening import format_screening_notes, screen_all

def test_age_over_limit_conflicts():
    r = screen(Profile(age=72), "Company A iProtect")
    assert r.status == "conflicts_with_stated_rule"


def test_age_within_limit_is_consistent():
    r = screen(Profile(age=35), "Company A Abundance 65")
    assert r.status == "consistent_with_stated_rules"


def test_boundary_46_conflicts_abundance_65():
    r = screen(Profile(age=46), "Company A Abundance 65")
    assert r.status == "conflicts_with_stated_rule"


def test_missing_age_is_unknown():
    r = screen(Profile(), "Company A Abundance 20")
    assert r.status == "unknown_or_conditional"


def test_global_care_needs_philippine_residence():
    r = screen(Profile(age=30, residence="Singapore"), "Company A Global Care")
    assert r.status == "conflicts_with_stated_rule"

def test_city_only_residence_is_unknown():
    assert screen(Profile(age=30, residence="Cebu"), "Company A Global Care").status == "unknown_or_conditional"


def test_philippines_with_city_is_consistent():
    assert screen(Profile(age=30, residence="Cebu, Philippines"), "Company A Global Care").status == "consistent_with_stated_rules"

def test_notes_include_source_and_no_approval_claim():
    text = format_screening_notes(screen_all(Profile(age=72)))
    assert "iprotect_primer" in text
    assert "not approval" in text