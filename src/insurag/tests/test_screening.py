from insurag.profile.model import Profile
from insurag.profile.screening import screen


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