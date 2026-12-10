from typing import Literal
from pydantic import BaseModel
from .model import Profile

Status = Literal[
    "consistent_with_stated_rules",
    "conflicts_with_stated_rule",
    "unknown_or_conditional",
]

# Every rule must come from a primer. Add more only with a source and location.
RULES = [
    {"product": "Company A iProtect", "field": "age", "min": 0, "max": 70,
     "source_id": "iprotect_primer", "location": "p.2, Issue Age - Insured"},
    {"product": "Company A Abundance 20", "field": "age", "min": 0, "max": 60,
     "source_id": "abundance_primer", "location": "p.2, Issue Age (20 years cover)"},
    {"product": "Company A Abundance 65", "field": "age", "min": 0, "max": 45,
     "source_id": "abundance_primer", "location": "p.2, Issue Age (until age 65 cover)"},
    {"product": "Company A Wealth Assure Plus", "field": "age", "min": 0, "max": 80,
     "source_id": "wealth_assure_plus_primer", "location": "p.8, Insured Issue Ages"},
    {"product": "Company A Global Care", "field": "age", "min": 18, "max": 70,
     "source_id": "global_care_primer", "location": "Underwriting Guidelines 1, policy owner issue age"},
    {"product": "Company A Global Care", "field": "residence", "allowed": "philippines",
     "source_id": "global_care_primer", "location": "Underwriting Guidelines 7, residency"},
]

PH_HINTS = {"philippines"}
NON_PH_HINTS = {"singapore", "dubai", "uae", "united arab emirates", "usa", "united states",
                "california", "canada", "japan", "hong kong", "saudi", "qatar", "australia"}

class Finding(BaseModel):
    field: str
    result: Literal["ok", "conflict", "unknown"]
    source_id: str
    location: str
    detail: str


class ScreenResult(BaseModel):
    product: str
    status: Status
    findings: list[Finding]
    note: str = "Final eligibility is decided by the insurer's underwriting."


def _check(rule: dict, profile: Profile) -> Finding:
    value = getattr(profile, rule["field"])
    base = dict(field=rule["field"], source_id=rule["source_id"], location=rule["location"])
    if value is None:
        return Finding(**base, result="unknown", detail=f"{rule['field']} not provided")
    if "allowed" in rule:
        v = str(value).strip().lower()
        base_detail = f"{rule['field']}={value}; rule requires {rule['allowed']}"
        if v == "ph" or any(h in v for h in PH_HINTS):
            return Finding(**base, result="ok", detail=base_detail)
        if any(h in v for h in NON_PH_HINTS):
            return Finding(**base, result="conflict", detail=base_detail)
        return Finding(**base, result="unknown",
                       detail=f"{base_detail}; place not recognized as a country, confirm residence")
    ok = rule["min"] <= value <= rule["max"]
    return Finding(**base, result="ok" if ok else "conflict",
                   detail=f"age {value}; stated range {rule['min']}-{rule['max']}")


def screen(profile: Profile, product: str) -> ScreenResult:
    rules = [r for r in RULES if r["product"] == product]
    findings = [_check(r, profile) for r in rules]
    if any(f.result == "conflict" for f in findings):
        status = "conflicts_with_stated_rule"
    elif not findings or any(f.result == "unknown" for f in findings):
        status = "unknown_or_conditional"
    else:
        status = "consistent_with_stated_rules"
    return ScreenResult(product=product, status=status, findings=findings)


def screen_all(profile: Profile) -> list[ScreenResult]:
    products = sorted({r["product"] for r in RULES})
    return [screen(profile, p) for p in products]

def format_screening_notes(results: list[ScreenResult]) -> str:
    lines = []
    for r in results:
        lines.append(f"{r.product}: {r.status}")
        for f in r.findings:
            lines.append(f"  - {f.field}: {f.result} ({f.detail}; {f.source_id}, {f.location})")
    lines.append("These are rule checks only, not approval or coverage.")
    return "\n".join(lines)