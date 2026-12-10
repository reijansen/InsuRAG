# Profile screening

Compares a fictional user profile with age and residence rules stated in the product primers. It reports what the documents say. It does not approve, decline, or recommend anything.

## Files
- `model.py`: the `Profile` model. Every field is optional, and `None` means unknown. `age` is the age of the person who would be **insured**, not necessarily the person writing.
- `screening.py`: `screen(profile, product)`, `screen_all(profile)`, and `format_screening_notes(results)`.

## Results
| Status | Meaning |
|---|---|
| `consistent_with_stated_rules` | No stated rule conflicts with the profile. This is not approval. |
| `conflicts_with_stated_rule` | A cited rule directly conflicts with a profile fact. |
| `unknown_or_conditional` | A needed fact is missing, or the rules covered are not enough to decide. |

Every finding carries `source_id` and `location`, so each result can be traced to a primer page.

## Rules currently covered
Only the rules in `RULES` in `screening.py`:
- Insured or owner age limits for iProtect, Abundance 20, Abundance 65, Wealth Assure Plus, and Global Care.
- Philippine residence for Global Care.

Add a rule only with a primer page. Do not add rules from memory.

## Not covered yet
- Minimum premium or sum insured, rider age limits, waiting periods, pre-existing conditions, dependent rules.
- Which age counts (last birthday or nearest) is not defined in the primers.
- Global Care's age rule is the principal owner's age, not the insured's.
- Final eligibility is decided by the insurer's underwriting.

## Run the tests
From the repository root:

```powershell
python -m pytest src/insurag/tests/test_screening.py src/insurag/tests/test_screening_personas.py -q
```

The persona tests read `data/annotations/personas_reviewed.json`, and skip themselves if that file is not on the branch.