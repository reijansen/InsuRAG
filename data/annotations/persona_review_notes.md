# Persona annotation review status

The 40 persona records in `personas_reviewed.json` were reviewed by Jansen and independently reviewed by Julia on 2026-12-11. Both reviewers accepted the draft wording and labels unchanged. Per-persona review metadata is recorded in the JSON file; the separate screening evaluation record also covers these persona cases and the 12 synthetic boundary cases.

## Label scope

- `eligible_by_stated_rules` means the available explicit rules do not conflict with the provided facts. It does not establish approval or suitability.
- `ineligible_by_stated_rules` records a conflict with an explicit rule.
- `unknown_or_conditional` records missing information or conditions not settled by the available rules.
- `unchecked_products` remain unevaluated for that persona and must not be interpreted as eligible.
- `expected_options_to_explore` is a candidate for evidence-based explanation, not a recommendation.

## Evaluation limits

The profile evaluator checks only existing deterministic age and residence rules. It does not test natural-language fact extraction, medical underwriting, coverage, pricing, suitability, or final eligibility. Product labels not covered by those rules, including rider-specific labels, are excluded from the rule-consistency counts. Some records still have no item-level `label_source` citation; the review status records the reviewers' acceptance but does not create missing source metadata.
