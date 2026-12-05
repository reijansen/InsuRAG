# Persona draft review checklist

The persona files were updated to align with the current-corpus scope and non-prescriptive product discovery. They are still **unreviewed drafts**, not gold labels. The filename `personas_reviewed.json` is retained for continuity; its `review_status` field is authoritative and currently says `draft_unreviewed` for every row.

## Files

- `personas.json`: 40 core scenarios using the concise draft schema.
- `personas_reviewed.json`: the same 40 scenarios with extended annotation and review-tracking fields. Despite the filename, none has been approved by a second reviewer.
- `eval_questions_draft.md`: draft questions covering current FAQ, primer, law, and PhilHealth material plus profile, conflict, follow-up, and abstention behavior.

## Label meanings

- `expected_options_to_explore`: proposed product candidates for evidence-based explanation. This is not a suitability or purchase label.
- `eligible_by_stated_rules`: the available explicit rules do not conflict with provided facts; this does not establish approval.
- `ineligible_by_stated_rules`: an explicit rule conflicts with a provided fact or requested condition.
- `unknown_or_conditional`: the corpus does not settle the case, or the result depends on missing terms, underwriting, or another unresolved condition.
- `unchecked_products`: products not yet assessed for that persona. Do not treat an empty label as proof of eligibility.
- `expected_action`: response behavior such as `surface_options`, `answer_with_disclosure`, `ask_followup`, or `abstain`.

## Required second review

Before treating any row as a gold label, a teammate should verify the user profile facts, every product status, the supporting page/section, and the expected response action. Pay special attention to:

- Age boundaries and the primer’s undefined age-calculation convention (P10, P29).
- Owner/payor age versus insured age for child policies (P05, P19, P39, P40).
- Global Care dependent-age limits, residency, waiting periods, pre-existing conditions, and the incomplete exclusion excerpts (P15–P24).
- Rider availability and conditions where the primers conflict or provide incomplete details (P09, P23, P33–P40).
- Products not yet assessed, listed in `unchecked_products`.

Record the reviewer and source locations, and leave unresolved cases as `unknown_or_conditional`. Do not replace these labels with “suitable” or “recommended” products.
