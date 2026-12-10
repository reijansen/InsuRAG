# Evaluation annotations

Store draft evaluation questions, fictional personas, supporting passages, product-discovery labels, and review notes here. The persona set contains 40 scenarios in `personas.json`; `personas_reviewed.json` has the same 40 scenarios with extended annotation fields. Both files and the question set remain unreviewed drafts; do not use them as gold labels until a second reviewer verifies each answer and source location.

Keep `expected_options_to_explore` and eligibility labels separate from suitability or purchase decisions. Cite the source and rationale for each label, mark unresolved cases unknown or conditional, and do not infer eligibility from an empty label. See [`persona_review_notes.md`](persona_review_notes.md) for the schema and review checklist.

## Evaluation question set

`eval_set.json` is the independently reviewed 28-question set in `eval_questions_draft.md`. It contains `answerable`, `ambiguous`, and `unanswerable` labels plus supporting chunk IDs where evidence has been ingested. Julia completed the source review, and Jansen completed the independent second review on 2026-12-10 with no requested changes.

Validate the draft set with:

```powershell
python scripts/validate_eval_set.py
```
