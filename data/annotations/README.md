# Evaluation annotations

Store draft evaluation questions, fictional personas, supporting passages, product-discovery labels, and review notes here. The persona set contains 40 scenarios in `personas.json`; `personas_reviewed.json` has the same 40 scenarios with extended annotation fields. Both files and the question set remain unreviewed drafts; do not use them as gold labels until a second reviewer verifies each answer and source location.

Keep `expected_options_to_explore` and eligibility labels separate from suitability or purchase decisions. Cite the source and rationale for each label, mark unresolved cases unknown or conditional, and do not infer eligibility from an empty label. See [`persona_review_notes.md`](persona_review_notes.md) for the schema and review checklist.

## Evaluation question set

`eval_set.json` is a structured draft of the 28 questions in `eval_questions_draft.md`. It contains `answerable`, `ambiguous`, and `unanswerable` labels plus supporting chunk IDs where evidence has been ingested. Law, selected PhilHealth case records, and public benefit text now have chunk references. Questions with no matching record remain explicit abstentions rather than inferred evidence. Five records (Q02, Q10, Q11, Q12, and Q21) contain source-review revisions accepted by Jansen; their `review_note` fields record the decisions. The dataset is marked `partially_reviewed`, but those records' individual `review_status` values remain `draft_unreviewed` pending an independent second review.

The five updated records remain `draft_unreviewed` at the question level. Two reviewers should independently verify each question, expected behavior, and evidence location; do not promote question-level `review_status` or add a reviewer value until that independent verification is complete.

Validate the draft set with:

```powershell
python scripts/validate_eval_set.py
```
