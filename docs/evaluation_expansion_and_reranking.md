# Evaluation expansion and reranking plan

## Retrieval review

`eval_set_v2_draft.json` contains 100 candidate questions using the proposed balanced allocation: 32 product-primer questions (8 per primer), 12 FAQ questions (2 per category), 16 PhilHealth/case-rate questions, 10 legal questions, 15 persona/eligibility questions, and 15 partial or unanswerable questions. Evidence references point to exact IDs in the current frozen corpus.

This is an annotation draft, not an evaluation set. Source review and independent review are both pending. `python scripts/validate_eval_set_v2.py` validates candidate structure and exact chunk provenance, and reports benchmark execution as gated. The benchmark must not run on this set until each question has complete source and independent decisions in `eval_set_v2_review_record.json`.

## Profile-screening evaluation

`profile_screening_eval_v1_draft.json` includes the existing 40 persona candidates and 12 synthetic paired cases around current structured age/residence rules. All are pending review. `python scripts/evaluate_profile_screening.py` refuses to score until the review record contains complete approved decisions for every case.

The proposed metric covers exact status accuracy for the synthetic structured cases only. It does not measure natural-language profile extraction: no extractor exists in this repository. It also does not measure suitability, coverage, underwriting approval, or final eligibility. The current age/residence rules remain unchanged. Reviewers should specifically check source-to-rule accuracy, including differences between policy-owner and insured age.

## Reranking experiment (gated)

No reranker is implemented in the repository. Keep the current BM25, dense, and hybrid systems as the control. Do not add or benchmark a reranker until the expanded retrieval set is independently reviewed and passes its validator.

After that gate, run a controlled experiment against the same frozen corpus, reviewed questions, retrieval configuration, and hardware/runtime settings. Record the reranker model and pinned revision, candidate depth, reranked depth, latency, and dependency versions. Compare BM25, dense, hybrid, and hybrid-plus-reranker using the existing Recall@k, MRR, and nDCG metrics, with overall and predeclared slice results. Save to a new report path; do not overwrite the historical controlled report. Treat changes as measured only if the same reviewed question set and configuration are used.

## Commands

```powershell
python scripts/prepare_eval_v2_draft.py
python scripts/prepare_profile_screening_eval_draft.py
python scripts/validate_eval_set_v2.py
python scripts/evaluate_profile_screening.py
python -m pytest tests/test_eval_set_v2_draft.py tests/test_retrieval_evaluation.py src/insurag/tests/test_screening.py src/insurag/tests/test_screening_personas.py
```

The first four commands produce/validate draft artifacts. Before review is complete, expected output is a successful draft validation and a clear evaluation-blocked message from the profile evaluator. Neither is a benchmark score.
