# Evaluation expansion and reranking plan

## Retrieval review

`eval_set_v2_draft.json` contains 100 candidate questions using the proposed balanced allocation: 32 product-primer questions (8 per primer), 12 FAQ questions (2 per category), 16 PhilHealth/case-rate questions, 10 legal questions, 15 persona/eligibility questions, and 15 partial or unanswerable questions. Evidence references point to exact IDs in the current frozen corpus.

The 100 items were accepted unchanged by source reviewer Jansen and independent reviewer Julia. The review record contains per-question decisions and passage provenance. `python scripts/validate_eval_set_v2.py` validates review completion and exact chunk provenance.

## Profile-screening evaluation

`profile_screening_eval_v1_draft.json` includes the existing 40 persona candidates and 12 synthetic paired cases around current structured age/residence rules. All 52 were accepted unchanged by Jansen and Julia. `python scripts/evaluate_profile_screening.py` reports the 12 synthetic structured cases and checks all persona/product labels covered by the existing rules.

The proposed metric covers exact status accuracy for the synthetic structured cases only. It does not measure natural-language profile extraction: no extractor exists in this repository. It also does not measure suitability, coverage, underwriting approval, or final eligibility. The current age/residence rules remain unchanged. Reviewers should specifically check source-to-rule accuracy, including differences between policy-owner and insured age.

## Controlled reranking experiment

No reranker is integrated into the application. The experiment script uses a pinned multilingual cross-encoder to rerank the top 20 candidates from the existing hybrid retriever and compares the final top 5 with the same candidate list truncated to five. The cross-encoder model is pinned at `1427fd652930e4ba29e8149678df786c240d8825`; its model card describes multilingual MS MARCO training data and cross-encoder use ([model card](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1), [Sentence Transformers usage](https://www.sbert.net/docs/cross_encoder/usage/usage.html)). This is an experiment only, not a production architecture change.

### Measured results

The retrieval comparison evaluated 85 answerable or ambiguous questions (83 answerable, 2 ambiguous); the 15 unanswerable questions are not included in Recall/MRR/nDCG. All methods used top 5 results and the same reviewed labels.

| Method | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|
| BM25 | 0.518 | 0.342 | 0.385 |
| Dense | 0.653 | 0.450 | 0.499 |
| Hybrid (RRF, component depth 5) | 0.588 | 0.422 | 0.464 |

The reranker experiment used hybrid component depth 20 for both rows below, then returned five results. This separates cross-encoder ordering from the ordinary hybrid@5 run above.

| Candidate-pool ordering | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|
| Hybrid top 20, truncated to 5 | 0.594 | 0.444 | 0.481 |
| Cross-encoder reranked top 20, return 5 | 0.777 | 0.665 | 0.691 |

This is a measured increase on this reviewed question set, not evidence of general retrieval gains. The 20-candidate pool must contain relevant evidence for reranking to promote it. The run took 553 seconds for cross-encoder scoring on CPU across 100 questions; candidate retrieval took 7.7 seconds. This latency makes CPU reranking unsuitable for an interactive path without optimization or hardware changes. Per-slice results are in `outputs/controlled_hybrid_reranker_v2.json`.

The profile-screening check matched all 12 synthetic structured cases (exact status accuracy 1.0). Across the 40 reviewed personas, 39 labels map to the current explicit rules: all 20 stated-rule-consistent labels had no rule conflict, all 11 stated-rule-conflict labels did conflict, and all 8 unknown/conditional labels avoided a false conflict (7 returned consistent-with-stated-rules and 1 returned unknown). These are rule-consistency checks, not evidence of natural-language fact extraction or validated screening quality for real user profiles. The 12 synthetic expected statuses are deterministic boundary expectations.

After that gate, run a controlled experiment against the same frozen corpus, reviewed questions, retrieval configuration, and hardware/runtime settings. Record the reranker model and pinned revision, candidate depth, reranked depth, latency, and dependency versions. Compare BM25, dense, hybrid, and hybrid-plus-reranker using the existing Recall@k, MRR, and nDCG metrics, with overall and predeclared slice results. Save to a new report path; do not overwrite the historical controlled report. Treat changes as measured only if the same reviewed question set and configuration are used.

## Commands

```powershell
python scripts/validate_eval_set_v2.py
python scripts/evaluate_profile_screening.py
python scripts/compare_retrieval.py --top-k 5 --questions data/annotations/eval_set_v2_draft.json --review-record data/annotations/eval_set_v2_review_record.json --device cpu --local-files-only --output outputs/controlled_retrieval_v2.json
$env:HF_HOME = Join-Path (Get-Location) '.cache\hf-reranker'
python scripts/compare_hybrid_reranker.py --top-k 5 --candidate-k 20 --device cpu --output outputs/controlled_hybrid_reranker_v2.json
python -m pytest tests/test_eval_set_v2_draft.py tests/test_retrieval_evaluation.py src/insurag/tests/test_screening.py src/insurag/tests/test_screening_personas.py
```

The `prepare_*_draft.py` commands are for creating new unreviewed candidates and refuse to overwrite accepted reviewed files. The benchmark report paths are new; the historical retrieval report is preserved. The project-local `.cache/` directory is ignored by Git and avoids writing into the user-profile Hugging Face cache.
