# Answer quality and reranker readiness

## Generation audit and answer-review set

The app's request path is `QueryService.query` → retrieval and context selection → `generate_answer` → claim generation → semantic evidence verification → deterministic citation/provenance validation → Streamlit answer and source rendering. Generation is provider-adapted with bounded retry/fallback; an accepted answer uses the same provider for generation and verification. Citation identity and source metadata are checked in code, while semantic claim support still depends on the verifier model. The app preserves abstention, validation, provider, and conflict statuses.

`data/annotations/generation_eval_set.json` is a separate eight-case answer-quality rubric set. It covers a definition, legal rights, a waiting period, conflicting policy descriptions, an individual health/coverage question, an exclusion with a contract caveat, a dated PhilHealth rate, and missing evidence. Each case records required points, claims to avoid, supplied evidence IDs, expected citation IDs/locations, expected behavior, and pending reviewer fields. This rubric packet is **not yet manually reviewed**; all review decisions remain null. Do not report answer-quality metrics from it until a reviewer confirms the rubrics and reviews generated answers.

One citation target has a known metadata defect: the RA 11765 chunk contains Section 2 rights text while its stored section label says Section 1. The answer-quality review packet records that limitation instead of silently treating the location as precise. The chunk and corpus are unchanged.

### Reviewer procedure

1. Confirm each expected point and citation target against the supplied chunk text and metadata.
2. Record reviewer, date, decision, and notes in the case's `review` object. Mark a case approved only after the expected behavior and prohibited claims are checked.
3. Generate the answer artifact only when provider use is explicitly intended; ordinary unit tests use mocks and do not call providers.
4. Review each generated answer claim by claim. Fill `answer_correct`, `abstention_correct`, `conflict_detection_correct`, and `temporal_accuracy` when applicable; add one `claim_reviews` row per material claim and `citation_reviews` row per citation.
5. Score only explicit boolean judgments with `python scripts/evaluate_generation.py --score <reviewed-answer-artifact.json>`. Report each denominator and the small sample size. Do not treat an LLM judge as a reference standard.

The set is a formative, hand-reviewed sample, not a statistically representative estimate. It does not exhaust product variants, all legal updates, or all source conflicts. Retrieved evidence is deliberately supplied by fixed chunk IDs so answer review is separate from retrieval scoring.

## Reranker error analysis

`scripts/analyze_reranker_report.py` reads the saved reranker output, verifies its question-set hash and corpus freeze, validates independent review provenance, and reports per-question nDCG@5 wins, ties, and losses. It separately identifies relevant evidence absent from the top-20 candidate pool and relevant evidence present in that pool but absent from the reranked top five. Slice summaries use the predeclared reviewed slices. Unanswerable cases remain unscored because they have no relevance labels.

The nDCG outcome is a per-question direction-of-change measure. It is not an answer-quality measure. Pool coverage is reported separately because reranking cannot recover evidence the hybrid retriever did not return.

### Measured error analysis

Against the same independently reviewed 100-question set, 85 answerable or ambiguous items had relevance labels and 15 unanswerable items were excluded from ranking metrics. Comparing hybrid top-20 truncated to five with cross-encoder reranked top-20:

| Primary slice | Scored | Improved | Tied | Degraded | Mean nDCG@5 change | Pool missed evidence |
|---|---:|---:|---:|---:|---:|---:|
| Product primers | 32 | 12 | 19 | 1 | +0.186 | 7 |
| FAQs | 12 | 4 | 8 | 0 | +0.192 | 0 |
| PhilHealth/case rates | 16 | 5 | 11 | 0 | +0.202 | 3 |
| Regulatory/law | 10 | 6 | 4 | 0 | +0.263 | 0 |
| Persona/eligibility | 15 | 6 | 8 | 1 | +0.250 | 5 |
| Partial/unanswerable | 0 | — | — | — | — | Not scored |
| **Total** | **85** | **33** | **50** | **2** | **+0.210** | **15** |

The candidate pool contained every required evidence key for 70 of 85 scored questions. Four questions had at least one relevant key in the pool but outside the reranked top five. The two nDCG regressions were V2Q009 (product primer) and V2Q083 (persona/eligibility); both had relevant evidence in the candidate pool, so these are ordering losses rather than candidate-generation misses. See `outputs/reranker_error_analysis_v2.json` for their IDs and per-question evidence details. These 100 cases are still a small reviewed set; the aggregate gain does not establish general improvement.

## Latency method

`scripts/benchmark_reranker_latency.py` uses the same reviewed set, frozen corpus, dense model revision, candidate depth 20, and reranker revision. It chooses a stable round-robin sample across primary slices (12 questions by default), initializes retrieval and the cross-encoder separately, precomputes candidate lists once per sample question outside timing, and runs one untimed cross-encoder warm-up. It then measures three warm passes per sampled question by default. It reports mean, median, p95, minimum, and maximum for candidate retrieval, reranker inference, and their combined per-query latency. Model initialization uses the local cache by default; it excludes downloads. The report records device, package versions, environment, and sample IDs.

These timings characterize this machine and setup only. They exclude Streamlit rendering, answer generation, provider/network latency, and model downloads. A CPU run is not sufficient to claim production readiness.

### Measured CPU latency

The run used 12 questions (two per predeclared slice), two measured passes per question (24 query samples total), one untimed cross-encoder warm-up, candidate depth 20, and the pinned revisions above. On Windows 11, Python 3.15.0, an Intel Family 6 Model 140 CPU with 4 logical CPUs, Sentence Transformers 6.3.0, PyTorch 2.15.0, NumPy 2.5.5, and rank-bm25 0.2.2:

| Stage | Initialization or mean | Median | p95 |
|---|---:|---:|---:|
| Hybrid retriever + dense index initialization | 249.78 s | — | — |
| Reranker model initialization from local cache | 5.23 s | — | — |
| Candidate retrieval per query | 0.055 s | 0.050 s | 0.114 s |
| Cross-encoder scoring 20 candidates | 5.163 s | 4.995 s | 5.808 s |
| Retrieval + reranking per query | 5.218 s | 5.045 s | 5.878 s |

Keep reranking experimental for the CPU app. Its reviewed-set ranking gain is promising, but about five seconds of warm work per query plus roughly 250 seconds to build the dense index is not a reasonable interactive CPU path. The latency sample has only 24 measured queries, so its p95 is descriptive, not a stable service-level estimate. A GPU run or a smaller candidate-depth experiment should precede another integration decision.

## Profile-screening boundaries

The current screen function only compares supplied structured values against a small set of explicit age/residence rules with source IDs and locations. Missing values and unknown products produce unknown outcomes. Health conditions, goals, occupation, dependents, and budget do not currently create screening findings. This is a rule-consistency check, not extraction, suitability, coverage, underwriting approval, purchase advice, or final eligibility. The Streamlit app does not present screening results; its About and context copy says it cannot establish these outcomes.

**Open boundary gap:** `Profile.age` is documented as the insured-person age, while the Global Care age rule's source location refers to policy-owner issue age. The current model has no separate policy-owner age field, so the screening path cannot safely distinguish those values. The rule thresholds and reviewed profile evaluation data were left unchanged. Before using this check operationally, introduce explicit insured-person and policy-owner age fields, map each source rule to the correct person, obtain reviewer approval for any changed expectations, then rerun the screening evaluation.

## Commands

```powershell
python scripts/analyze_reranker_report.py --output outputs/reranker_error_analysis_v2.json
python scripts/benchmark_reranker_latency.py --device cpu --limit 12 --runs 3 --warmup-queries 1 --output outputs/reranker_latency_v2.json
python -m pytest src/insurag/tests/test_generation_evaluation.py src/insurag/tests/test_screening.py src/insurag/tests/test_screening_personas.py src/insurag/tests/test_screening_boundaries.py tests/test_reranker_evaluation.py
```

The latency command defaults to local model files only. If the pinned weights are not cached, use `--allow-model-download` only when model download access is intended.
