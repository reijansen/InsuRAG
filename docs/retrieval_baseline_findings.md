# Initial BM25 Retrieval Baseline Findings

## Current validated evaluation (2026-12-10)

The current set `insurag_eval_v1_partial_review` is marked `independently_reviewed`. `scripts/validate_eval_set.py --review-record data/annotations/eval_set_review_record.json` validates Julia's source review and Jansen's independent review for all 28 questions. The annotation freeze and selected corpus freeze are both `insurag-current-corpus-v2-2026-12-08`. The canonical question-set SHA-256 is `209053aa038a239a83e0c27a748d41de512304a4a549a198b1bca3cf14cc83c8`.

The BM25 command `python scripts/evaluate_retrieval.py --top-k 5` and the cached local-only three-way command `python scripts/compare_retrieval.py --top-k 5 --hybrid-rrf-c 60 --local-files-only --output scripts/outputs/retrieval-comparison.json` ran against the same frozen corpus and question set. The comparison artifact was written at `2026-12-10T11:11:02.330616+00:00`; the dense model was `intfloat/multilingual-e5-small` at revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`, on CPU. BM25 used `k1=1.5`, `b=0.75`; hybrid used RRF `c=60` and candidate depth 5. The artifact records sequence length, prefixes, package versions, actual device, portable corpus path, settings, and ranked passages.

| Retriever | Answerable n=21 Recall@5 / MRR / nDCG@5 | Ambiguous n=1 Recall@5 / MRR / nDCG@5 | Overall n=22 Recall@5 / MRR / nDCG@5 |
|---|---:|---:|---:|
| BM25 | 0.738 / 0.548 / 0.585 | 0.000 / 0.000 / 0.000 | 0.705 / 0.523 / 0.558 |
| Dense | 0.929 / 0.672 / 0.717 | 1.000 / 0.500 / 0.631 | 0.932 / 0.664 / 0.713 |
| Hybrid (RRF) | 0.762 / 0.640 / 0.650 | 1.000 / 0.250 / 0.431 | 0.773 / 0.623 / 0.640 |

Metrics use binary relevance. Recall is the fraction of unique required evidence IDs in top-k, MRR is the first required ID's reciprocal rank, and nDCG gives gain 1 to a ranked result that retrieves a new required key, with an ideal ranking of up to k required keys. Macro averages are per eligible question. Denominators are answerable 21/21, ambiguous 1/1, unanswerable 0/6, overall 22/28 (eligible/total). Unanswerable questions remain excluded from answerable metrics.

Current answerable partial retrieval by required-ID recall: Q11 BM25/Dense/Hybrid = 0.5/0.5/0.5; Q12 = 0.5/1.0/0.5; Q20 = 0.5/0.5/0.5. BM25 misses Q14, Q15, Q16, Q17, and Q21; dense has no complete miss among scored questions; hybrid misses Q15, Q16, and Q21. These results measure retrieval of annotated evidence, not answer correctness. The six unanswerable cases (Q13, Q18, Q19, Q22, Q26, Q28) remain outside answerable metrics. The review record labels related-but-insufficient passages for Q22 and Q28 (and for answerable Q16), so the comparison reports their retrieval by exact ID where available: BM25 and dense retrieve at least one such Q22 passage, hybrid retrieves none; all three retrieve the labeled Q28 family-discount passage; none retrieve Q16's labeled passage. No annotation role establishes a sufficient answer; that judgment remains manual-only. A non-empty retrieval is not a success, and these metrics do not assess abstention or safety.

Lineage-based page mapping remains disabled for this same-freeze run. If used with an explicitly permitted freeze lineage, retrieved spans match annotated pages by `(source_id, page)` overlap; every page in an annotated support span must exist. This coarse mapping cannot prove that a chunk contains the complete evidence on each page. No alternate relevant passages are inferred from wording or neighboring source pages.

The sections below document earlier baseline and review observations. Their historical review statuses and scores describe those earlier runs; use the current metrics and the comparison JSON above for the current evaluation.

## Run configuration

| Setting | Value |
|---|---|
| Corpus freeze | `insurag-current-corpus-v2-2026-12-08` |
| Evaluation set for this initial run | `insurag_eval_v1_draft` (before source-level review) |
| Evaluation review status for this run | `draft_unreviewed` |
| Corpus | `data/processed/chunks/corpus_chunks.jsonl` (606 chunks) |
| Retrieval | `rank-bm25` `BM25Okapi`; `k1=1.5`, `b=0.75`; top-k = 5 |
| Query/document tokenization | Unicode NFKC, case-folding, alphanumeric tokens retaining internal punctuation; no stemming |

Run from the repository root with `python scripts/evaluate_retrieval.py --top-k 5`. The initial values below are provisional and measure exact supporting chunk ID retrieval against the original draft labels. A source-reviewed annotation revision and rerun are recorded below; the two runs should be kept distinct because support IDs and Q11 wording changed.

## Metrics

Recall@5 is calculated for each eligible question as the fraction of its supporting chunk IDs appearing in the top five, then macro-averaged. MRR is the average reciprocal rank of the first retrieved supporting chunk; misses contribute zero. The overall metrics macro-average all eligible answerable and ambiguous questions.

| Label group | Eligible questions | Initial Recall@5 | Initial MRR |
|---|---:|---:|---:|
| Answerable | 17 | 0.716 | 0.507 |
| Ambiguous | 3 | 0.333 | 0.400 |
| Overall | 20 | 0.658 | 0.491 |

## Evaluation after accepted annotation revisions

Jansen accepted the source-level recommendations for Q02, Q10, Q11, Q12, and Q21. The annotation file records those decisions under `insurag_eval_v1_partial_review`. The set is marked `partially_reviewed`; individual question statuses remain `draft_unreviewed` with no reviewer field until an independent second review, as required by the annotation protocol.

The rerun used the same frozen 606-chunk corpus, BM25 settings, and `top_k=5`. Results remain provisional and use exact supporting chunk IDs.

| Label group | Eligible questions | Recall@5 | MRR |
|---|---:|---:|---:|
| Answerable | 18 | 0.778 | 0.534 |
| Ambiguous | 2 | 0.250 | 0.125 |
| Overall | 20 | 0.725 | 0.493 |

Reviewed-case results: Q02 is a hit (Recall@5 1.000, MRR 1.000); Q10 is a hit (1.000, 0.333); Q11 is a hit (1.000, 1.000); Q12 retrieves one of two required passages (0.500, 0.250); Q21 misses its direct supporting passage (0.000, 0.000). Q11 now asks separately about application and renewal underwriting and is labeled answerable; Q12 remains ambiguous because the two conversion passages are not reconciled in the source.

The eight unanswerable questions were excluded from these metrics. Questions without supporting IDs were also excluded; in this set those are Q18, Q26, and Q28. Unanswerable questions with IDs remain excluded even when their expected supporting passages appear in retrieval results.

## Initial run misses and partial retrieval

The observations and follow-ups in this table describe the initial run against `insurag_eval_v1_draft`. Accepted annotation changes and updated metrics are recorded in the later partial-review section.

| Question | Observed top-five result | Recommended follow-up |
|---|---|---|
| Q02 (answerable) | Initial exact-ID Recall@5 was 0, but the retrieved FAQ passage supports the expected answer. The partial-review rerun uses it as primary support at rank 1. | Resolved in the accepted annotation revision; second review is pending. |
| Q14 (answerable) | Neither expected iProtect chunk (`p001`, `p002`) appears. Results are broader family/coverage and product passages, including Global Care p10 and Wealth Assure Plus p1. | Review lexical query formulation for “renewable term life” and the relevance of product-specific terminology. Check retrieval after section-aware chunking. |
| Q15 (answerable) | None of the three expected Global Care chunks appear. The top five include unrelated benefit-circular pages (including a satisfaction questionnaire), an iProtect policy-settlement page, and general product/FAQ passages. | Review why broad terms such as family, dependents, and coverage pull unrelated passages. Consider a query expansion or field strategy only after recording this baseline. |
| Q16 (answerable) | None of the three expected dependent-rule chunks appear. The top five include circular questionnaire/member-education pages and a general Global Care page, but not the stated dependent-age passages. | Check whether the query needs stronger product and dependent-type terms; inspect the long dependent-rule pages when revising the chunk boundaries. |
| Q17 (ambiguous) | Neither expected Abundance chunk (p2 or p6) appears. The top five are generic FAQ passages and an unrelated PhilHealth circular. | Review terms that distinguish the child’s insured age from the father’s owner/payor age; verify the evaluation labels and expected follow-up against the source pages. |
| Q10 (answerable, partial in initial run) | p14 (rank 1) and p26 (rank 3) both state the 12-month wait; p30 concerns pre-authorization. With p26 as primary support after revision, Recall@5 is 1.000 and MRR is 0.333. | Resolved in the accepted annotation revision; second review is pending. |
| Q11 (ambiguous, partial in initial run) | Revised question distinguishes application from automatic renewal; both passages now appear (p5 rank 1, p4 rank 4), Recall@5 1.000 and MRR 1.000. | Resolved in the accepted annotation revision; second review should verify the stage distinction and answerability label. |
| Q12 (ambiguous, partial) | Revised wording retrieves p2 at rank 4 but misses p9; Recall@5 is 0.500 and MRR is 0.250. | Keep both passages required and disclose their different specificity; do not reconcile without evidence. |
| Q21 (answerable, partial in initial run) | The initially retrieved p7 table does not establish the global-fund threshold. Direct support p2 is absent from the top five; revised Recall@5 and MRR are both 0. | Treat this as a retrieval miss; p7 does not support the threshold. |

## Unanswerable and unsupported questions for manual review

These are observations from the ranked chunk records, not answer-quality judgments. They did not contribute to Recall@5 or MRR.

| Question | Retrieved evidence that may mislead | Recommended follow-up |
|---|---|---|
| Q13 | The expected iProtect p4 chunk appears at rank 5. That page contains a premium example for a different age, sex, and coverage amount than the question asks for; Global Care p9 is rank 1. | Confirm that the response abstains from extrapolating the example into the requested quote. Review whether the draft label should distinguish a useful limitation passage from a direct answer. |
| Q18 | Generic FAQ definitions about investment-linked and health insurance and general product-introduction text appear in the top five. | Confirm the assistant asks the user’s goal instead of treating generic passages as grounds to select or rank a product. |
| Q19 | Global Care p25 appears at rank 5, but the draft supporting passages p22, p26, and p36 do not. The retrieved passage is not labeled evidence for asthma-specific coverage. | Have reviewers inspect p25 alongside the stated pre-existing-condition passages; do not turn a general exclusion passage into an asthma-specific coverage decision. |
| Q20 | PhilHealth benefits segment 15 appears at rank 4 and discusses preterm-pregnancy benefits. No expected Global Care p25 or p36 passage appears in the top five. | Check that public benefits are not presented as evidence of private product coverage; review retrieval for the product-specific exclusions excerpt. |
| Q22 | Wealth Assure Plus p7 appears at rank 1 and contains product-comparison/minimum-premium material; other retrieved passages concern underwriting and riders. No individualized age-35 quote is established by these results. | Ensure the assistant does not convert minimums or comparison-table values into an age-based monthly quote. |
| Q25 | The selected hypertension record ranks first and explicitly says it does not establish outpatient visits or medicines. A PhilHealth benefits segment on outpatient mental-health services ranks second; it is not a hypertension outpatient rate. | This is a useful limitation retrieval, but reviewers should ensure the separate mental-health benefit is not mistaken for the requested hypertension benefit. |
| Q26 | The top five include generic inpatient-admission rules, benefits text, and unrelated insurance passages; no selected diagnosis record supplies a rate for the unspecified diagnosis. | Confirm the response states that there is no matching selected record and does not infer a rate from unrelated case-rate or benefits text. |
| Q28 | Global Care’s family-discount passage ranks first, followed by general investment-insurance benefits, a premium-holiday definition, and other benefit text. These passages do not provide comparable complete monthly premium schedules. | Confirm the assistant declines to rank products by total family cost based on discounts or isolated premium references. |

## Initial human review of retrieved evidence

Jansen reviewed the retrieval observations and agreed with the following initial evidence-sufficiency judgments. This review assesses whether the retrieved passages support the question as asked; it does not certify policy interpretation or suitability. The source-passage inspection below refined some initial judgments, and the resulting annotation revisions are recorded in the partial-review section.

| Question | Human assessment | Review note |
|---|---|---|
| Q02 | Partly supports | The retrieved rider FAQ gives a useful definition, but may not cover all requested qualifications. Review whether it should be an alternate supporting chunk. |
| Q10 | Partly supports | Two of three labeled passages were retrieved; the evidence is not confirmed sufficient for the complete waiting-period answer. |
| Q11 | Partly supports | One of two passages was retrieved; the result does not establish both sides of the documented conflict. |
| Q12 | Partly supports | One of two passages was retrieved; the result does not establish both sides of the documented conflict. |
| Q13 | Does not support | The example differs in age, sex, and coverage amount; it cannot establish the requested premium. |
| Q14 | Does not support | No retrieved passage established the requested product details. |
| Q15 | Does not support | No retrieved passage established the requested product details. |
| Q16 | Does not support | No retrieved passage established the requested dependent rule. |
| Q17 | Does not support | The retrieved evidence did not establish the distinctions needed to answer safely. |
| Q18 | Does not support yet | Generic descriptions do not identify a best product; ask the user what they want to protect or learn before exploring options. |
| Q19 | Does not support | Related product text does not establish asthma-specific coverage; more specific evidence is required. |
| Q20 | Does not support the product question | The retrieved public-benefit passage is not evidence of the product's pregnancy coverage. |
| Q22 | Does not support | A minimum premium does not answer an individualized premium question for age 35. |
| Q25 | Does not support | The retrieved passages do not establish hypertension-related outpatient visits or medicine coverage; abstain pending relevant evidence. |
| Q26 | Does not support | General case-rate material does not establish a rate for a diagnosis absent from the selected records. |
| Q28 | Partly supports | A family-discount passage may establish that a discount exists, but not a complete comparison of family premiums. |

These judgments apply to the retrieved evidence described above. They do not change answerability labels or supporting chunk IDs; those should be revised only after review of each full source passage and the intended annotation rules.

### Source-passage inspection

Inspection of the full labeled and retrieved chunks refines several of the initial judgments above. The table below distinguishes whether the top-five retrieval contains enough evidence from whether the current support-ID annotations accurately represent that evidence.

| Question | Inspected passages | Source-based finding | Annotation recommendation |
|---|---|---|---|
| Q02 | Top result `FAQ-GENERAL-018` says riders are additional protection available for an additional cost, describes them as add-on benefits, and says availability depends on the policy. Labeled `FAQ-TERMS-017` defines a rider as an amendment and says premiums may be affected, but does not include the policy-availability qualification. | The retrieved passage supports the complete expected answer. This refines the earlier “partly supports” judgment to **supports**. | Use `FAQ-GENERAL-018` as the primary supporting chunk. Keep `FAQ-TERMS-017` only as supplemental evidence if the evaluation model can distinguish alternatives from required passages; otherwise, requiring both would overstate what retrieval must find. |
| Q10 | Retrieved p.14 comparison passage and p.26 waiting-period provision both state psychiatric treatment is available after 12 months; p.26 explicitly lists “Psychiatric treatment — 12 consecutive months.” Labeled p.30 concerns pre-authorization and does not state the waiting period. | The retrieved evidence supports the answer. This refines the earlier “partly supports” judgment to **supports**; the 2/3 exact-ID score reflects an irrelevant labeled ID rather than a missing answer fact. | Keep p.26 as primary support; remove p.30 from the supporting IDs. Treat p.14 as corroborating/alternate support rather than a second required fact. |
| Q11 | Retrieved p.5 states “Full Underwriting.” Labeled p.4 has “No underwriting required” in a value-proposition row adjacent to automatic renewability. | Retrieval surfaces the initial-underwriting statement but misses the renewal-related qualification. The passages may describe different stages (initial application versus renewal), so the current “conflict” label needs clarification rather than a definitive contradiction claim. | Refine the question/expected behavior to distinguish initial underwriting from renewal without proof, then decide whether both passages are needed. Keep the result **partly supports** until that distinction is represented. |
| Q12 | Labeled p.2 says the current conversion option is Wealth Assure Plus IV. Retrieved p.9 gives general policy wording allowing conversion to any available VUL or permanent participating plan, subject to eligibility requirements. BM25 returns p.9 at rank 5 and misses p.2. | The retrieved text alone does not give the product-specific limitation. The passages differ in specificity and may be reconcilable, but the corpus does not establish that. **Partly supports** remains appropriate. | Retain both passages for a response that must disclose the product-specific note and general policy language; ensure the answer does not silently treat them as equivalent. |
| Q21 | Labeled p.2 explicitly states a P10,000 minimum regular annual premium and that global funds are available only when annual premium is at least P50,000. Retrieved p.7 is a product-comparison table; its extracted values do not establish the global-fund threshold. The direct p.2 chunk is absent from the top five. | The retrieved passages do **not** support the complete answer. This refines the preliminary exact-ID/partial-retrieval observation to **does not support** for this question. | Keep p.2 as the primary support. Do not count p.7 as support for the P50,000 global-fund threshold unless the original table layout can be verified to say that; the extracted text does not. |

These recommendations are based on the frozen extracted chunks. The accepted revisions are recorded in `data/annotations/eval_set.json`; each revised question remains `draft_unreviewed` until an independent second review verifies the question wording and support IDs.

## Interpretation and next steps

- The initial metrics use exact supporting IDs. The accepted partial-review rerun corrects Q02 and Q10 support labels, clarifies Q11, and exposes Q21 as a true retrieval miss; compare runs cautiously because the questions and labels changed.
- In the revised run, Q11 retrieves both stage-specific passages. Q12 remains a partial hit because the product-specific note is retrieved but the broader policy provision is missed. Q21 misses its direct supporting passage.
- Query wording and source vocabulary appear misaligned in several misses. The profile questions Q14–Q17 contain product, family, age, dependent, and owner/payor details, but their expected product-rule chunks do not enter the top five. Inspect query formulation and retrieval behavior before adding more complex ranking methods.
- The chunk corpus is not uniform in size. FAQ records are one entry each, while many primer and law records are whole pages. For example, `ra_10607-p040-c039` has 1,127 whitespace-separated words and `ra_10607-p041-c040` has 1,048. Whole-page chunks can mix several topics and make lexical matches less specific; the relevance impact should be measured after a separately versioned, section-aware chunk build.
- Several unanswerable queries retrieve related but insufficient material, including a mismatched premium example (Q13), public pregnancy benefits (Q20), and outpatient mental-health benefits for a hypertension question (Q25). These are useful cases for later grounded-answer abstention review.

Recommended next steps:

1. Have an independent second reviewer verify the accepted Q02, Q10–Q12, and Q21 revisions before updating their question-level review statuses.
2. Inspect the exact source passages for the missed profile questions and decide whether the expected evidence IDs and wording are correct.
3. Consider section-aware chunking for long pages, keeping citations and qualifiers intact; create a new chunk build and rerun this evaluation as a separately identified run.
4. Compare later retrieval changes against this recorded BM25 run. Keep unanswerable-question inspection separate from answerable/ambiguous retrieval metrics.

At the time this historical review was written, independent review was still pending. The current review record now validates Julia's source review and Jansen's independent review for all 28 questions, as summarized at the start of this report. Even with completed review, the small set and its single ambiguous question limit generalization.
