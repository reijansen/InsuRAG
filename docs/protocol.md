# InsuRAG Project Protocol

## 1. Purpose and scope

This protocol governs the current InsuRAG corpus and its evaluation. The assistant is an academic information prototype. It does not determine underwriting outcomes, confirm coverage, calculate quotes, or replace advice from a licensed professional.

The answer corpus is limited to collected files in `data/raw/` and `data/processed/`: four product primers, a six-category FAQ dataset, selected Philippine insurance and health laws, and selected PhilHealth benefits, circulars, and case-rate records. The system must not depend on unpublished internal documents. Missing materials are answer limits, not assumptions to fill.

The assistant may use a profile to surface products whose documented features or stated rules appear relevant. It must present them as options a user may explore, explain the evidence and uncertainties, and avoid telling the user what to buy or asserting definite suitability, coverage, approval, or eligibility.

## 2. Source handling

Use the collected corpus for answers. Do not supplement an answer with model memory, search snippets, third-party summaries, or live web results. If a requested fact is not established by the corpus, say so and abstain from that conclusion. A future corpus addition requires an explicit update with source provenance and limitations; internal documents are not a prerequisite.

For each source, retain or record:

- Stable source ID and local filename.
- Title, issuing organization, product/category where applicable, and original URL or source reference.
- Version/publication date and access/download date when known.
- File type, extraction method, and known parsing limitations.
- Superseding-source information, where known.

Do not silently replace an older source. Keep versions distinguishable and flag potentially outdated content. Check redistribution terms before committing source files.

## 3. Document processing

Use the shared [chunk JSONL schema and citation contract](../src/insurag/ingestion/README.md) for implementation. The initial chunking baseline is approximately 350 tokens with 50 tokens of overlap; record settings in the build manifest and evaluate them. Store output at `data/processed/chunks/corpus_chunks.jsonl`. Retrieval and answer generation must preserve the chunk ID, source ID, and location so the UI can render citations from source metadata.

1. Assign a source ID before extraction.
2. Extract PDF or web snapshot text while retaining page numbers, section headings, and table context where possible.
3. Review for missing pages, broken reading order, garbled symbols, and table extraction errors.
4. Clean repeated headers and footers without removing qualifications, footnotes, definitions, or exceptions.
5. Split text into approximately 300–500-token chunks with overlap and section context.
6. Store source ID, page/section, document version, and verified metadata with each chunk.
7. Exclude or flag text too incomplete to support reliable citation.

Keep raw documents, normalized text, and chunk outputs distinguishable. Record parser and chunking settings for each index build.

## 4. Metadata and profile screening

Use only values stated in collected source passages. Keep unknown values unknown; do not estimate or import unstated rules. Do not flatten conditions that vary by age, benefit, rider, or underwriting outcome.

Suggested metadata includes `source_id`, `product_name`, `product_type`, stated age bounds, waiting periods, exclusions, exact premium text with conditions, source date, and page/section location. Every eligibility value must have a traceable source location.

Extract only profile facts the user provides and that matter to the request: age, dependents, relevant occupation, volunteered health conditions, budget, and coverage goal. Do not infer diagnosis, income, risk class, or eligibility. Keep missing or ambiguous facts unknown. Ask one concise follow-up only if the missing fact changes the requested retrieval or stated-rule screen. Do not ask for identifying information.

An explicit rule may identify a conflict with a provided profile, but apparent age or feature fit is not approval. When rules are conditional, missing, or delegated to underwriting, report the condition and mark the result unknown/conditional.

## 5. Retrieval and answer procedure

1. Convert the request into retrieval queries that preserve the user's intent and stated profile facts.
2. Run BM25 and multilingual dense retrieval over the same versioned corpus.
3. Combine candidates using a documented method and apply only verified, source-backed metadata filters.
4. Rerank candidates with a documented cross-encoder and configuration when available.
5. Provide the generator with selected passages, source IDs, and locations.
6. Answer in plain language and cite each material claim to the collected corpus.
7. Include relevant eligibility rules, waiting periods, exclusions, dates, and qualifications when supported.
8. For profile-based product discovery, explain why each option surfaced and what the evidence cannot establish. Do not phrase output as a purchase instruction or definitive suitability judgment.
9. If evidence is missing, conflicting, incomplete, outdated, or ambiguous, state the limitation and abstain from the unsupported conclusion.
10. Include the project disclaimer that answers are informational and should be confirmed using current authoritative terms or with a qualified professional.

Do not estimate premiums, infer claim outcomes, or state that a user is approved, covered, or guaranteed to qualify. Do not present selected PhilHealth case rates as a complete schedule or as a private-policy benefit.

## 6. Citation and response review

A citation must resolve to a collected source and usable page, section, or record location, and must support the adjacent claim.

Review responses for:

- Unsupported benefits, prices, eligibility statements, or comparisons.
- Missing qualifications, exceptions, exclusions, and waiting periods.
- Source conflicts, dates, and extraction errors.
- Overconfident language where the source is silent or conditional.
- Product suggestions that contradict an explicit rule or imply guaranteed suitability.
- Claims that rely on information outside the indexed corpus.

Record failures with question, corpus/index version, retrieved evidence, response, error category, and severity. Never store real user health details in the failure log.

## 7. Evaluation data and labeling

Build a reviewed question set sized to the project schedule and actual corpus. Include general concepts, product facts, exclusions, waiting periods, profile-based exploration, conflicts, time-sensitive facts, and unsupported questions. Label supporting passages and source locations for answerable questions; mark unanswerable questions explicitly. Correct abstention is expected when the corpus lacks evidence.

Use fictional personas with only necessary profile fields. Label product status as:

- **Eligible by stated rules:** available explicit rules do not conflict with the persona facts.
- **Ineligible by stated rules:** a cited rule directly conflicts with a persona fact.
- **Unknown or conditional:** the corpus does not settle the case or underwriting/other conditions remain.

Keep these labels separate from suitability and purchase decisions. Persona labels are evaluation targets, not endorsements. Record source, rationale, and review status. Have a second team member review eligibility and other high-risk labels; retain unresolved cases as ambiguous.

## 8. Experiments and metrics

Where feasible, compare LLM-only, BM25, dense, hybrid, and hybrid-plus-reranking approaches on the same corpus and examples. Record model/version, prompt, chunking and retrieval settings, reranker, index version, and random seeds.

Report retrieval Recall@k, MRR, and nDCG@k; grounding, citation, and answer review; profile-discovery precision@3/recall@3 against the documented persona labels; eligibility errors against explicit rules; and correct abstention on unanswerable questions. Profile metrics measure consistency with the corpus, not financial suitability. Report denominators and treatment of ambiguous labels.

## 9. Release and change control

For each demo or evaluation run, retain a manifest linking source versions, extracted files, chunk/index build, model and prompt settings, and evaluation data version. A deliberate corpus change requires updating provenance and limitations and rerunning affected questions and personas. State corpus coverage and known extraction problems in the demo and report.
