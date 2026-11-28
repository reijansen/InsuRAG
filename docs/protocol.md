# InsuRAG Project Protocol

## 1. Purpose

This protocol defines how the team collects and processes insurance documents, creates evaluation labels, runs the assistant, and reviews its outputs. It is intended to make results traceable and repeatable.

InsuRAG is an academic information prototype. It does not issue insurance decisions, calculate premiums, or replace an insurer or licensed professional.

## 2. Source collection

### Acceptable sources

- Public product brochures, policy contracts, and FAQs published by insurers operating in the Philippines.
- Public Insurance Commission materials relevant to insurance products, regulation, or consumer rights.
- Public PhilHealth materials used to explain relevant public benefits.
- Supplementary datasets such as InsuranceQA only after confirming the source, permitted use, and relevance to the evaluation question.

Prefer the issuing organization's official website. Do not treat a search-result snippet, third-party summary, or chatbot answer as product evidence.

### Provenance record

For every source, record:

- Stable source ID and local filename.
- Document title and issuing organization.
- Product name and category, when applicable.
- Original URL and document version or publication date, when stated.
- Date accessed and date downloaded.
- File type and extraction method.
- Any known superseding document, access issue, or parsing limitation.

Preserve the original public file where project policy allows. Do not silently replace a document with a newer version: add the new version and mark the status of the old one.

## 3. Document processing

1. Assign the source ID before extraction.
2. Extract text from PDFs or permitted web pages and retain page numbers, section headings, and table context where possible.
3. Review extracted content for missing pages, broken reading order, garbled symbols, and table extraction errors.
4. Clean repeated headers and footers without removing qualifications, footnotes, definitions, or exceptions.
5. Split text into approximately 300–500-token chunks with overlap. Keep a section title or a short context heading with each chunk.
6. Store chunk text with source ID, page or section, document version, and verified product metadata.
7. Exclude or flag chunks whose extraction is too incomplete to support a reliable citation.

Keep the raw document, normalized text, and chunk output distinguishable. Record the parsing and chunking configuration used for each index build.

## 4. Metadata and eligibility rules

Use only values stated in a source or independently verified against a cited source passage. Store unknown values as unknown; do not fill gaps with estimates.

Suggested product metadata:

| Field | Meaning |
|---|---|
| `source_id` | Provenance record for the supporting document. |
| `product_name` | Name as written in the source. |
| `insurer` | Issuing insurer or organization. |
| `product_type` | Health/HMO, life, critical illness, accident, education, or another documented category. |
| `entry_age_min`, `entry_age_max` | Explicit entry-age bounds, including whether each bound is inclusive when stated. |
| `waiting_period` | Stated waiting period and the coverage or condition it applies to. |
| `exclusions` | Source-backed exclusions or pre-existing-condition language. |
| `premium_text` | Premium information exactly as documented, with its conditions and date context. |
| `effective_date` | Effective or publication date when stated. |
| `location` | Page, section, or table location supporting each value. |

Do not use a single metadata value to flatten conditions that vary by age, benefit, rider, or underwriting outcome. A metadata filter may remove a product only when an explicit rule in a current source makes the user-provided profile ineligible. If the rule is unclear or conditional, return the evidence for review and describe the uncertainty.

## 5. Profile handling

Extract only fields relevant to the current request and supported by the user's message:

- Age.
- Occupation, if relevant to a stated product rule.
- Dependents.
- Health conditions volunteered by the user.
- Monthly budget, if provided.
- Coverage goal.

Represent absent or ambiguous values as unknown. Do not infer a diagnosis, income, risk class, eligibility, or budget from occupation or other indirect clues. Ask one concise follow-up only when the missing information changes retrieval or a requested eligibility screen. Do not ask for identifying information.

Treat profile details as sensitive. Use fictional personas in stored evaluation data. If the interface retains conversation state, document what it stores and for how long.

## 6. Retrieval and answer procedure

1. Convert the user request into search queries that preserve its intent and stated profile facts.
2. Run BM25 and multilingual dense retrieval over the same versioned chunk set.
3. Combine candidates with a documented score-combination method and apply only verified metadata filters.
4. Rerank the candidate passages with a documented cross-encoder and configuration.
5. Give the generator the selected passages with source IDs and locations.
6. Ask it to answer in plain language, distinguish documented facts from unknowns, and cite each material product claim.
7. Include eligibility requirements, waiting periods, and exclusions when retrieved evidence supports them and they are relevant to the question.
8. If evidence is missing, conflicting, outdated, or too ambiguous, state that limitation and abstain from the unsupported conclusion.
9. Include the project disclaimer that the output is informational and should be confirmed with the insurer or a licensed professional.

The assistant must not claim that a user is approved, covered, or guaranteed to qualify unless an authoritative source establishes that exact conclusion for the user's circumstances. Product documents often leave final eligibility to underwriting; report that distinction when the source says so.

## 7. Citation and response review

A citation must resolve to a collected source and a page, section, or other usable location. Check that it supports the adjacent claim, not merely that it mentions the product.

Review responses for:

- Unsupported benefits, prices, eligibility statements, or comparisons.
- Missing qualifications, exceptions, exclusions, or waiting periods.
- Conflicts between source versions.
- Overconfident language where the source is silent or conditional.
- A recommendation that violates an explicit age or other eligibility condition.

Record failures with the question, corpus/index version, retrieved evidence, response, error category, and severity. Do not store real user health details in the failure log.

## 8. Evaluation data and labeling

### Questions

Create 100–150 questions spanning general insurance concepts, document-specific facts, exclusions, waiting periods, and questions that the corpus cannot answer. For each answerable question, label at least one supporting passage and its source location. Mark unanswerable questions explicitly.

### Fictional personas

Create 30–50 fictional personas with only the profile fields needed for the task. Label products as:

- **Eligible by stated rules:** available evidence does not conflict with explicit eligibility requirements.
- **Ineligible by stated rules:** a cited rule directly conflicts with a persona fact.
- **Unknown or conditional:** available sources do not settle eligibility, or underwriting/other conditions remain.

Keep suitability judgments separate from eligibility labels. Record the source and rationale for every label. Do not count “unknown or conditional” as eligible merely because no exclusion was found.

### Label review

Have a second team member review eligibility labels and high-risk question labels against the cited source. Resolve disagreements by documenting the source interpretation; retain unresolved cases as ambiguous rather than forcing a label.

## 9. Experiments and metrics

Run the same evaluation examples and corpus version for each system:

1. LLM only.
2. BM25 plus LLM.
3. Dense retrieval plus LLM.
4. Hybrid retrieval plus metadata filtering and LLM.
5. Hybrid retrieval, metadata filtering, reranking, and LLM.

Record model names and versions, prompts, chunking and retrieval settings, reranker settings, index version, and random seeds when applicable.

Report:

- **Retrieval:** Recall@k, MRR, and nDCG@k against labeled supporting passages.
- **Generation:** faithfulness, answer relevancy, and context precision; manually review a sample because automated judges can be wrong.
- **Recommendations:** precision@3 and recall@3 against persona product labels, keeping unknown/conditional labels visible in analysis.
- **Eligibility safety:** eligibility error rate for recommendations that conflict with explicit source rules.
- **Abstention:** correct refusal rate on questions marked unanswerable.
- **User feedback:** if conducted, report the number of participants and the clarity/usefulness questions used.

Report denominators and treatment of ambiguous labels with every metric. Do not collapse eligibility error into a general answer-quality score.

## 10. Release and change control

For each demo or evaluation run, retain a manifest linking source versions, extracted files, chunk/index build, model and prompt settings, and evaluation data version. When a product document changes, reprocess affected chunks and rerun relevant eligibility questions and personas.

Before presenting results, verify a sample of citations and all observed eligibility errors. State corpus coverage limits and known extraction problems in the demo and report.
