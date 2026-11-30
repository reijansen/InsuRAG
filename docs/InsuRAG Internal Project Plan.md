# InsuRAG Internal Project Plan

## Project summary

InsuRAG is a prototype assistant for explaining and comparing publicly documented insurance products available in the Philippines. It uses a user-provided profile to retrieve relevant passages, screen stated eligibility rules, and produce plain-language answers with citations.

The prototype provides research information. It does not determine underwriting outcomes, calculate quotes, or replace advice from a licensed professional or the insurer.

## Goals

- Help non-experts understand insurance terms and product documents.
- Retrieve evidence from official product, regulatory, and public-program documents.
- Use relevant profile details to surface stated eligibility requirements and potential conflicts.
- Cite the source and location for material product claims.
- Abstain or ask a follow-up when the available evidence cannot support an answer.
- Evaluate retrieval, answer grounding, recommendation quality, and eligibility errors against labeled examples.

## Scope for the prototype

The initial corpus will cover a selected set of Philippine products in health/HMO, life, critical illness, accident, and education categories, along with relevant Insurance Commission and PhilHealth materials. The proposed corpus size is 40–80 documents, subject to source availability and the project schedule.

The system will report premiums only when a source states them. It will not estimate premiums, perform actuarial calculations, collect real people's health profiles, or provide live quotes. Fictional personas will be used for evaluation.

## System flow

1. Receive a question and any profile details the user chooses to provide.
2. Extract supported profile fields, preserving unknown values as unknown.
3. Ask one concise follow-up if a missing field materially affects the requested eligibility screen.
4. Rewrite the request into retrieval queries without adding facts to the profile.
5. Retrieve with BM25 and multilingual dense search; apply only evidence-backed metadata filters.
6. Combine candidate lists and rerank the strongest passages.
7. Generate a plain-language response using retrieved evidence, with citations attached to claims.
8. State uncertainty or abstain when the corpus does not answer the question.

## Work plan

| Phase | Work | Deliverable / exit condition |
|---|---|---|
| 1. Scope and source inventory | Confirm supported product categories; identify official public sources; define source and access-date records. | Corpus inventory with provenance fields and a manageable initial document set. |
| 2. Document ingestion | Parse PDFs and web pages; preserve headings, tables where feasible, and page or section locations; clean repeated headers and footers. | Normalized source text that can be traced back to a document location. |
| 3. Chunking and metadata | Split text into roughly 300–500-token passages with overlap; retain section context; attach verified product metadata. | Versioned chunks and a documented metadata schema. |
| 4. Retrieval baseline | Build BM25 and multilingual dense indexes; measure retrieval against labeled questions. | Repeatable BM25, dense, and hybrid retrieval runs. |
| 5. Profile-aware screening | Extract age, dependents, health conditions, budget, and goal when provided; define missing-field follow-up behavior; filter only on verified rules. | Profile schema and explicit screening behavior for supported fields. |
| 6. Reranking and answer generation | Rerank candidates; generate cited explanations; include eligibility, waiting periods, and exclusions when supported. | Demo responses with inspectable citations and controlled abstention. |
| 7. Evaluation | Build question and persona sets; run planned ablations; inspect high-risk errors manually. | Metrics, error analysis, and documented evaluation procedure. |
| 8. Demo and report | Package the interface, setup notes, corpus provenance, limitations, and results. | Reproducible demonstration and final project report. |

The brief estimates a seven-week semester timeline: source collection in Week 1; preprocessing in Weeks 1–2; indexing in Week 2; profile handling in Week 3; retrieval and reranking in Weeks 3–4; grounded generation in Week 4; evaluation in Weeks 5–6; and demo/report work in Weeks 6–7. Adjust this sequence to the course calendar and team capacity.

## Technical direction

- **Document parsing:** PyMuPDF or pdfplumber for PDFs; BeautifulSoup for permitted web pages.
- **Chunk retrieval:** multilingual BGE-M3 embeddings plus BM25; FAISS or Chroma for vector search.
- **Reranking:** a Hugging Face cross-encoder selected after checking language coverage and hardware needs.
- **Generation:** an instruction-tuned model, local or hosted, selected based on available compute and privacy constraints.
- **Interface:** Streamlit or Gradio.
- **Evaluation:** scikit-learn and pandas; RAGAs may supplement, but not replace, manual review.

Keep retrieval and generation components modular so the planned baselines can be compared on the same corpus and labels.

### Framework decision for implementation

Start with the current Python libraries and a small, explicit pipeline. Revisit a higher-level framework after the BM25 and dense-retrieval baselines are working. Choose one framework only if it reduces implementation work while preserving source IDs, page citations, and the ability to measure each retrieval stage.

| Candidate | Revisit when | Possible use |
|---|---|---|
| [LangChain](https://docs.langchain.com/oss/python/learn) | Connecting model providers, prompts, and retrievers | Reusable integrations and composable RAG steps |
| [LlamaIndex](https://developers.llamaindex.ai/python/framework/understanding/rag/) | Building document-centered indexing and query flows | Ingestion, indexing, retrieval, and citation workflows |
| [Haystack](https://docs.haystack.deepset.ai/docs/pipelines) | Comparing transparent indexing and query pipelines | Connecting retrievers, rankers, and generators as inspectable components |
| [LangGraph](https://docs.langchain.com/oss/python/langgraph/agentic-rag) | Adding branching or stateful conversation logic | Follow-up questions, retrieval retries, and abstention paths |
| [DSPy](https://dspy.ai/current/tutorials/rag/) | After a reviewed evaluation set exists | Testing and optimizing prompts or RAG program behavior |

These are alternatives for later evaluation, not dependencies to install together. Keep document extraction in the existing PyMuPDF and BeautifulSoup workflow unless a framework demonstrates better extraction while retaining reliable page-level provenance.

## Evaluation targets

Prepare 100–150 questions with gold supporting passages and 30–50 fictional personas with document-supported eligible-product labels. Supplementary InsuranceQA examples may be used for general question-answering comparisons when their licensing and fit are confirmed.

Compare:

1. LLM only, without retrieval.
2. BM25 plus generation.
3. Dense retrieval plus generation.
4. Hybrid retrieval with metadata filters plus generation.
5. Hybrid retrieval, metadata filters, reranking, and generation.

Report Recall@k, MRR, and nDCG@k for retrieval; faithfulness and answer relevancy measures for generation; precision@3 and recall@3 for recommendations; correct refusal rate for unsupported questions; and eligibility error rate. Treat any recommendation of a product that conflicts with a clearly stated eligibility rule as a high-priority error. Manually inspect judge-based and automated evaluation outputs.

## Risks and responses

| Risk | Response |
|---|---|
| Source documents are unavailable, outdated, or inconsistent. | Record versions and access dates; prefer current official sources; surface conflicts and uncertainty. |
| Tables or PDF layouts parse incorrectly. | Keep page references; inspect extracted text for key tables and rules; do not infer missing values. |
| Metadata errors cause false eligibility filtering. | Record the supporting source location for each eligibility value and review it before indexing. |
| Retrieved passages omit exceptions or context. | Preserve section headings, retrieve multiple passages, rerank, and test exclusion-focused questions. |
| Generation makes unsupported claims. | Require citations for material claims, check claims against context, and abstain when evidence is inadequate. |
| Evaluation labels encode subjective suitability. | Separate hard eligibility rules from suitability judgments; document label rationale and disagreements. |

## Team operating notes

- Assign an owner to each document source and evaluation artifact.
- Keep corpus provenance and annotation decisions in version control.
- Review eligibility-related changes before updating metadata or labels.
- Use fictional profiles and avoid collecting identifiable personal or medical information.
- Update this plan when scope, timeline, or model constraints change.

## Related document

See [protocol.md](protocol.md) for the repeatable procedures for source collection, document processing, retrieval, response grounding, and evaluation.
