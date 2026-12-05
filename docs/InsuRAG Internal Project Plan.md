# InsuRAG Internal Project Plan

## Project summary

InsuRAG is an academic RAG prototype that answers questions using the materials already collected in this repository: four product primers, a six-category FAQ dataset, selected Philippine insurance and health laws, and selected PhilHealth materials. The scope is intentionally limited to this corpus. The project does not depend on access to unpublished internal documents.

The assistant may use a fictional or user-provided profile to explain which documented product facts appear relevant and which products may be worth exploring. It must describe this as an evidence-based starting point, not a personalized financial recommendation, coverage determination, underwriting decision, or guarantee of eligibility.

## Goals

- Explain general insurance concepts represented in the FAQ corpus.
- Answer product-specific questions from the four primers with citations to page or section.
- Surface stated eligibility rules, waiting periods, exclusions, premium examples, and application or claims details when the corpus contains them.
- Use profile facts only to find relevant passages and identify apparent matches or conflicts with explicit rules.
- Present potentially relevant products as options to explore, explain the evidence and uncertainty, and leave the choice to the user.
- Explain selected public-law and PhilHealth material within the limits of the collected sources.
- Abstain from unsupported conclusions and disclose missing, conflicting, incomplete, or time-sensitive evidence.
- Evaluate retrieval, grounded answers, profile screening, and safe abstention using reviewed examples.

## Corpus boundary

The corpus is limited to files currently in `data/raw/` and `data/processed/`, together with the related annotations. It includes:

- Product primers for iProtect, Abundance, Wealth Assure Plus, and Global Care.
- The collected six-category FAQ dataset.
- Collected Philippine insurance and health legislation.
- PhilHealth benefit and circular material, plus selected case-rate records for specific scenarios.
- Fictional personas and draft evaluation examples.

The corpus does not contain complete policy contracts and all referenced annexes, riders, schedules, application forms, internal underwriting manuals, full premium tables, or a complete PhilHealth case-rate database. These omissions define answer boundaries; obtaining internal documents is not a project prerequisite. Do not infer missing terms. If a question needs unavailable evidence, say so and direct the user to the current authoritative document or qualified representative.

## Supported user experience

The planned assistant can answer direct factual questions and can use profile details to organize relevant evidence. It may say that a product's documented age range appears to include a stated age, or that a stated goal aligns with a described benefit. It should show the supporting evidence and any conditions that remain unresolved.

It must not tell a user that they should buy a policy, that a product is definitively suitable, that they are approved or covered, or that a claim will be paid. It must not estimate an unlisted premium or fill gaps using general industry knowledge. A question about an absent term should receive an explicit “not established by the materials available here” response.

## System flow

1. Receive a question and only the profile details the user chooses to provide.
2. Extract relevant fields while preserving unknown values as unknown.
3. Retrieve from the current, versioned corpus; do not search outside it during answer generation.
4. Apply only explicit, source-backed filters, and treat unresolved underwriting or missing terms as conditional.
5. Generate a plain-language response with citations for material claims.
6. If discussing potentially relevant products, explain why each surfaced and what the evidence does not establish.
7. State uncertainty or abstain when available evidence is missing, conflicting, incomplete, or out of date.

## Work plan

| Phase | Work | Deliverable / exit condition |
|---|---|---|
| 1. Corpus inventory | Record current sources, provenance, limitations, and supported question types. | Reviewed manifest and corpus coverage note. |
| 2. Ingestion | Extract text from collected PDFs and web snapshots while retaining page or section locations; inspect extraction quality. | Traceable normalized text. |
| 3. Chunking and metadata | Create context-preserving chunks and attach verified source metadata. | Versioned chunk set. |
| 4. Retrieval baseline | Build BM25 and multilingual dense retrieval over the same current corpus. | Repeatable retrieval runs. |
| 5. Profile screening | Use only volunteered facts and explicit documented rules; represent unresolved cases as conditional. | Documented screening behavior. |
| 6. Answer generation | Generate cited explanations, limited product discovery, and safe abstentions. | Demo responses with inspectable evidence. |
| 7. Evaluation | Review answerable, conflicting, profile-based, and unsupported questions against collected evidence. | Metrics and error analysis. |
| 8. Demo and report | Document actual corpus coverage, limitations, setup, and results. | Reproducible demonstration and report. |

## Technical direction

- **Document parsing:** PyMuPDF or pdfplumber for PDFs; BeautifulSoup for permitted web snapshots.
- **Retrieval:** compare BM25 and multilingual dense retrieval, then hybrid retrieval.
- **Reranking:** use a cross-encoder only if supported by language coverage and available hardware.
- **Generation:** select an instruction-tuned model based on compute and privacy constraints.
- **Interface:** Streamlit or Gradio.
- **Evaluation:** scikit-learn and pandas; automated RAG metrics may supplement manual review.

Keep retrieval and generation modular so baselines use the same corpus and labels. Do not expand the corpus implicitly through model knowledge or live web search.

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

## Evaluation

Build a manageable, reviewed question set from the actual corpus. Include direct facts, product comparisons that the source supports, profile scenarios, source conflicts, time-sensitive facts, and questions the corpus cannot answer. Label supporting passages and locations for answerable questions; explicitly mark abstention cases. Persona labels are evaluation targets, not endorsements or purchase advice. Keep “eligible by stated rules,” “ineligible by stated rules,” and “unknown or conditional” distinct from suitability.

Compare LLM-only, BM25, dense, hybrid, and hybrid-plus-reranking approaches where feasible. Report retrieval metrics, grounding and citation review, correct abstention, and errors that contradict explicit eligibility rules. Do not report recommendation precision as if it measured financial suitability.

## Risks and responses

| Risk | Response |
|---|---|
| Primers omit contract terms or contain conflicting statements. | Cite the primer, disclose the gap or conflict, and abstain from a definitive answer. |
| Sources may be stale or have unclear dates. | Preserve provenance and dates; flag time-sensitive values for confirmation. |
| PDF tables or layouts parse incorrectly. | Inspect extracted text and cite source locations; exclude unreliable passages. |
| Profile matching is mistaken for approval or advice. | Use conditional language, show evidence, and avoid definitive suitability or coverage claims. |
| Retrieved passages omit exceptions. | Retrieve contextual passages and review exclusion-focused examples. |
| Model knowledge fills corpus gaps. | Require evidence-backed claims and abstain when the corpus is silent. |

## Team operating notes

- Keep source provenance and annotation decisions in version control.
- Use fictional profiles in stored evaluation data; do not add identifiable customer or medical information.
- Treat any new data as a deliberate corpus change and document its provenance and scope.
- Update this plan when the corpus or project boundaries change.

## Related document

See [protocol.md](protocol.md) for source handling, processing, retrieval, response, and evaluation procedures.
