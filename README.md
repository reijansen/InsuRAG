# InsuRAG

InsuRAG is a course project exploring a retrieval-augmented assistant for explaining the insurance products and public-benefit materials currently collected in this repository. The planned system retrieves source passages, screens only explicitly documented eligibility rules, and cites evidence in its answers. Its corpus is intentionally limited to the current data; unpublished internal documents are not a project dependency.

The prototype is for research and education. It does not determine underwriting decisions, confirm coverage, calculate premiums, or replace advice from a licensed professional.

**Course:** CMSC 197 (Special Topics: Natural Language Processing)  
**Team members:** Junel Arellano, Rei Jansen Buerom, Julia Louise Contreras

## Project documents

- [Internal project plan](docs/InsuRAG%20Internal%20Project%20Plan.md) describes scope, milestones, system design, and evaluation goals.
- [UI/UX direction](docs/ui_ux_direction.md) records the selected interaction model, evidence presentation, visual direction, and interface requirements.
- [Next steps and task ownership](docs/next_steps.md) lists the agreed developer assignments, deliverables, libraries, and deployment direction.
- [Project protocol](docs/protocol.md) describes source collection, processing, profile handling, retrieval, and evaluation procedures.
- [Corpus freeze record](data/corpus_freeze.json) identifies the fixed baseline sources, their checksums, and known extraction limits.

## Current status

The repository contains a frozen, token-aware chunk corpus; BM25, dense, and hybrid retrieval implementations; reviewed retrieval evaluation data; grounded generation, and a runnable Streamlit demo that connects retrieval to claim verification and citation validation.

The four product PDFs are primers, not complete contracts. The future assistant may answer only what its indexed sources support. It can surface products whose documented features or stated rules appear relevant to a user-provided profile, with citations and qualifications; it must not tell users what to buy or claim definitive suitability, coverage, approval, or eligibility. Missing contract terms and other gaps should lead to a clear limitation or abstention, not an inferred answer.

## Repository map

```text
app/                  Streamlit demo and cached runtime setup
data/
  annotations/        Fictional personas and reviewed retrieval/generation evaluation sets
  processed/          Extracted source data and frozen token-aware chunks
  raw/
    philhealth/       Benefit snapshots, circulars, and selected case-rate records
    products/         Four scoped product primers
    regulatory/       Philippine insurance and health laws
docs/                 Project plan and protocol
indexes/              Generated retrieval indexes, when used
outputs/              Evaluation results and reports
scripts/              Corpus processing, validation, evaluation, and benchmark scripts
src/insurag/          Ingestion, profile screening, retrieval, generation, and query orchestration
requirements.txt      Python dependencies
```

## Setup

Use Python 3.11 or newer. From the repository root, create an environment and install the project dependencies.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The dense retrieval libraries download model weights the first time a model is used. Hosted generation also requires an API key for the selected provider. Keep credentials in a local `.env` file and do not commit it.

### Run the question-answering demo

Copy `.env.example` to `.env`, set an LLM provider/model and API key, then launch:

```powershell
Copy-Item .env.example .env
# Edit .env and set OPENAI_MODEL and OPENAI_API_KEY (or configure Gemini).
python -m streamlit run app/streamlit_app.py
```

The first dense or hybrid query may download the pinned embedding model. For an offline run, set `INSURAG_LOCAL_FILES_ONLY=1` after caching the model. See [the app guide](app/README.md) for settings, behavior, and tests.

## Data workflows

### Extract the collected corpus

PyMuPDF extracts PDF text by page. BeautifulSoup extracts readable text from the saved PhilHealth HTML snapshots. Each output record keeps its source ID and source location.

```powershell
python scripts/extract_corpus.py
```

Output: `data/processed/corpus/`, with PDF and HTML JSON records plus `extraction_manifest.json`. The extractor records empty-text sources for review; it does not run OCR on scanned pages.

### Refresh the FAQ dataset

The fetcher retrieves the public FAQ page, extracts six categories, and removes brand-name references from the question and answer text.

```powershell
python scripts/fetch_faqs.py
```

Output: `data/processed/faqs.json`.

### Regenerate PhilHealth text

The processor converts the saved benefits and circular-index HTML pages and circular PDFs into searchable text. It requires PyMuPDF, which is included in `requirements.txt`.

```powershell
python scripts/process_philhealth_data.py
```

Output: `data/processed/philhealth/`, including page-marked text for the circular PDFs and a processing manifest.

### Review source records

- `data/raw/product_sources.json` records the four product primer sources.
- `data/raw/regulatory/regulatory_sources.json` records the collected legislation.
- `data/raw/faq_source.json` records FAQ source information and refresh instructions.
- `data/raw/philhealth/sources.json` lists public benefit sources. `data/raw/philhealth/case_rates.json` contains selected records tied to persona scenarios, not a complete case-rate database.

Check source dates, caveats, and extraction quality before using a passage to support an answer. Keep raw files unchanged and store cleaned or extracted versions under `data/processed/`.

## Retrieval evaluation

Validate the reviewed retrieval set and its independent review record before benchmarking:

```powershell
python scripts/validate_eval_set.py --review-record data/annotations/eval_set_review_record.json
```

Run the controlled BM25, dense, and hybrid comparison against the frozen corpus and reviewed questions:

```powershell
python scripts/compare_retrieval.py `
  --questions data/annotations/eval_set.json `
  --review-record data/annotations/eval_set_review_record.json `
  --corpus data/processed/chunks/corpus_chunks.jsonl `
  --freeze data/corpus_freeze.json `
  --top-k 5 `
  --output outputs/controlled_retrieval_comparison.json
```

The script prints macro-averaged Recall@5, MRR, and nDCG@5 by answerability, plus per-question evidence ranks and retrieval diagnostics, and writes a machine-readable report without full passage text. Keep the question set, corpus freeze, top-k, dense model name/revision, and other retrieval settings unchanged when comparing runs. Use `--device cpu` for a CPU run, or `--local-files-only` when the configured dense model is already cached. The legacy chunk-location map is used to map reviewed page-level relevance labels onto current chunks; evaluation annotations and relevance judgments should remain unchanged. See [retrieval evaluation methodology and diagnostics](docs/retrieval_evaluation.md) for metric interpretation, subgroup limits, unanswerable handling, and a reproducible controlled-run command.

The expanded 100-question evaluation set in `data/annotations/eval_set_v2_draft.json` and 52 profile-screening cases in `data/annotations/profile_screening_eval_v1_draft.json` have been reviewed by Jansen and independently reviewed by Julia. Validate with `python scripts/validate_eval_set_v2.py`; run the separate structured screening check with `python scripts/evaluate_profile_screening.py`. Controlled BM25, dense, hybrid, and hybrid-plus-reranker reports are in the local ignored `outputs/` directory. Results and limits are documented in [evaluation expansion and reranking](docs/evaluation_expansion_and_reranking.md). Reranking is experimental and is not integrated into the application.

## System flow

1. Extract text from source PDFs and web pages while retaining page or section locations.
2. Build token-aware chunks with source IDs, locations, versions, and metadata.
3. Compare BM25 keyword retrieval, multilingual dense retrieval, and hybrid retrieval using the reviewed evaluation set.
4. Generate answers from retrieved passages, validate citations and evidence, and state when evidence is missing or conflicting.
5. Evaluate retrieval quality, answer grounding, eligibility errors, and abstention using reviewed questions and fictional personas.

See the [project protocol](docs/protocol.md) for evaluation procedures and measures. Retrieval metrics are comparative diagnostics; do not claim an improvement unless runs use the same reviewed question set, corpus freeze, and retrieval settings.

## Data and privacy

Use public source documents and fictional personas. Do not add identifiable customer information or real medical profiles. Record each source's title, URL, version or publication date, access date, local filename, and known limitations. Check redistribution terms before committing source documents.

## Current scope and limits

- The answer corpus is limited to the four product primers, collected FAQ dataset, selected Philippine laws, and selected PhilHealth material listed under `data/`. It does not include full product contracts or every referenced schedule, rider, annex, form, premium table, or underwriting guide.
- The selected PhilHealth case-rate records cover only specific scenarios; they are not a complete case-rate database. State their source dates and limitations.
- Product eligibility may depend on underwriting and contract conditions not represented in the corpus. A profile match is informational and does not establish approval, coverage, or suitability.
- If a detail is absent, conflicting, incomplete, or time-sensitive, the assistant should say what the corpus does and does not establish and abstain from unsupported conclusions.
- The Streamlit demo is informational and only covers the frozen local corpus. The current answer-level evaluation file is a draft; no human-reviewed answer-level quality metrics are reported.
