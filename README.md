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

The repository contains the current source corpus, FAQ and PhilHealth processing scripts, fictional personas, and draft evaluation materials. The reusable retrieval pipeline, index builder, evaluation runner, and demo application have not been implemented yet.

The four product PDFs are primers, not complete contracts. The future assistant may answer only what its indexed sources support. It can surface products whose documented features or stated rules appear relevant to a user-provided profile, with citations and qualifications; it must not tell users what to buy or claim definitive suitability, coverage, approval, or eligibility. Missing contract terms and other gaps should lead to a clear limitation or abstention, not an inferred answer.

## Repository map

```text
app/                  Planned Streamlit demo
data/
  annotations/        Fictional personas and evaluation labels
  processed/          Collected FAQ data and extracted PhilHealth text
  raw/
    philhealth/       Benefit snapshots, circulars, and selected case-rate records
    products/         Four scoped product primers
    regulatory/       Philippine insurance and health laws
docs/                 Project plan and protocol
indexes/              Planned generated retrieval indexes
outputs/              Planned evaluation results and reports
scripts/              FAQ fetcher and PhilHealth text processor
src/insurag/          Planned reusable ingestion, profile, retrieval, and generation code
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

## Planned system flow

1. Extract text from source PDFs and web pages while retaining page or section locations.
2. Split text into passages and attach source IDs, locations, versions, and verified product metadata.
3. Compare BM25 keyword retrieval with multilingual dense retrieval, then test hybrid retrieval and reranking.
4. Generate answers from retrieved passages, cite material claims, and state when evidence is missing or conflicting.
5. Evaluate retrieval quality, answer grounding, eligibility errors, and abstention using reviewed questions and fictional personas.

See the [project protocol](docs/protocol.md) for the intended procedure and evaluation measures. These pipeline steps are planned; corresponding end-to-end commands are not available yet.

## Data and privacy

Use public source documents and fictional personas. Do not add identifiable customer information or real medical profiles. Record each source's title, URL, version or publication date, access date, local filename, and known limitations. Check redistribution terms before committing source documents.

## Current scope and limits

- The answer corpus is limited to the four product primers, collected FAQ dataset, selected Philippine laws, and selected PhilHealth material listed under `data/`. It does not include full product contracts or every referenced schedule, rider, annex, form, premium table, or underwriting guide.
- The selected PhilHealth case-rate records cover only specific scenarios; they are not a complete case-rate database. State their source dates and limitations.
- Product eligibility may depend on underwriting and contract conditions not represented in the corpus. A profile match is informational and does not establish approval, coverage, or suitability.
- If a detail is absent, conflicting, incomplete, or time-sensitive, the assistant should say what the corpus does and does not establish and abstain from unsupported conclusions.
- There is no runnable assistant or Streamlit entry point yet.
