# InsuRAG

InsuRAG is a course project exploring a retrieval-augmented assistant for explaining selected Philippine insurance products and related public benefits. The planned system retrieves source passages, screens only explicitly documented eligibility rules, and cites evidence in its answers.

The prototype is for research and education. It does not determine underwriting decisions, confirm coverage, calculate premiums, or replace advice from a licensed professional.

**Course:** CMSC 197 (Special Topics: Natural Language Processing)  
**Team members:** Junel Arellano, Rei Jansen Buerom, Julia Louise Contreras

## Project documents

- [Internal project plan](docs/InsuRAG%20Internal%20Project%20Plan.md) describes scope, milestones, system design, and evaluation goals.
- [Project protocol](docs/protocol.md) describes source collection, processing, profile handling, retrieval, and evaluation procedures.

## Current status

The repository contains the project structure, initial source corpus, FAQ and PhilHealth processing scripts, and fictional personas. The reusable retrieval pipeline, index builder, evaluation runner, and demo application have not been implemented yet.

The four product PDFs are primers. The corpus still needs complete policy wording and supporting product materials before it can support reliable product comparisons or eligibility screening.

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

## Known limits

- Product primers do not replace full policy contracts, benefit schedules, or underwriting guides.
- The selected PhilHealth case-rate records cover only a few persona scenarios. Confirm rates against current official sources before relying on them.
- Product eligibility may depend on underwriting and conditions not represented in the current data.
- There is no runnable assistant or Streamlit entry point yet.
