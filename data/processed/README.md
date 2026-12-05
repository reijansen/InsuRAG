# Processed data

Store extracted text, cleaned documents, and chunk records generated from `data/raw/` here. Preserve source IDs and page or section locations so every chunk can be traced to its source.

For the frozen baseline, use `corpus/` as the canonical page-level extraction, plus `faqs.json` and the curated `data/raw/philhealth/case_rates.json`. Files under `philhealth/` are secondary derived text and duplicate some material in `corpus/`; do not index both representations at once. See [`../corpus_freeze.json`](../corpus_freeze.json) for the fixed inputs and hashes.

Record the parser and chunking configuration used to create each dataset version. These generated artifacts may be excluded from version control when they can be reproduced from the source files.

Run `python scripts/extract_corpus.py` to create structured, page-numbered JSON records for product and regulatory PDFs, PhilHealth circular PDFs, and saved PhilHealth HTML pages under `corpus/`. The script writes `corpus/extraction_manifest.json` with source and extraction details. FAQ records are already structured in `faqs.json`; selected case-rate records remain in `data/raw/philhealth/case_rates.json`.
