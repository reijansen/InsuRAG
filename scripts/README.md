# Project scripts

Add runnable entry points for corpus ingestion, index building, and evaluation here. Scripts should call reusable modules from `src/insurag/` rather than duplicate pipeline logic.

`fetch_faqs.py` retrieves the current six-category FAQ page and writes a normalized local dataset to `data/processed/faqs.json`. It removes brand-name references from question and answer text; the source URL remains in the fetch script for refreshes.

`process_philhealth_data.py` converts the downloaded PhilHealth benefits/index pages and circular PDFs to searchable text under `data/processed/philhealth/`, preserving page numbers for PDF citations.
