# Project scripts

Scripts in this directory collect and preprocess the current source corpus. As the reusable pipeline is implemented, move shared processing logic into `src/insurag/` rather than duplicating it across scripts.

`extract_corpus.py` uses PyMuPDF to extract page-numbered text from product primers, regulatory PDFs, and PhilHealth circulars. It uses BeautifulSoup to extract readable text from saved PhilHealth HTML snapshots. Outputs are JSON records under `data/processed/corpus/`, with source IDs, filenames, page numbers, and an extraction manifest.

`fetch_faqs.py` retrieves the current six-category FAQ page and writes a normalized local dataset to `data/processed/faqs.json`. It removes brand-name references from question and answer text; the source URL remains in the fetch script for refreshes.

`process_philhealth_data.py` converts the downloaded PhilHealth benefits/index pages and circular PDFs to searchable text under `data/processed/philhealth/`, preserving page numbers for PDF citations.
