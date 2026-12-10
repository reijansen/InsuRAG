# Project scripts

Scripts in this directory collect and preprocess the current source corpus. As the reusable pipeline is implemented, move shared processing logic into `src/insurag/` rather than duplicating it across scripts.

`extract_corpus.py` uses PyMuPDF to extract page-numbered text from product primers, regulatory PDFs, and PhilHealth circulars. It uses BeautifulSoup to extract saved PhilHealth HTML snapshots and serializes HTML table rows with ` | ` separators. Outputs are JSON records under `data/processed/corpus/`, with source IDs, filenames, page numbers, and an extraction manifest.

`build_chunks.py` uses the pinned dense-retrieval model tokenizer to produce page-local chunks by default at 400 tokens with 50-token overlap. Run `python scripts/build_chunks.py --local-files-only` when the tokenizer is already cached; use `--chunk-size` and `--overlap` to configure boundaries. The build writes `data/processed/chunks/chunking_manifest.json` with before/after corpus statistics and auditable excluded pages.

`legacy_chunk_locations.json` preserves the source-page locators for the prior page-level chunk IDs. The retrieval evaluation tools use this map when reviewed question IDs predate the new boundaries, crediting any retrieved chunk from the same source page without editing reviewed labels.

`fetch_faqs.py` retrieves the current six-category FAQ page and writes a normalized local dataset to `data/processed/faqs.json`. It removes brand-name references from question and answer text; the source URL remains in the fetch script for refreshes.

`process_philhealth_data.py` converts the downloaded PhilHealth benefits/index pages and circular PDFs to searchable text under `data/processed/philhealth/`, preserving page numbers for PDF citations.
