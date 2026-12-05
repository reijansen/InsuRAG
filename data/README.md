# Data

This directory holds corpus records and evaluation data. Follow the source, processing, and annotation procedures in [`../docs/protocol.md`](../docs/protocol.md).

The source corpus is frozen for the initial retrieval baseline. See [`corpus_freeze.json`](corpus_freeze.json) for the freeze ID, source inventory, checksums, default indexing exclusions, and audit findings. Do not silently refresh or replace a source; make a new freeze version and rerun affected review when the corpus changes.

- `raw/` contains the four scoped product primers, regulatory PDFs, and their source records. See the subdirectory READMEs for scope and indexing guidance.
- `processed/` contains extracted text and chunk files generated from the raw corpus.
- `annotations/` contains questions, fictional personas, supporting passages, and evaluation labels.

Keep provenance records, including source URLs and access dates, with the dataset. Do not add identifiable personal or medical information.
