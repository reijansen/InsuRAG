# Extraction Quality Notes

Generated from the frozen corpus in `data/corpus_freeze.json`.

## Product primers

- **Abundance page 4:** The extracted text is clipped and excluded from chunks. The build manifest records the page and reason.
- **Abundance page 12:** The extracted text is garbled and excluded from chunks. The build manifest records the page and reason.
- **Abundance page 15:** The page has no extracted text and is recorded as an excluded page in the build manifest.
- **All primers:** The document version is `null` because no reliable publication version is printed in the extracted records.
- The chunker normalizes Unicode and line whitespace, retains page and heading locations, and stays below the embedding model input limit.
- PDF table structure depends on the source text layer. The HTML extractor serializes table rows with ` | ` delimiters; older frozen HTML extractions retain only the structure present in their saved text.
- Page-local chunk boundaries may divide a logical section across chunks or pages. Retrieval evaluation should check for split evidence across adjacent passages.

## FAQ

- FAQ entries are chunked one entry per chunk.
- Stable IDs are based on category and 1-based entry position. Reordering or editing `faqs.json` creates a new chunk version and must be noted in the freeze/process record.

## Laws

- RA 10607, the preferred RA 11223 text copy, and RA 11765 are chunked within source pages, with section labels retained where detected.
- The alternate RA 11223 copy and RA 9829 IRR remain excluded from the default index according to the corpus freeze policy.

## PhilHealth

- The four selected case-rate records are chunked one record per chunk, including fee splits and source limitations. The related outpatient mental-health benefits record is also included as a separate record; it is not a case rate.
- The PhilHealth benefits page uses tokenizer-bounded chunks with 50-token overlap.
- The nine default 2026 circular PDFs use bounded, page-local chunks.
- Circular date metadata and selected-circumstance limitations must remain visible in retrieval and answer generation.

## Validation

The build script verifies frozen input checksums, required fields, page ranges, duplicate IDs, chunk index continuity, freeze IDs, and duplicate text within each JSONL file.
