# Extraction Quality Notes

Generated from the frozen corpus in `data/corpus_freeze.json`.

## Product primers

- **Abundance page 4:** The extracted text is clipped. It remains chunked with `extraction_status: known_extraction_problem`.
- **Abundance page 12:** The extracted text is garbled. It remains chunked with `extraction_status: known_extraction_problem`.
- **Abundance page 15:** The page has no extracted text and was excluded from chunk output.
- **All primers:** The document version is `null` because no reliable publication version is printed in the extracted records.
- The page-level chunker normalizes Unicode and whitespace only. It does not rewrite headings, table labels, values, qualifiers, or punctuation.
- Tables and headings are retained within page text, but page-level boundaries may not align with every logical section. Retrieval evaluation should check for split evidence across adjacent pages.

## FAQ

- FAQ entries are chunked one entry per chunk.
- Stable IDs are based on category and 1-based entry position. Reordering or editing `faqs.json` creates a new chunk version and must be noted in the freeze/process record.

## Validation

The build script verifies frozen input checksums, required fields, page ranges, duplicate IDs, chunk index continuity, freeze IDs, and duplicate text within each JSONL file.
