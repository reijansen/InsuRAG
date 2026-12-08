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

## Laws

- RA 10607, the preferred RA 11223 text copy, and RA 11765 are chunked one page per record.
- The alternate RA 11223 copy and RA 9829 IRR remain excluded from the default index according to the corpus freeze policy.

## PhilHealth

- The four selected case-rate records are chunked one record per chunk, including fee splits and source limitations. The related outpatient mental-health benefits record is also included as a separate record; it is not a case rate.
- The PhilHealth benefits page uses approximately 350 words per chunk with 50-word overlap.
- The nine default 2026 circular PDFs are chunked one extracted page per chunk.
- Circular date metadata and selected-circumstance limitations must remain visible in retrieval and answer generation.

## Validation

The build script verifies frozen input checksums, required fields, page ranges, duplicate IDs, chunk index continuity, freeze IDs, and duplicate text within each JSONL file.
