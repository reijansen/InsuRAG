# Ingestion and chunk format

This document defines the shared chunk contract for ingestion, retrieval, answer generation, and the Streamlit demo. Julia owns ingestion and chunking; Jansen's retrieval baseline and demo should consume this format. Keep the field names stable, or coordinate a change with both owners before implementing it.

## Chunk storage

Write one JSON object per line to `data/processed/chunks/corpus_chunks.jsonl`. Each record represents text from exactly one source. Keep the source text traceable to the frozen corpus; do not place generated summaries or interpretations in `text`.

```json
{
  "chunk_id": "PROD-IPROTECT-p004-c000",
  "source_id": "PROD-IPROTECT",
  "source_title": "iProtect Product Primer",
  "source_type": "product_primer",
  "document_version": null,
  "corpus_freeze_id": "insurag-current-corpus-v2-2026-12-08",
  "location": {
    "page_start": 4,
    "page_end": 4,
    "section": "Eligibility"
  },
  "chunk_index": 0,
  "text": "The normalized source passage goes here.",
  "metadata": {
    "product_name": "iProtect",
    "language": "en",
    "extraction_status": "reviewed"
  }
}
```

The example freeze ID is the current baseline; read it from `data/corpus_freeze.json` rather than hard-coding it in the chunking code.

## Required fields

| Field | Meaning and rules |
|---|---|
| `chunk_id` | Stable unique ID, formed from the source ID, location, and zero-based chunk number, for example `PROD-IPROTECT-p004-c000`. |
| `source_id` | Must match the source manifest or source record ID. |
| `source_title` | Human-readable title for citations. |
| `source_type` | Controlled category such as `product_primer`, `faq`, `law`, `philhealth_benefit`, or `philhealth_case_rate`. |
| `document_version` | Publication/version date or label when known; otherwise JSON `null`. |
| `corpus_freeze_id` | Freeze identifier from `data/corpus_freeze.json` used to produce the chunk. |
| `location` | Source locator. Use the appropriate location shape below. |
| `chunk_index` | Zero-based order within a source, matching the chunk number in `chunk_id`. |
| `text` | Normalized source passage used for retrieval. Preserve qualifiers, exceptions, and table labels. |
| `metadata` | Verified filter/display fields only. Use `null` for a known-but-unstated value; do not infer metadata. |

`chunk_id` must remain stable when unrelated sources are added. If chunking settings change and boundaries move, regenerate the affected IDs and index as a new build; record the chunking configuration in its manifest.

## Location shapes

PDF and scanned-document text should include page numbers. Add a section when one is identified:

```json
"location": { "page_start": 12, "page_end": 13, "section": "Section 4" }
```

For FAQs, identify the category and stable FAQ entry ID:

```json
"location": { "category": "Life insurance basics", "question_id": "FAQ-LIFE-012" }
```

For web pages or records without page numbers, use the most stable available locator, such as `section`, `record_id`, or `url_fragment`. Do not invent page numbers. If a chunk spans pages, set both `page_start` and `page_end`.

## Chunking settings and build provenance

- The default target is **400 tokens** with **50 tokens of overlap**, measured with the tokenizer pinned to `intfloat/multilingual-e5-small` used by dense retrieval. The builder reserves space for the `passage:` prefix and tokenizer special tokens so input stays below 512 tokens. Override with `--chunk-size` and `--overlap`.
- PDF chunks stay within one source page. Text is split at sentence and line boundaries where possible; legal section labels and table rows are retained. FAQ question-answer pairs remain atomic and are rejected if one exceeds the configured bound.
- Preserve headings in `location.section` when detected, and retain `document_type`, `parent_id`, source file, source title, version and freeze metadata.
- Never combine different sources in one chunk.
- Preserve table headings and labels with their values so retrieved rows remain understandable.
- Exclude unreliable extracted passages from the index until reviewed. Every excluded page is recorded with its source, location, status and reason in `chunking_manifest.json`; blank extracted pages are recorded too.
- The manifest records tokenizer/model, target chunk size, overlap, source freeze ID, build time, before/after counts, token statistics and exclusions. Chunk boundaries changing does not change the source freeze ID; it does change chunk IDs within an affected source and requires rebuilding downstream indexes.

## Citation contract

Retrieval results and generated answers must retain `chunk_id`, `source_id`, and `location` all the way to the UI. Render citations from those fields, not from model-generated text. Every displayed citation must resolve to a retrieved chunk and its original source.

Suggested display forms:

- Product primer: `[iProtect Product Primer, p. 4]`
- Law: `[Republic Act No. 11223, sec. 4, pp. 12–13]`
- FAQ: `[Life insurance basics, FAQ-LIFE-012]`
- PhilHealth record: `[Source title, p. 3]`

When the location has no page number, use the category, section, record ID, or another available locator. Do not show an unsupported page reference. Jansen should expose the readable citation and retrieved passage in Streamlit; Junel should return source/chunk references for validation rather than composing citation locations freely.

## Ownership and consumers

- **Julia:** produce and validate chunk records using this contract; verify page/section locators against source files.
- **Jansen:** retrieve these records and return their citation fields to the UI.
- **Junel:** consume retrieved records and validate that answer citations refer to supplied evidence.

See [the project protocol](../../../docs/protocol.md) for corpus, retrieval, and response rules, and [retrieval notes](../retrieval/README.md) for the baseline result contract.
