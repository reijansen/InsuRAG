"""Turn extracted legal PDF JSON records into page-level chunk records."""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from .chunking import (DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, bounded_chunks,
                       load_tokenizer, normalize_lines, record_exclusion)


def clean(text: str) -> str:
    return normalize_lines(unicodedata.normalize("NFC", text))


def _build_page_chunks(record_path, freeze_id: str, source_type: str, *, tokenizer=None,
                       chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP,
                       exclusions: list[dict] | None = None) -> list[dict]:
    record = json.loads(Path(record_path).read_text(encoding="utf-8"))
    tokenizer = tokenizer or load_tokenizer()
    source_id = record["source_id"]
    chunks: list[dict] = []
    for page_record in record.get("pages", []):
        page_number = page_record["page"]
        text = clean(page_record.get("text", ""))
        if not text:
            record_exclusion(exclusions, source_id=source_id, source_file=record.get("source_file"),
                             location={"page_start": page_number, "page_end": page_number},
                             reason="page has no extracted text")
            continue
        active_heading = None
        for part in bounded_chunks(text, tokenizer, chunk_size=chunk_size, overlap=overlap):
            heading = next((line.strip() for line in part.splitlines()
                            if re.match(r"^(?:section\s+\d+|[IVX]+\.|\d+(?:\.\d+)*\.?\s)", line, re.I)), None)
            if heading:
                active_heading = heading[:160]
            chunk_index = len(chunks)
            location = {"page_start": page_number, "page_end": page_number}
            if active_heading:
                location["section"] = active_heading
            chunks.append({
                "chunk_id": f"{source_id}-p{page_number:03d}-c{chunk_index:03d}",
                "source_id": source_id,
                "source_title": record["title"],
                "source_type": source_type,
                "document_version": record.get("version"),
                "corpus_freeze_id": freeze_id,
                "location": location,
                "chunk_index": chunk_index,
                "text": part,
                "metadata": {"language": "en", "extraction_status": "extracted",
                             "source_file": record.get("source_file"),
                             "document_type": record.get("document_type"), "parent_id": source_id},
            })
    return chunks


def build_law_chunks(record_path, freeze_id: str, *, tokenizer=None,
                     chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP,
                     exclusions: list[dict] | None = None) -> list[dict]:
    """Build bounded statute chunks without crossing PDF page boundaries."""
    return _build_page_chunks(record_path, freeze_id, "law", tokenizer=tokenizer,
                              chunk_size=chunk_size, overlap=overlap, exclusions=exclusions)


def build_pdf_page_chunks(record_path, freeze_id: str, source_type: str, *, tokenizer=None,
                          chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP,
                          exclusions: list[dict] | None = None) -> list[dict]:
    """Build bounded chunks for a PDF source without crossing PDF page boundaries."""
    return _build_page_chunks(record_path, freeze_id, source_type, tokenizer=tokenizer,
                              chunk_size=chunk_size, overlap=overlap, exclusions=exclusions)


def write_jsonl(chunks: list[dict], out_path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
