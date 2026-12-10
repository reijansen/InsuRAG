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


def _section_headings(text: str) -> list[str]:
    lines = text.splitlines()
    headings: list[str] = []
    for index, line in enumerate(lines):
        match = re.match(r"^\s*(Section\s+\d+(?:\.\d+)*\.)(.*)$", line, re.I)
        if not match:
            continue
        prefix, remainder = match.groups()
        title = remainder.strip()
        if not title and index + 1 < len(lines):
            title = lines[index + 1].strip()
        if title:
            title = title.split(".", 1)[0].strip()
        headings.append(f"{prefix} {title}." if title else prefix)
    return list(dict.fromkeys(headings))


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
            headings = [heading[:160] for heading in _section_headings(part)]
            if headings:
                active_heading = headings[-1]
            chunk_index = len(chunks)
            location = {"page_start": page_number, "page_end": page_number}
            if active_heading:
                unique_headings = list(dict.fromkeys(headings))
                location["section"] = " | ".join(unique_headings) if unique_headings else active_heading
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
