"""Turn extracted legal PDF JSON records into page-level chunk records."""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path


def clean(text: str) -> str:
    text = text.replace("\u200b", "")
    return " ".join(unicodedata.normalize("NFC", text).split())


def build_law_chunks(record_path, freeze_id: str) -> list[dict]:
    """Build one chunk per non-empty extracted statute page."""
    path = Path(record_path)
    record = json.loads(path.read_text(encoding="utf-8"))
    source_id = record["source_id"]
    source_title = record["title"]
    document_version = record.get("version")
    chunks: list[dict] = []

    for page_record in record.get("pages", []):
        page_number = page_record["page"]
        text = clean(page_record.get("text", ""))
        if not text:
            continue

        chunk_index = len(chunks)
        chunks.append({
            "chunk_id": f"{source_id}-p{page_number:03d}-c{chunk_index:03d}",
            "source_id": source_id,
            "source_title": source_title,
            "source_type": "law",
            "document_version": document_version,
            "corpus_freeze_id": freeze_id,
            "location": {"page_start": page_number, "page_end": page_number},
            "chunk_index": chunk_index,
            "text": text,
            "metadata": {
                "language": "en",
                "extraction_status": "extracted",
                "source_file": record.get("source_file"),
            },
        })

    return chunks


def build_pdf_page_chunks(record_path, freeze_id: str, source_type: str) -> list[dict]:
    """Build page chunks for legal or PhilHealth PDF records."""
    path = Path(record_path)
    record = json.loads(path.read_text(encoding="utf-8"))
    source_id = record["source_id"]
    source_title = record["title"]
    document_version = record.get("version")
    chunks: list[dict] = []

    for page_record in record.get("pages", []):
        page_number = page_record["page"]
        text = clean(page_record.get("text", ""))
        if not text:
            continue

        chunk_index = len(chunks)
        chunks.append({
            "chunk_id": f"{source_id}-p{page_number:03d}-c{chunk_index:03d}",
            "source_id": source_id,
            "source_title": source_title,
            "source_type": source_type,
            "document_version": document_version,
            "corpus_freeze_id": freeze_id,
            "location": {"page_start": page_number, "page_end": page_number},
            "chunk_index": chunk_index,
            "text": text,
            "metadata": {
                "language": "en",
                "extraction_status": "extracted",
                "source_file": record.get("source_file"),
            },
        })

    return chunks


def write_jsonl(chunks: list[dict], out_path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
