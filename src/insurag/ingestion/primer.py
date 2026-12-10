"""Turn extracted product-primer JSON records into page-level chunk records."""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from .chunking import (DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, bounded_chunks,
                       load_tokenizer, record_exclusion)


KNOWN_EXTRACTION_PROBLEMS = {
    ("abundance_primer", 4): "page text is clipped in the source extraction",
    ("abundance_primer", 12): "page text is garbled in the source extraction",
}


def clean(text: str) -> str:
    """Normalize Unicode form and whitespace without changing wording or punctuation."""
    text = text.replace("\u200b", "")
    return "\n".join(" ".join(line.split()) for line in unicodedata.normalize("NFC", text).splitlines() if line.strip())


def build_primer_chunks(record_path, freeze_id: str, *, tokenizer=None, chunk_size: int = DEFAULT_CHUNK_SIZE,
                        overlap: int = DEFAULT_CHUNK_OVERLAP, exclusions: list[dict] | None = None) -> list[dict]:
    """Build bounded page-local primer chunks and report known defective pages."""
    path = Path(record_path)
    record = json.loads(path.read_text(encoding="utf-8"))

    source_id = record["source_id"]
    source_title = record["title"]
    product_name = record.get("product")
    document_version = record.get("version")
    tokenizer = tokenizer or load_tokenizer()
    chunks: list[dict] = []

    for page_record in record.get("pages", []):
        page_number = page_record["page"]
        text = clean(page_record.get("text", ""))
        if not text:
            record_exclusion(exclusions, source_id=source_id, source_file=record.get("source_file"),
                             location={"page_start": page_number, "page_end": page_number},
                             reason="page has no extracted text")
            continue

        finding = KNOWN_EXTRACTION_PROBLEMS.get((source_id, page_number))
        if finding:
            record_exclusion(exclusions, source_id=source_id, source_file=record.get("source_file"),
                             location={"page_start": page_number, "page_end": page_number}, reason=finding)
            continue
        active_heading = None
        for part in bounded_chunks(text, tokenizer, chunk_size=chunk_size, overlap=overlap):
            chunk_index = len(chunks)
            heading = next((line.strip() for line in part.splitlines()
                            if re.match(r"^(?:Section\s+\d+|[IVX]+\.\s+)", line, re.I)), None)
            if heading:
                active_heading = heading[:160]
            location = {"page_start": page_number, "page_end": page_number}
            if active_heading:
                location["section"] = active_heading
            chunks.append({
                "chunk_id": f"{source_id}-p{page_number:03d}-c{chunk_index:03d}",
                "source_id": source_id,
                "source_title": source_title,
                "source_type": "product_primer",
                "document_version": document_version,
                "corpus_freeze_id": freeze_id,
                "location": location,
                "chunk_index": chunk_index,
                "text": part,
                "metadata": {"product_name": product_name, "language": "en",
                             "extraction_status": "extracted", "source_file": record.get("source_file"),
                             "document_type": record.get("document_type"), "parent_id": source_id},
            })

    return chunks


def write_jsonl(chunks: list[dict], out_path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
