"""Turn extracted product-primer JSON records into page-level chunk records."""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path


KNOWN_EXTRACTION_PROBLEMS = {
    ("abundance_primer", 4): "page text is clipped in the source extraction",
    ("abundance_primer", 12): "page text is garbled in the source extraction",
}


def clean(text: str) -> str:
    """Normalize Unicode form and whitespace without changing wording or punctuation."""
    text = text.replace("\u200b", "")
    return " ".join(unicodedata.normalize("NFC", text).split())


def build_primer_chunks(record_path, freeze_id: str) -> list[dict]:
    """Build one chunk per non-empty extracted primer page."""
    path = Path(record_path)
    record = json.loads(path.read_text(encoding="utf-8"))

    source_id = record["source_id"]
    source_title = record["title"]
    product_name = record.get("product")
    document_version = record.get("version")
    chunks: list[dict] = []

    for page_record in record.get("pages", []):
        page_number = page_record["page"]
        text = clean(page_record.get("text", ""))
        if not text:
            continue

        finding = KNOWN_EXTRACTION_PROBLEMS.get((source_id, page_number))
        extraction_status = "known_extraction_problem" if finding else "extracted"
        chunk_index = len(chunks)
        chunk_id = f"{source_id}-p{page_number:03d}-c{chunk_index:03d}"

        chunks.append({
            "chunk_id": chunk_id,
            "source_id": source_id,
            "source_title": source_title,
            "source_type": "product_primer",
            "document_version": document_version,
            "corpus_freeze_id": freeze_id,
            "location": {"page_start": page_number, "page_end": page_number},
            "chunk_index": chunk_index,
            "text": text,
            "metadata": {
                "product_name": product_name,
                "language": "en",
                "extraction_status": extraction_status,
                "source_file": record.get("source_file"),
                "extraction_finding": finding,
            },
        })

    return chunks


def write_jsonl(chunks: list[dict], out_path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
