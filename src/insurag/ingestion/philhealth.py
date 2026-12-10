"""Turn structured PhilHealth records and extracted public HTML into chunk records."""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

from .chunking import (DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, bounded_chunks,
                       load_tokenizer, max_safe_chunk_size, normalize_lines,
                       record_exclusion, token_count)


def clean(text: str) -> str:
    return normalize_lines(unicodedata.normalize("NFC", text))


def build_case_rate_chunks(record_path, freeze_id: str, *, tokenizer=None,
                           chunk_size: int = DEFAULT_CHUNK_SIZE) -> list[dict]:
    """Build one chunk per selected PhilHealth case-rate record."""
    path = Path(record_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    tokenizer = tokenizer or load_tokenizer()
    if not 1 <= chunk_size <= max_safe_chunk_size(tokenizer):
        raise ValueError("chunk_size must leave room for the embedding prefix and special tokens below 512 tokens.")
    source_id = data["dataset_id"]
    chunks: list[dict] = []

    records = list(data.get("records", []))
    records += list(data.get("related_but_not_case_rate", []))
    for record_index, record in enumerate(records):
        record_id = record["record_id"]
        source = record["source"]
        parts = [
            f"Record: {record_id}",
            f"Description: {record.get('description') or record.get('benefit')}",
            f"Care setting: {record.get('care_setting')}",
        ]
        if record.get("code"):
            parts.append(f"Code: {record['code']} ({record.get('search_type', '')})")
        if record.get("case_rate_php") is not None:
            parts.append(f"Case rate: PHP {record['case_rate_php']}")
        if record.get("health_facility_fee_php") is not None:
            parts.append(f"Health facility fee: PHP {record['health_facility_fee_php']}")
        if record.get("professional_fee_php") is not None:
            parts.append(f"Professional fee: PHP {record['professional_fee_php']}")
        for name, amount in record.get("annual_package_amounts_php", {}).items():
            parts.append(f"Annual package {name}: PHP {amount}")
        if record.get("limitations"):
            parts.append("Limitations: " + " ".join(record["limitations"]))

        text = clean("\n".join(parts))
        if token_count(text, tokenizer) > chunk_size:
            raise ValueError(f"Case-rate record {record_id!r} exceeds the configured chunk size and must remain atomic.")
        chunks.append({
            "chunk_id": f"{source_id}-{record_id}-c{record_index:03d}",
            "source_id": source_id,
            "source_title": source["title"],
            "source_type": "philhealth_case_rate",
            "document_version": source.get("published"),
            "corpus_freeze_id": freeze_id,
            "location": {
                "record_id": record_id,
                "section": source.get("location", "Selected PhilHealth record"),
            },
            "chunk_index": record_index,
            "text": text,
            "metadata": {
                "language": "en",
                "extraction_status": "structured_json",
                "source_url": source.get("url"),
                "retrieved_at": data.get("retrieved_at"),
                "document_type": data.get("document_type"),
                "parent_id": source_id,
            },
        })

    return chunks


def build_benefit_chunks(record_path, freeze_id: str, *, tokenizer=None, chunk_size: int = DEFAULT_CHUNK_SIZE,
                         overlap: int = DEFAULT_CHUNK_OVERLAP, exclusions: list[dict] | None = None) -> list[dict]:
    """Build token-bounded chunks from an extracted HTML page, preserving line/heading structure."""
    path = Path(record_path)
    record = json.loads(path.read_text(encoding="utf-8"))
    source_id = record["source_id"]
    text = clean(record.get("text", ""))
    if not text:
        record_exclusion(exclusions, source_id=source_id, source_file=record.get("source_file"),
                         location={"section": "document"}, reason="source has no extracted text")
    tokenizer = tokenizer or load_tokenizer()
    chunks: list[dict] = []
    for chunk_text in bounded_chunks(text, tokenizer, chunk_size=chunk_size, overlap=overlap):
        chunk_index = len(chunks)
        heading = next((line.strip() for line in chunk_text.splitlines()
                        if len(line.strip()) <= 160 and (line.isupper() or line.endswith(":"))), None)
        chunks.append({
            "chunk_id": f"{source_id}-c{chunk_index:03d}",
            "source_id": source_id,
            "source_title": record["title"],
            "source_type": "philhealth_benefit",
            "document_version": None,
            "corpus_freeze_id": freeze_id,
            "location": {"section": heading or f"Text segment {chunk_index + 1}"},
            "chunk_index": chunk_index,
            "text": chunk_text,
            "metadata": {
                "language": "en",
                "extraction_status": "extracted",
                "source_url": record.get("source_url"),
                "document_type": record.get("document_type"),
                "parent_id": source_id,
            },
        })

    return chunks


def write_jsonl(chunks: list[dict], out_path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
