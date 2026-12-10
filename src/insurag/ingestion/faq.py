"""Turn the structured FAQ file into chunk records (one chunk per FAQ entry).

    python -m insurag.ingestion.faq --faqs data/processed/faqs.json \
        --freeze data/corpus_freeze.json --out data/processed/chunks/faq_chunks.jsonl

The FAQ entries have no IDs in the source file, so stable IDs are generated from the category and the
entry's 1-based position inside that category (FAQ-LIFE-001, ...). They stay stable while faqs.json is
frozen. Re-ordering or editing the file changes them, so treat that as a new corpus version.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Optional

from .chunking import DEFAULT_CHUNK_SIZE, load_tokenizer, max_safe_chunk_size, token_count

CATEGORY_SLUGS = {
    "General": "GENERAL",
    "Insurance Terminologies": "TERMS",
    "Life Insurance Basics": "LIFE",
    "Health Insurance Basics": "HEALTH",
    "Investment Insurance Basics": "INVEST",
    "App FAQs": "APP",
}
FREEZE_KEYS = ("corpus_freeze_id", "freeze_id", "id")


def category_slug(category: str) -> str:
    if category in CATEGORY_SLUGS:
        return CATEGORY_SLUGS[category]
    slug = re.sub(r"[^A-Za-z0-9]", "", category).upper()[:12]
    if not slug:
        raise ValueError(f"cannot make a slug for category {category!r}")
    return slug


def clean(text: str) -> str:
    """Normalize Unicode form and whitespace only. Wording, punctuation, and qualifiers are untouched."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text.replace("\u200b", ""))).strip()


def load_freeze_id(path) -> str:
    """Read the freeze ID from data/corpus_freeze.json."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for k in FREEZE_KEYS:
        if isinstance(data, dict) and isinstance(data.get(k), str) and data[k].strip():
            return data[k]
    keys = list(data) if isinstance(data, dict) else type(data).__name__
    raise KeyError(f"no freeze ID found in {path}; looked for {FREEZE_KEYS}; top-level keys: {keys}")


def build_faq_chunks(faq_path, freeze_id: str, source_title: str = "Insurer FAQ (provided page)", *,
                     tokenizer=None, chunk_size: int = DEFAULT_CHUNK_SIZE) -> list[dict]:
    data = json.loads(Path(faq_path).read_text(encoding="utf-8"))
    tokenizer = tokenizer or load_tokenizer()
    if not 1 <= chunk_size <= max_safe_chunk_size(tokenizer):
        raise ValueError("chunk_size must leave room for the embedding prefix and special tokens below 512 tokens.")
    source_id = data["source_id"]
    retrieved_at = data.get("retrieved_at")
    chunks: list[dict] = []
    for cat in data["categories"]:
        slug = category_slug(cat["category"])
        for pos, item in enumerate(cat["items"], 1):
            q, a = clean(item["question"]), clean(item["answer"])
            if not q or not a:
                raise ValueError(f"empty question or answer in {cat['category']!r} entry {pos}")
            text = f"Q: {q}\nA: {a}"
            if token_count(text, tokenizer) > chunk_size:
                raise ValueError(f"FAQ {cat['category']!r} entry {pos} exceeds the configured chunk size; question-answer pairs are kept intact.")
            qid = f"FAQ-{slug}-{pos:03d}"
            idx = len(chunks)
            chunks.append({
                "chunk_id": f"{source_id}-{qid}-c{idx:03d}",
                "source_id": source_id,
                "source_title": source_title,
                "source_type": "faq",
                "document_version": None,           # retrieved_at is an access date, not a publication version
                "corpus_freeze_id": freeze_id,
                "location": {"category": cat["category"], "question_id": qid},
                "chunk_index": idx,
                "text": text,
                "metadata": {"product_name": None, "language": "en",
                             "extraction_status": "structured_json", "retrieved_at": retrieved_at,
                             "document_type": "faq", "parent_id": source_id},
            })
    return chunks


def write_jsonl(chunks: list[dict], out_path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--faqs", default="data/processed/faqs.json")
    ap.add_argument("--freeze", default="data/corpus_freeze.json")
    ap.add_argument("--freeze-id", help="override the ID read from --freeze")
    ap.add_argument("--out", default="data/processed/chunks/faq_chunks.jsonl")
    args = ap.parse_args(argv)
    freeze_id = args.freeze_id or load_freeze_id(args.freeze)
    chunks = build_faq_chunks(args.faqs, freeze_id)
    write_jsonl(chunks, args.out)
    print(f"wrote {len(chunks)} FAQ chunks to {args.out} (freeze {freeze_id})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
