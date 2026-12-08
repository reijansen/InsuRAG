"""Load the frozen chunk corpus and rank passages with a lexical BM25 baseline."""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Iterable

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # Keep the corpus loader usable when the BM25 dependency is unavailable.
    BM25Okapi = None


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CORPUS_PATH = ROOT / "data" / "processed" / "chunks" / "corpus_chunks.jsonl"
DEFAULT_FREEZE_PATH = ROOT / "data" / "corpus_freeze.json"
RESULT_FIELDS = (
    "chunk_id",
    "source_id",
    "source_title",
    "location",
    "text",
    "corpus_freeze_id",
)
REQUIRED_FIELDS = RESULT_FIELDS
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:[.'’/-][^\W_]+)*", re.UNICODE)
PREVIEW_MAX_CHARS = 320


def tokenize(text: str) -> list[str]:
    """Case-fold and tokenize while retaining numbers, codes, negation, and compounds."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return TOKEN_PATTERN.findall(normalized)


def _passage_preview(text: str, max_chars: int = PREVIEW_MAX_CHARS) -> str:
    """Return a one-line preview without changing the indexed passage."""
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 1].rstrip() + "…"


def _print_results(results: list[dict[str, Any]], query: str) -> None:
    """Print ranked result metadata and concise passage previews."""
    if not query.strip():
        print("The query is blank. Enter a question or search phrase.")
        return
    if not results:
        print("No chunks matched the query.")
        return

    for result in results:
        print(f"[{result['rank']}] score={result['score']:.4f}  {result['source_title']}")
        print(f"    source_id: {result['source_id']}")
        print(f"    location: {json.dumps(result['location'], ensure_ascii=False, sort_keys=True)}")
        print(f"    chunk_id: {result['chunk_id']}")
        print(f"    passage: {_passage_preview(result['text'])}")


def _load_expected_freeze_id(freeze_path: Path) -> str:
    try:
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Corpus freeze file not found: {freeze_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in corpus freeze file {freeze_path}: {exc}") from exc

    freeze_id = freeze.get("freeze_id") if isinstance(freeze, dict) else None
    if not isinstance(freeze_id, str) or not freeze_id.strip():
        raise ValueError(f"Corpus freeze file {freeze_path} must contain a non-empty 'freeze_id'.")
    return freeze_id


def load_chunks(
    corpus_path: str | Path = DEFAULT_CORPUS_PATH,
    freeze_path: str | Path = DEFAULT_FREEZE_PATH,
) -> list[dict[str, Any]]:
    """Read and validate JSONL chunks against the corpus freeze ID.

    Raises ``ValueError`` with the path and line/chunk context when a record is invalid.
    """
    corpus_path = Path(corpus_path)
    freeze_path = Path(freeze_path)
    expected_freeze_id = _load_expected_freeze_id(freeze_path)
    try:
        lines = corpus_path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as exc:
        raise ValueError(f"Chunk corpus not found: {corpus_path}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"Chunk corpus is not valid UTF-8: {corpus_path}: {exc}") from exc

    chunks: list[dict[str, Any]] = []
    seen_ids: dict[str, int] = {}
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{corpus_path}: line {line_number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{corpus_path}: line {line_number}: chunk record must be a JSON object.")

        chunk_id = record.get("chunk_id")
        label = f"chunk {chunk_id!r}" if isinstance(chunk_id, str) else f"line {line_number}"
        missing = [field for field in REQUIRED_FIELDS if field not in record]
        if missing:
            raise ValueError(f"{corpus_path}: {label}: missing required field(s): {', '.join(missing)}.")

        for field in ("chunk_id", "source_id", "source_title", "text", "corpus_freeze_id"):
            value = record[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{corpus_path}: {label}: '{field}' must be a non-empty string.")
        if not isinstance(record["location"], dict) or not record["location"]:
            raise ValueError(f"{corpus_path}: {label}: 'location' must be a non-empty object.")

        chunk_id = record["chunk_id"]
        if chunk_id in seen_ids:
            raise ValueError(
                f"{corpus_path}: line {line_number}: duplicate chunk_id {chunk_id!r} "
                f"(first seen on line {seen_ids[chunk_id]})."
            )
        seen_ids[chunk_id] = line_number

        actual_freeze_id = record["corpus_freeze_id"]
        if actual_freeze_id != expected_freeze_id:
            raise ValueError(
                f"{corpus_path}: line {line_number}, chunk {chunk_id!r}: freeze ID "
                f"{actual_freeze_id!r} does not match {freeze_path} ({expected_freeze_id!r})."
            )
        chunks.append(record)

    if not chunks:
        raise ValueError(f"Chunk corpus contains no records: {corpus_path}")
    return chunks


class BM25Retriever:
    """Deterministic BM25 ranker that returns source-backed chunk records."""

    def __init__(self, chunks: Iterable[dict[str, Any]], *, k1: float = 1.5, b: float = 0.75):
        if BM25Okapi is None:
            raise ImportError("BM25 retrieval requires 'rank-bm25'; install it from requirements.txt.")

        self._chunks = list(chunks)
        if not self._chunks:
            raise ValueError("Cannot build a BM25 index from an empty chunk collection.")

        self._tokens = [tokenize(record["text"]) for record in self._chunks]
        if any(not tokens for tokens in self._tokens):
            raise ValueError("Every indexed chunk must contain at least one searchable token.")
        self._token_sets = [set(tokens) for tokens in self._tokens]
        self._index = BM25Okapi(self._tokens, k1=k1, b=b)

    @classmethod
    def from_files(
        cls,
        corpus_path: str | Path = DEFAULT_CORPUS_PATH,
        freeze_path: str | Path = DEFAULT_FREEZE_PATH,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> "BM25Retriever":
        """Load a validated frozen corpus and create the BM25 index."""
        return cls(load_chunks(corpus_path, freeze_path), k1=k1, b=b)

    def search(self, query: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        """Return matching records in descending score order with rank and score."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not isinstance(query, str):
            raise TypeError("query must be a string.")
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        query_terms = set(query_tokens)
        matching_indices = [
            index for index, token_set in enumerate(self._token_sets)
            if query_terms.intersection(token_set)
        ]
        if not matching_indices:
            return []

        scores = self._index.get_scores(query_tokens)
        ranked_indices = sorted(matching_indices, key=lambda index: (-float(scores[index]), index))[:top_k]
        results = []
        for rank, index in enumerate(ranked_indices, start=1):
            record = {field: self._chunks[index][field] for field in RESULT_FIELDS}
            record["score"] = float(scores[index])
            record["rank"] = rank
            results.append(record)
        return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="+", help="question or search phrase; quote it if it contains spaces")
    parser.add_argument("--top-k", type=int, default=5, help="maximum number of results (default: 5)")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH, help="JSONL chunk corpus path")
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE_PATH, help="corpus_freeze.json path")
    args = parser.parse_args(argv)

    query = " ".join(args.query)
    try:
        retriever = BM25Retriever.from_files(args.corpus, args.freeze)
        results = retriever.search(query, top_k=args.top_k)
    except (ImportError, ValueError, TypeError) as exc:
        parser.error(str(exc))

    _print_results(results, query)
    return 0


if __name__ == "__main__":
    sys.exit(main())
