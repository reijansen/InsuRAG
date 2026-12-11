"""Combine BM25 and multilingual dense rankings with reciprocal rank fusion."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .bm25 import DEFAULT_CORPUS_PATH, DEFAULT_FREEZE_PATH, RESULT_FIELDS, load_chunks
from .dense import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_REVISION,
    DenseRetriever,
)

DEFAULT_RRF_C = 60


class HybridRetriever:
    """Fuse BM25 and dense results using Reciprocal Rank Fusion (RRF).

    Component retrievers and their in-memory indexes are retained and reused for
    each search. Ties sort by the best component rank, then deterministic
    first-seen order (BM25 results followed by dense-only candidates).
    """

    def __init__(self, bm25: Any, dense: Any, *, rrf_c: int = DEFAULT_RRF_C) -> None:
        if isinstance(rrf_c, bool) or not isinstance(rrf_c, int) or rrf_c < 0:
            raise ValueError("rrf_c must be a non-negative integer.")
        self.bm25 = bm25
        self.dense = dense
        self.rrf_c = rrf_c

    @classmethod
    def from_chunks(
        cls,
        chunks: Iterable[dict[str, Any]],
        *,
        rrf_c: int = DEFAULT_RRF_C,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        model_name: str | None = None,
        revision: str | None = None,
        batch_size: int = 32,
        max_seq_length: int | None = None,
        device: str | None = None,
        cache_folder: str | Path | None = None,
        local_files_only: bool = False,
        embedding_cache_dir: str | Path | None = None,
    ) -> HybridRetriever:
        """Build both component indexes once from the same already-loaded chunks."""
        records = list(chunks)
        from .bm25 import BM25Retriever
        dense_options: dict[str, Any] = {
            "model_name": model_name or DEFAULT_MODEL_NAME,
            "revision": revision if revision is not None else DEFAULT_MODEL_REVISION,
            "batch_size": batch_size,
            "max_seq_length": max_seq_length,
            "device": device,
            "cache_folder": cache_folder,
            "local_files_only": local_files_only,
            "embedding_cache_dir": embedding_cache_dir,
        }
        return cls(
            BM25Retriever(records, k1=bm25_k1, b=bm25_b),
            DenseRetriever(records, **dense_options),
            rrf_c=rrf_c,
        )

    @classmethod
    def from_files(
        cls,
        corpus_path: str | Path = DEFAULT_CORPUS_PATH,
        freeze_path: str | Path = DEFAULT_FREEZE_PATH,
        **kwargs: Any,
    ) -> HybridRetriever:
        """Load and freeze-validate one corpus before building both indexes."""
        return cls.from_chunks(load_chunks(corpus_path, freeze_path), **kwargs)

    def search(self, query: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        """Return fused results with RRF and original component scores/ranks."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not isinstance(query, str):
            raise TypeError("query must be a string.")
        if not query.strip():
            return []

        merged: dict[str, dict[str, Any]] = {}
        corpus_order: dict[str, int] = {}
        for name, retriever in (("bm25", self.bm25), ("dense", self.dense)):
            for result in retriever.search(query, top_k=top_k):
                chunk_id = result["chunk_id"]
                if chunk_id not in merged:
                    merged[chunk_id] = {field: result[field] for field in RESULT_FIELDS}
                    corpus_order[chunk_id] = len(corpus_order)
                else:
                    for field in RESULT_FIELDS:
                        if merged[chunk_id][field] != result[field]:
                            raise ValueError(f"Component retrievers disagree on metadata for chunk {chunk_id!r}.")
                merged[chunk_id][f"{name}_rank"] = result["rank"]
                merged[chunk_id][f"{name}_score"] = result["score"]
                merged[chunk_id]["score"] = merged[chunk_id].get("score", 0.0) + 1 / (
                    self.rrf_c + result["rank"]
                )

        ordered = sorted(
            merged.values(),
            key=lambda item: (
                -item["score"],
                min(item.get("bm25_rank", top_k + 1), item.get("dense_rank", top_k + 1)),
                corpus_order[item["chunk_id"]],
            ),
        )[:top_k]
        for rank, result in enumerate(ordered, start=1):
            result["rank"] = rank
        return ordered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="+", help="question or search phrase; quote it if it contains spaces")
    parser.add_argument("--top-k", type=int, default=5, help="maximum fused results (default: 5)")
    parser.add_argument("--rrf-c", type=int, default=DEFAULT_RRF_C, help="RRF rank constant (default: 60)")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH, help="JSONL chunk corpus path")
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE_PATH, help="matching corpus freeze JSON")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="Sentence Transformers model ID or path")
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION, help="pinned model revision")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="corpus embedding batch size")
    parser.add_argument("--max-seq-length", type=int, help="optional dense model sequence-length override")
    parser.add_argument("--device", help="Sentence Transformers device, such as cpu or cuda")
    parser.add_argument("--local-files-only", action="store_true", help="require model files in local cache/path")
    args = parser.parse_args(argv)
    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")
    if args.rrf_c < 0:
        parser.error("--rrf-c must be non-negative.")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")
    if args.max_seq_length is not None and args.max_seq_length < 1:
        parser.error("--max-seq-length must be at least 1.")

    query = " ".join(args.query)
    if not query.strip():
        print("The query is blank. Enter a question or search phrase.")
        return 0
    try:
        retriever = HybridRetriever.from_files(
            args.corpus,
            args.freeze,
            rrf_c=args.rrf_c,
            model_name=args.model_name,
            revision=args.model_revision,
            batch_size=args.batch_size,
            max_seq_length=args.max_seq_length,
            device=args.device,
            local_files_only=args.local_files_only,
        )
        results = retriever.search(query, top_k=args.top_k)
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    if not results:
        print("No chunks matched the query.")
        return 0
    for item in results:
        print(f"[{item['rank']}] RRF={item['score']:.6f}  {item['source_title']}")
        print(
            f"    BM25 rank={item.get('bm25_rank', '—')} score={item.get('bm25_score', '—')} | "
            f"Dense rank={item.get('dense_rank', '—')} score={item.get('dense_score', '—')}"
        )
        print(f"    source_id: {item['source_id']}")
        print(f"    location: {json.dumps(item['location'], ensure_ascii=False, sort_keys=True)}")
        print(f"    chunk_id: {item['chunk_id']}")
        preview = " ".join(item["text"].split())
        if len(preview) > 320:
            preview = preview[:319].rstrip() + "…"
        print(f"    passage: {preview}")
    print("RRF fused scores are not directly comparable to BM25 or cosine similarity scores.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

