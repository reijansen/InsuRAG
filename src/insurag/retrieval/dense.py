"""Multilingual dense retrieval over the frozen InsuRAG chunk corpus."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from .bm25 import DEFAULT_CORPUS_PATH, DEFAULT_FREEZE_PATH, RESULT_FIELDS, load_chunks

DEFAULT_MODEL_NAME = "intfloat/multilingual-e5-small"
DEFAULT_MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
DEFAULT_BATCH_SIZE = 32
SIMILARITY_METHOD = "cosine similarity (dot product of L2-normalized embeddings)"


class DenseRetriever:
    """Encode frozen chunks once and rank them by multilingual cosine similarity.

    The model and normalized corpus embeddings live in memory for this instance.
    Reuse one instance for multiple calls to :meth:`search` to avoid re-encoding
    the corpus.
    """

    def __init__(
        self,
        chunks: Iterable[dict[str, Any]],
        *,
        model_name: str = DEFAULT_MODEL_NAME,
        batch_size: int = DEFAULT_BATCH_SIZE,
        device: str | None = None,
        cache_folder: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = DEFAULT_MODEL_REVISION,
        max_seq_length: int | None = None,
        embedding_cache_dir: str | Path | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if max_seq_length is not None and (
            isinstance(max_seq_length, bool) or not isinstance(max_seq_length, int) or max_seq_length < 1
        ):
            raise ValueError("max_seq_length must be a positive integer when provided.")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty model identifier or local model path.")

        self._chunks = list(chunks)
        if not self._chunks:
            raise ValueError("Cannot build a dense index from an empty chunk collection.")

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Dense retrieval requires 'sentence-transformers'. Install project dependencies "
                "with 'pip install -r requirements.txt'."
            ) from exc

        self.model_name = model_name
        self.batch_size = batch_size
        self.similarity_method = SIMILARITY_METHOD
        self._clock = clock
        model_started = self._clock()
        try:
            self._model = SentenceTransformer(
                model_name,
                device=device,
                cache_folder=str(cache_folder) if cache_folder is not None else None,
                local_files_only=local_files_only,
                revision=revision,
            )
        except Exception as exc:
            cache_note = (
                " Confirm the model is present in the Hugging Face cache or provide a local model path; "
                "otherwise allow network access for the initial download. Model files are not stored in the repository."
            )
            raise RuntimeError(f"Could not load Sentence Transformers model {model_name!r}.{cache_note}") from exc
        model_load_ms = self._elapsed_ms(model_started)

        model_max_seq_length = int(self._model.max_seq_length)
        if max_seq_length is not None and max_seq_length > model_max_seq_length:
            raise ValueError(
                f"max_seq_length cannot exceed the model's configured limit of {model_max_seq_length}."
            )
        if max_seq_length is not None:
            self._model.max_seq_length = max_seq_length
        self.max_seq_length = int(self._model.max_seq_length)
        self.model_revision = revision
        self.query_prefix = "query: "
        self.document_prefix = "passage: "
        self.normalize_embeddings = True

        cache_metadata = self._cache_metadata()
        cache_path = self._cache_path(embedding_cache_dir, cache_metadata)
        cache_lookup_started = self._clock()
        cached = self._read_embedding_cache(cache_path, cache_metadata)
        cache_lookup_ms = self._elapsed_ms(cache_lookup_started)
        encode_ms = 0.0
        cache_write_ms = 0.0
        if cached is None:
            document_inputs = [f"passage: {chunk['text']}" for chunk in self._chunks]
            encode_started = self._clock()
            embeddings = np.asarray(
                self._model.encode(
                    document_inputs,
                    batch_size=batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                ),
                dtype=np.float32,
            )
            encode_ms = self._elapsed_ms(encode_started)
            self._embeddings = embeddings
            cache_write_started = self._clock()
            self._write_embedding_cache(cache_path, cache_metadata, embeddings)
            cache_write_ms = self._elapsed_ms(cache_write_started)
        else:
            self._embeddings = cached
        if self._embeddings.ndim != 2 or self._embeddings.shape[0] != len(self._chunks):
            raise ValueError(
                "The embedding model returned an unexpected corpus embedding shape "
                f"{self._embeddings.shape!r} for {len(self._chunks)} chunks."
            )
        self.performance_metadata = {
            "embedding_model_load_ms": model_load_ms,
            "embedding_cache_lookup_ms": cache_lookup_ms,
            "corpus_embedding_encode_ms": encode_ms,
            "embedding_cache_write_ms": cache_write_ms,
            "corpus_embedding_cache": "hit" if cached is not None else (
                "disabled" if cache_path is None else "miss"
            ),
        }

    def _elapsed_ms(self, started: float) -> float:
        return round(max(0.0, self._clock() - started) * 1000, 2)

    def _cache_metadata(self) -> dict[str, Any]:
        chunk_digest = hashlib.sha256()
        for chunk in self._chunks:
            chunk_digest.update(chunk["chunk_id"].encode("utf-8"))
            chunk_digest.update(b"\0")
            chunk_digest.update(chunk["text"].encode("utf-8"))
            chunk_digest.update(b"\0")
        freeze_ids = sorted(
            {str(chunk.get("corpus_freeze_id", "")) for chunk in self._chunks}
        )
        return {
            "cache_version": 1,
            "corpus_freeze_ids": freeze_ids,
            "ordered_chunk_text_sha256": chunk_digest.hexdigest(),
            "model_name": self.model_name,
            "model_revision": self.model_revision,
            "device": str(getattr(self._model, "device", "unknown")),
            "batch_size": self.batch_size,
            "max_seq_length": self.max_seq_length,
            "document_prefix": self.document_prefix,
            "normalize_embeddings": self.normalize_embeddings,
            "dtype": "float32",
        }

    @staticmethod
    def _cache_path(
        cache_dir: str | Path | None, metadata: dict[str, Any]
    ) -> Path | None:
        if cache_dir is None:
            return None
        key = hashlib.sha256(
            json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
        return Path(cache_dir) / f"dense-embeddings-v{metadata['cache_version']}-{key}.npz"

    def _read_embedding_cache(
        self, cache_path: Path | None, expected_metadata: dict[str, Any]
    ) -> np.ndarray | None:
        if cache_path is None:
            return None
        dimension_getter = getattr(
            self._model,
            "get_embedding_dimension",
            self._model.get_sentence_embedding_dimension,
        )
        expected_dimension = dimension_getter()
        try:
            with np.load(cache_path, allow_pickle=False) as stored:
                metadata = json.loads(str(stored["metadata"].item()))
                embeddings = np.asarray(stored["embeddings"])
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            EOFError,
            zipfile.BadZipFile,
        ):
            return None
        if metadata != expected_metadata:
            return None
        if (
            embeddings.dtype != np.float32
            or embeddings.ndim != 2
            or embeddings.shape[0] != len(self._chunks)
            or (expected_dimension is not None and embeddings.shape[1] != expected_dimension)
            or not np.isfinite(embeddings).all()
        ):
            return None
        return embeddings

    @staticmethod
    def _write_embedding_cache(
        cache_path: Path | None,
        metadata: dict[str, Any],
        embeddings: np.ndarray,
    ) -> None:
        if cache_path is None:
            return
        temp_name: str | None = None
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=cache_path.parent, suffix=".npz.tmp", delete=False
            ) as temp_file:
                temp_name = temp_file.name
                np.savez(
                    temp_file,
                    embeddings=embeddings,
                    metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                )
            os.replace(temp_name, cache_path)
        except OSError:
            return
        finally:
            if temp_name and os.path.exists(temp_name):
                try:
                    os.unlink(temp_name)
                except OSError:
                    pass

    @classmethod
    def from_files(
        cls,
        corpus_path: str | Path = DEFAULT_CORPUS_PATH,
        freeze_path: str | Path = DEFAULT_FREEZE_PATH,
        **kwargs: Any,
    ) -> DenseRetriever:
        """Load chunks validated against their freeze, then build the in-memory index."""
        chunks = load_chunks(corpus_path, freeze_path)
        return cls(chunks, **kwargs)

    def search(self, query: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        """Return the top cosine-similar chunks with citation fields, score, and rank."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not isinstance(query, str):
            raise TypeError("query must be a string.")
        if not query.strip():
            return []

        query_embedding = np.asarray(
            self._model.encode(
                f"query: {query.strip()}",
                batch_size=1,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ),
            dtype=np.float32,
        ).reshape(-1)
        if query_embedding.shape[0] != self._embeddings.shape[1]:
            raise ValueError(
                "The query embedding dimension does not match the indexed corpus: "
                f"{query_embedding.shape[0]} != {self._embeddings.shape[1]}."
            )

        scores = self._embeddings @ query_embedding
        ranked_indices = np.argsort(-scores, kind="stable")[:top_k]
        results = []
        for rank, index in enumerate(ranked_indices, start=1):
            result = {field: self._chunks[int(index)][field] for field in RESULT_FIELDS}
            result["score"] = float(scores[index])
            result["rank"] = rank
            results.append(result)
        return results
