"""Multilingual dense retrieval over the frozen InsuRAG chunk corpus."""
from __future__ import annotations

from collections.abc import Iterable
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

        document_inputs = [f"passage: {chunk['text']}" for chunk in self._chunks]
        self._embeddings = np.asarray(
            self._model.encode(
                document_inputs,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ),
            dtype=np.float32,
        )
        if self._embeddings.ndim != 2 or self._embeddings.shape[0] != len(self._chunks):
            raise ValueError(
                "The embedding model returned an unexpected corpus embedding shape "
                f"{self._embeddings.shape!r} for {len(self._chunks)} chunks."
            )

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
