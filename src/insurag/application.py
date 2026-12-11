"""Application-level orchestration for retrieval and grounded answer generation."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from .generation.answer import Answer, Passage, build_context, generate_answer
from .retrieval.bm25 import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_FREEZE_PATH,
    BM25Retriever,
    load_chunks,
)
from .retrieval.dense import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_REVISION,
    DenseRetriever,
)
from .retrieval.hybrid import DEFAULT_RRF_C, HybridRetriever

RetrievalStrategy = Literal["bm25", "dense", "hybrid"]
ResultStatus = Literal[
    "answered",
    "partially_answered",
    "insufficient_evidence",
    "conflicting_evidence",
    "error",
]
DEFAULT_CONTEXT_MAX_CHARS = 18000
MAX_QUESTION_CHARS = 2000
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EMBEDDING_CACHE_PATH = PROJECT_ROOT / ".cache" / "insurag" / "embeddings"


class ApplicationConfigurationError(ValueError):
    """Raised when an application setting is invalid or required corpus data is unavailable."""


def _env_int(name: str, default: int, low: int, high: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ApplicationConfigurationError(f"{name} must be an integer") from exc
    if not low <= value <= high:
        raise ApplicationConfigurationError(f"{name} must be between {low} and {high}")
    return value


def _env_float(name: str, default: float, low: float, high: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ApplicationConfigurationError(f"{name} must be a number") from exc
    if not low <= value <= high:
        raise ApplicationConfigurationError(f"{name} must be between {low} and {high}")
    return value


@dataclass(frozen=True)
class ApplicationConfig:
    retrieval_strategy: RetrievalStrategy = "dense"
    top_k: int = 5
    context_max_chars: int = DEFAULT_CONTEXT_MAX_CHARS
    max_question_chars: int = MAX_QUESTION_CHARS
    corpus_path: Path = DEFAULT_CORPUS_PATH
    freeze_path: Path = DEFAULT_FREEZE_PATH
    embedding_model: str = DEFAULT_MODEL_NAME
    embedding_revision: str = DEFAULT_MODEL_REVISION
    embedding_batch_size: int = DEFAULT_BATCH_SIZE
    embedding_device: str | None = None
    embedding_cache_path: Path | None = DEFAULT_EMBEDDING_CACHE_PATH
    local_files_only: bool = False
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    hybrid_rrf_c: int = DEFAULT_RRF_C

    @classmethod
    def from_env(
        cls,
        *,
        retrieval_strategy: str | None = None,
        top_k: int | None = None,
    ) -> ApplicationConfig:
        strategy = (
            (retrieval_strategy or os.getenv("INSURAG_RETRIEVAL_STRATEGY", "dense"))
            .strip()
            .lower()
        )
        if strategy not in {"bm25", "dense", "hybrid"}:
            raise ApplicationConfigurationError(
                "INSURAG_RETRIEVAL_STRATEGY must be bm25, dense, or hybrid"
            )
        selected_top_k = (
            top_k
            if top_k is not None
            else _env_int("INSURAG_RETRIEVAL_TOP_K", 5, 1, 20)
        )
        if (
            isinstance(selected_top_k, bool)
            or not isinstance(selected_top_k, int)
            or not 1 <= selected_top_k <= 20
        ):
            raise ApplicationConfigurationError(
                "retrieval top_k must be between 1 and 20"
            )
        context_max_chars = _env_int(
            "INSURAG_CONTEXT_MAX_CHARS", DEFAULT_CONTEXT_MAX_CHARS, 1000, 200000
        )
        max_question_chars = _env_int(
            "INSURAG_MAX_QUESTION_CHARS", MAX_QUESTION_CHARS, 20, 10000
        )
        local_only = os.getenv("INSURAG_LOCAL_FILES_ONLY", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        cache_setting = os.getenv(
            "INSURAG_EMBEDDING_CACHE_PATH", str(DEFAULT_EMBEDDING_CACHE_PATH)
        ).strip()
        cache_path = Path(cache_setting) if cache_setting else None
        if cache_path is not None and not cache_path.is_absolute():
            cache_path = PROJECT_ROOT / cache_path
        return cls(
            retrieval_strategy=strategy,  # type: ignore[arg-type]
            top_k=selected_top_k,
            context_max_chars=context_max_chars,
            max_question_chars=max_question_chars,
            corpus_path=Path(
                os.getenv("INSURAG_CORPUS_PATH", str(DEFAULT_CORPUS_PATH))
            ),
            freeze_path=Path(
                os.getenv("INSURAG_FREEZE_PATH", str(DEFAULT_FREEZE_PATH))
            ),
            embedding_model=os.getenv("INSURAG_EMBEDDING_MODEL", DEFAULT_MODEL_NAME),
            embedding_revision=os.getenv(
                "INSURAG_EMBEDDING_REVISION", DEFAULT_MODEL_REVISION
            ),
            embedding_batch_size=_env_int(
                "INSURAG_EMBEDDING_BATCH_SIZE", DEFAULT_BATCH_SIZE, 1, 256
            ),
            embedding_device=os.getenv("INSURAG_EMBEDDING_DEVICE") or None,
            embedding_cache_path=cache_path,
            local_files_only=local_only,
            bm25_k1=_env_float("INSURAG_BM25_K1", 1.5, 0.01, 100.0),
            bm25_b=_env_float("INSURAG_BM25_B", 0.75, 0.0, 1.0),
            hybrid_rrf_c=_env_int("INSURAG_HYBRID_RRF_C", DEFAULT_RRF_C, 0, 1000),
        )


@dataclass
class QueryResult:
    question: str
    status: ResultStatus
    answer: Answer | None = None
    passages: list[Passage] = field(default_factory=list)
    passage_ranks: dict[str, int] = field(default_factory=dict)
    excluded_passages: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class QueryService:
    """Connect one reusable retriever to the existing grounded answer generator."""

    def __init__(
        self,
        *,
        config: ApplicationConfig,
        retriever: Any,
        chunks: list[dict[str, Any]],
        generator: Callable[..., Answer] = generate_answer,
        clock: Callable[[], float] = time.perf_counter,
        initialization_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.config = config
        self.retriever = retriever
        self._chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        self._generator = generator
        self._clock = clock
        self.initialization_metadata = initialization_metadata or {}
        self.corpus_freeze_id = chunks[0].get("corpus_freeze_id") if chunks else None

    def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        context: str | None = None,
    ) -> QueryResult:
        started = self._clock()
        selected_top_k = self.config.top_k if top_k is None else top_k
        if (
            isinstance(selected_top_k, bool)
            or not isinstance(selected_top_k, int)
            or not 1 <= selected_top_k <= 20
        ):
            return self._error(
                str(question) if isinstance(question, str) else "",
                "invalid_configuration",
                started,
            )
        if not isinstance(question, str):
            return self._error("", "invalid_question", started)
        normalized_question = " ".join(question.split())
        if not normalized_question:
            return self._error(normalized_question, "empty_question", started)
        if len(normalized_question) > self.config.max_question_chars:
            return self._error(normalized_question, "question_too_long", started)
        if context is not None and not isinstance(context, str):
            return self._error(normalized_question, "invalid_context", started)
        normalized_context = " ".join((context or "").split())
        if len(normalized_context) > self.config.max_question_chars:
            return self._error(normalized_question, "context_too_long", started)
        retrieval_query = (
            f"{normalized_question} {normalized_context}".strip()
            if normalized_context
            else normalized_question
        )

        retrieval_started = self._clock()
        try:
            retrieved = self.retriever.search(retrieval_query, top_k=selected_top_k)
            candidates, ranks = self._to_passages(retrieved)
        except Exception:  # noqa: BLE001 - return a sanitized query-level failure for any retriever exception.
            return self._error(
                normalized_question,
                "retrieval_failed",
                started,
                metadata={"retrieval_ms": self._elapsed_ms(retrieval_started)},
            )
        retrieval_ms = self._elapsed_ms(retrieval_started)

        selection_started = self._clock()
        selected, selected_ranks, excluded = select_evidence_context(
            candidates, ranks, self.config.context_max_chars
        )
        context_selection_ms = self._elapsed_ms(selection_started)
        generation_started = self._clock()
        try:
            answer = self._generator(normalized_question, selected)
        except Exception:  # noqa: BLE001 - provider failures must not leak raw exception details.
            return self._error(
                normalized_question,
                "generation_failed",
                started,
                passages=selected,
                passage_ranks=selected_ranks,
                excluded_passages=excluded,
                metadata={
                    "retrieval_ms": retrieval_ms,
                    "context_selection_ms": context_selection_ms,
                    "generation_and_verification_ms": self._elapsed_ms(
                        generation_started
                    ),
                },
            )
        generation_and_verification_ms = self._elapsed_ms(generation_started)

        if answer.evidence_sufficiency == "conflicting":
            status = "conflicting_evidence"
        elif answer.status == "answered":
            status = "answered"
        elif answer.status == "partially_answered":
            status = "partially_answered"
        elif answer.status == "abstained":
            status = "insufficient_evidence"
        else:
            status = "error"

        warnings = []
        if excluded:
            warnings.append(
                "Some retrieved passages were excluded to stay within the configured context character budget."
            )
        if answer.evidence_sufficiency == "conflicting":
            warnings.append(
                "The supplied passages contain conflicting evidence; check the cited source details."
            )
        if any(
            claim.temporal_status in {"historical", "superseded", "unknown"}
            for claim in answer.claims
        ):
            warnings.append(
                "At least one answer claim has unresolved or historical source applicability."
            )
        latency_ms = self._elapsed_ms(started)
        return QueryResult(
            question=normalized_question,
            status=status,
            answer=answer,
            passages=selected,
            passage_ranks=selected_ranks,
            excluded_passages=excluded,
            warnings=warnings,
            metadata={
                "retrieval_strategy": self.config.retrieval_strategy,
                "top_k": selected_top_k,
                "retrieved_count": len(retrieved),
                "included_count": len(selected),
                "excluded_count": len(excluded),
                "context_max_chars": self.config.context_max_chars,
                "corpus_freeze_id": self.corpus_freeze_id,
                "generation_model": answer.generation_model or answer.model,
                "final_provider": answer.final_provider,
                "retry_count": answer.retry_count,
                "failover_used": answer.failover_used,
                "latency_ms": latency_ms,
                "request_processing_ms": latency_ms,
                "retrieval_ms": retrieval_ms,
                "context_selection_ms": context_selection_ms,
                "generation_and_verification_ms": generation_and_verification_ms,
                **self.initialization_metadata,
                **getattr(self, "runtime_metadata", {}),
                "generation_request_ms": answer.generation_request_ms,
                "verification_request_ms": answer.verification_request_ms,
                "provider_retry_wait_ms": answer.provider_retry_wait_ms,
                "input_tokens": answer.input_tokens,
                "output_tokens": answer.output_tokens,
                "citation_validation_status": answer.citation_validation_status,
                "evidence_sufficiency": answer.evidence_sufficiency,
            },
        )

    def _to_passages(self, retrieved: Any) -> tuple[list[Passage], dict[str, int]]:
        if not isinstance(retrieved, list):
            raise TypeError("retriever returned a malformed result")
        passages: list[Passage] = []
        ranks: dict[str, int] = {}
        seen: set[str] = set()
        for rank, item in enumerate(retrieved, start=1):
            if not isinstance(item, dict):
                raise TypeError("retriever returned a malformed result")
            chunk_id = item.get("chunk_id")
            if not isinstance(chunk_id, str) or chunk_id not in self._chunks_by_id:
                raise ValueError("retriever returned an unknown chunk")
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            canonical = self._chunks_by_id[chunk_id]
            metadata = (
                canonical.get("metadata")
                if isinstance(canonical.get("metadata"), dict)
                else {}
            )
            source_status = metadata.get("source_status") or canonical.get(
                "source_status"
            )
            if source_status not in {"current", "historical", "superseded"}:
                source_status = None
            try:
                passage = Passage(
                    chunk_id=chunk_id,
                    source_id=canonical["source_id"],
                    source_title=canonical["source_title"],
                    location=canonical["location"],
                    text=canonical["text"],
                    document_type=(
                        metadata.get("document_type")
                        or canonical.get("document_type")
                        or canonical.get("source_type")
                    ),
                    document_version=metadata.get("document_version")
                    or canonical.get("document_version"),
                    publication_date=canonical.get("publication_date")
                    or metadata.get("publication_date"),
                    effective_date=canonical.get("effective_date")
                    or metadata.get("effective_date"),
                    amendment_date=canonical.get("amendment_date")
                    or metadata.get("amendment_date"),
                    source_status=source_status,
                    issuing_authority=canonical.get("issuing_authority")
                    or metadata.get("issuing_authority"),
                    corpus_freeze_id=canonical.get("corpus_freeze_id"),
                )
            except (KeyError, ValidationError) as exc:
                raise ValueError(
                    "retriever returned a passage with incomplete metadata"
                ) from exc
            passages.append(passage)
            ranks[chunk_id] = int(item.get("rank", rank))
        return passages, ranks

    def _error(
        self,
        question: str,
        code: str,
        started: float,
        *,
        passages: list[Passage] | None = None,
        passage_ranks: dict[str, int] | None = None,
        excluded_passages: list[dict[str, str]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> QueryResult:
        messages = {
            "invalid_question": "Enter a question using plain text.",
            "invalid_configuration": "The retrieval settings are invalid. Choose a top-k value from 1 to 20.",
            "empty_question": "Enter a question before submitting.",
            "question_too_long": "That question is too long. Shorten it and try again.",
            "invalid_context": "The optional context must be plain text.",
            "context_too_long": "That context is too long. Shorten it and try again.",
            "retrieval_failed": "InsuRAG could not search the frozen corpus. Check the corpus and retrieval model configuration.",
            "generation_failed": "InsuRAG could not complete answer generation. Check provider configuration and try again.",
        }
        return QueryResult(
            question=question,
            status="error",
            passages=passages or [],
            passage_ranks=passage_ranks or {},
            excluded_passages=excluded_passages or [],
            error_message=messages[code],
            metadata={
                "retrieval_strategy": self.config.retrieval_strategy,
                "top_k": self.config.top_k,
                "error_code": code,
                "latency_ms": self._elapsed_ms(started),
                "corpus_freeze_id": self.corpus_freeze_id,
                **self.initialization_metadata,
                **getattr(self, "runtime_metadata", {}),
                **(metadata or {}),
            },
        )

    def _elapsed_ms(self, started: float) -> float:
        return round(max(0.0, self._clock() - started) * 1000, 2)


def select_evidence_context(
    candidates: list[Passage],
    candidate_ranks: dict[str, int],
    max_chars: int,
) -> tuple[list[Passage], dict[str, int], list[dict[str, str]]]:
    """Keep ranked whole passages that fit; never truncate source evidence."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    selected: list[Passage] = []
    ranks: dict[str, int] = {}
    excluded: list[dict[str, str]] = []
    seen: set[str] = set()
    for rank, passage in enumerate(candidates, start=1):
        passage_id = passage.chunk_id or f"{passage.source_id}:{rank}"
        if passage_id in seen:
            excluded.append(
                {"passage_id": passage_id, "reason": "duplicate passage ID"}
            )
            continue
        seen.add(passage_id)
        proposed = [*selected, passage]
        if len(build_context(proposed)) > max_chars:
            excluded.append(
                {
                    "passage_id": passage_id,
                    "reason": "context character budget exceeded",
                }
            )
            continue
        selected.append(passage)
        ranks[passage_id] = candidate_ranks.get(passage_id, rank)
    return selected, ranks, excluded


def build_query_service(config: ApplicationConfig | None = None) -> QueryService:
    """Load and validate the frozen corpus, then build one configured retriever."""
    config = config or ApplicationConfig.from_env()
    initialization_started = time.perf_counter()
    corpus_started = time.perf_counter()
    try:
        chunks = load_chunks(config.corpus_path, config.freeze_path)
    except (OSError, ValueError, TypeError) as exc:
        raise ApplicationConfigurationError(
            "The frozen corpus could not be loaded or validated"
        ) from exc
    corpus_load_ms = round((time.perf_counter() - corpus_started) * 1000, 2)
    retriever_started = time.perf_counter()
    strategy = config.retrieval_strategy
    if strategy == "bm25":
        retriever = BM25Retriever(chunks, k1=config.bm25_k1, b=config.bm25_b)
    elif strategy == "dense":
        retriever = DenseRetriever(
            chunks,
            model_name=config.embedding_model,
            revision=config.embedding_revision,
            batch_size=config.embedding_batch_size,
            device=config.embedding_device,
            local_files_only=config.local_files_only,
            embedding_cache_dir=config.embedding_cache_path,
        )
    elif strategy == "hybrid":
        retriever = HybridRetriever.from_chunks(
            chunks,
            rrf_c=config.hybrid_rrf_c,
            bm25_k1=config.bm25_k1,
            bm25_b=config.bm25_b,
            model_name=config.embedding_model,
            revision=config.embedding_revision,
            batch_size=config.embedding_batch_size,
            device=config.embedding_device,
            local_files_only=config.local_files_only,
            embedding_cache_dir=config.embedding_cache_path,
        )
    else:
        raise ApplicationConfigurationError("Unsupported retrieval strategy")
    retriever_build_ms = round((time.perf_counter() - retriever_started) * 1000, 2)
    initialization_metadata = {
        "corpus_load_ms": corpus_load_ms,
        "retriever_build_ms": retriever_build_ms,
        "query_service_initialization_ms": round(
            (time.perf_counter() - initialization_started) * 1000, 2
        ),
        **getattr(retriever, "performance_metadata", {}),
        **getattr(getattr(retriever, "dense", None), "performance_metadata", {}),
    }
    return QueryService(
        config=config,
        retriever=retriever,
        chunks=chunks,
        initialization_metadata=initialization_metadata,
    )
