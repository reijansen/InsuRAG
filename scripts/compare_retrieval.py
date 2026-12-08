"""Compare BM25, multilingual dense, and hybrid retrieval on one frozen corpus."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from insurag.retrieval.bm25 import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_FREEZE_PATH,
    RESULT_FIELDS,
    TOKEN_PATTERN,
    BM25Retriever,
    load_chunks,
)
from insurag.retrieval.dense import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_REVISION,
    DenseRetriever,
)
from insurag.retrieval.hybrid import DEFAULT_RRF_C, HybridRetriever

DEFAULT_QUESTIONS_PATH = ROOT / "data" / "annotations" / "eval_set.json"
SCORED_LABELS = {"answerable", "ambiguous"}
ALL_LABELS = SCORED_LABELS | {"unanswerable"}
PREVIEW_CHARS = 240


def read_json_object(path: Path, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"{description} file not found: {path}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"{description} file is not valid UTF-8: {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {description} file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise TypeError(f"{description} file must contain a JSON object: {path}")
    return value


def _page_key(source_id: str, page: int) -> tuple[str, str, int]:
    return ("page", source_id, page)


def _chunk_key(chunk_id: str) -> tuple[str, str]:
    return ("chunk", chunk_id)


def _record_keys(record: dict[str, Any]) -> set[tuple[Any, ...]]:
    keys: set[tuple[Any, ...]] = {_chunk_key(record["chunk_id"])}
    page = record["location"].get("page_start")
    if isinstance(page, int) and not isinstance(page, bool):
        keys.add(_page_key(record["source_id"], page))
    return keys


def load_and_map_questions(
    path: Path,
    freeze: dict[str, Any],
    chunks: list[dict[str, Any]],
    annotation_corpus_path: Path,
    annotation_freeze_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    dataset = read_json_object(path, "Evaluation question set")
    selected_freeze_id = freeze.get("freeze_id")
    annotation_freeze_id = dataset.get("corpus_freeze_id")
    if not isinstance(selected_freeze_id, str) or not selected_freeze_id.strip():
        raise ValueError("Selected freeze must contain a non-empty 'freeze_id'.")
    if not isinstance(annotation_freeze_id, str) or not annotation_freeze_id.strip():
        raise ValueError(f"Evaluation question set {path} must contain a non-empty 'corpus_freeze_id'.")

    page_mapping = annotation_freeze_id != selected_freeze_id
    if page_mapping and freeze.get("scope_change_from") != annotation_freeze_id:
        raise ValueError(
            f"Question set is for freeze {annotation_freeze_id!r}, but selected corpus freeze is "
            f"{selected_freeze_id!r}. Page-level relevance mapping is allowed only when the selected "
            "freeze directly names the annotation freeze in 'scope_change_from'."
        )
    annotation_chunks_by_id: dict[str, dict[str, Any]] = {}
    if page_mapping:
        annotation_freeze = read_json_object(annotation_freeze_path, "Annotation corpus freeze")
        if annotation_freeze.get("freeze_id") != annotation_freeze_id:
            raise ValueError(
                f"Evaluation set freeze {annotation_freeze_id!r} does not match annotation freeze file "
                f"{annotation_freeze_path} ({annotation_freeze.get('freeze_id')!r})."
            )
        annotation_chunks = load_chunks(annotation_corpus_path, annotation_freeze_path)
        annotation_chunks_by_id = {chunk["chunk_id"]: chunk for chunk in annotation_chunks}

    questions = dataset.get("questions")
    if not isinstance(questions, list):
        raise TypeError(f"Evaluation question set {path} must contain a 'questions' array.")

    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    pages = {
        _page_key(chunk["source_id"], chunk["location"]["page_start"])
        for chunk in chunks
        if isinstance(chunk.get("location"), dict)
        and isinstance(chunk["location"].get("page_start"), int)
        and not isinstance(chunk["location"].get("page_start"), bool)
    }
    seen_ids: set[str] = set()
    prepared: list[dict[str, Any]] = []
    for index, question in enumerate(questions):
        where = f"{path}: questions[{index}]"
        if not isinstance(question, dict):
            raise TypeError(f"{where} must be a JSON object.")
        question_id = question.get("id")
        if not isinstance(question_id, str) or not question_id.strip() or question_id in seen_ids:
            raise ValueError(f"{where} must have a unique, non-empty string 'id'.")
        seen_ids.add(question_id)
        query = question.get("question")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"{where} ({question_id}) needs a non-empty 'question'.")
        label = question.get("answerability")
        if not isinstance(label, str) or label not in ALL_LABELS:
            raise ValueError(f"{where} ({question_id}) has unsupported answerability {label!r}.")
        support_ids = question.get("supporting_chunk_ids")
        if not isinstance(support_ids, list) or any(not isinstance(cid, str) or not cid.strip() for cid in support_ids):
            raise ValueError(f"{where} ({question_id}) needs a list of non-empty supporting_chunk_ids.")
        if len(support_ids) != len(set(support_ids)):
            raise ValueError(f"{where} ({question_id}) contains duplicate supporting_chunk_ids.")

        relevant_keys: set[tuple[Any, ...]] = set()
        for chunk_id in support_ids:
            if not page_mapping:
                if chunk_id not in chunks_by_id:
                    raise ValueError(
                        f"{where} ({question_id}) references missing chunk ID {chunk_id!r}; "
                        "check that the selected corpus matches the question set."
                    )
                relevant_keys.add(_chunk_key(chunk_id))
                continue

            original = annotation_chunks_by_id.get(chunk_id)
            if original is None:
                raise ValueError(
                    f"{where} ({question_id}) references chunk ID {chunk_id!r} that is absent from "
                    f"the annotation corpus {annotation_corpus_path}."
                )
            original_page = original["location"].get("page_start")
            if isinstance(original_page, int) and not isinstance(original_page, bool):
                page_key = _page_key(original["source_id"], original_page)
                if page_key not in pages:
                    raise ValueError(
                        f"{where} ({question_id}) cannot map supporting chunk {chunk_id!r}: "
                        "its source page is absent from the selected corpus."
                    )
                relevant_keys.add(page_key)
            elif chunk_id in chunks_by_id:
                relevant_keys.add(_chunk_key(chunk_id))
            else:
                raise ValueError(
                    f"{where} ({question_id}) cannot map non-page supporting chunk {chunk_id!r}: "
                    "it is absent from the selected corpus."
                )

        prepared.append({
            "id": question_id,
            "question": query,
            "answerability": label,
            "supporting_chunk_ids": support_ids,
            "relevant_keys": relevant_keys,
        })

    method = "source-page relevance (any retrieved child chunk counts)" if page_mapping else "exact chunk-ID relevance"
    return dataset, prepared, method


def score_results(
    questions: list[dict[str, Any]],
    retriever: Any,
    top_k: int,
) -> list[dict[str, Any]]:
    reports = []
    for question in questions:
        ranked = retriever.search(question["question"], top_k=top_k)
        relevant = question["relevant_keys"]
        scored = question["answerability"] in SCORED_LABELS and bool(relevant)
        found_ranks = [
            rank for rank, item in enumerate(ranked, start=1)
            if _record_keys(item) & relevant
        ]
        recall = (
            len(set().union(*(_record_keys(item) for item in ranked)) & relevant) / len(relevant)
            if scored else None
        )
        reciprocal_rank = (1 / min(found_ranks) if found_ranks else 0.0) if scored else None
        reports.append({
            "question_id": question["id"],
            "answerability": question["answerability"],
            "scored": scored,
            "hit_status": "HIT" if found_ranks else ("MISS" if scored else "NOT SCORED"),
            "supporting_chunk_ids": question["supporting_chunk_ids"],
            "relevant_keys": sorted([list(key) for key in relevant]),
            "recall": recall,
            "reciprocal_rank": reciprocal_rank,
            "retrieved_ids": [item["chunk_id"] for item in ranked],
            "ranked": ranked,
        })
    return reports


def summarize(reports: list[dict[str, Any]], top_k: int) -> dict[str, dict[str, float | int | None]]:
    summary: dict[str, dict[str, float | int | None]] = {}
    scored = [report for report in reports if report["scored"]]
    for label in ("answerable", "ambiguous", "overall"):
        items = scored if label == "overall" else [r for r in scored if r["answerability"] == label]
        summary[label] = {
            "eligible_questions": len(items),
            "recall_at_k": sum(r["recall"] for r in items) / len(items) if items else None,
            "mrr": sum(r["reciprocal_rank"] for r in items) / len(items) if items else None,
        }
    return summary


def _display_summary(name: str, metrics: dict[str, dict[str, float | int | None]], top_k: int) -> None:
    print(f"\n{name} metrics (macro-average over eligible questions):")
    for label in ("answerable", "ambiguous", "overall"):
        values = metrics[label]
        recall = "n/a" if values["recall_at_k"] is None else f"{values['recall_at_k']:.3f}"
        mrr = "n/a" if values["mrr"] is None else f"{values['mrr']:.3f}"
        print(f"  {label}: n={values['eligible_questions']} Recall@{top_k}={recall} MRR={mrr}")


def _preview(text: str) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= PREVIEW_CHARS else compact[: PREVIEW_CHARS - 1].rstrip() + "…"


def print_report(
    dataset: dict[str, Any],
    questions: list[dict[str, Any]],
    bm25_reports: list[dict[str, Any]],
    dense_reports: list[dict[str, Any]],
    hybrid_reports: list[dict[str, Any]],
    settings: dict[str, Any],
    relevance_method: str,
    top_k: int,
) -> dict[str, Any]:
    bm25_metrics = summarize(bm25_reports, top_k)
    dense_metrics = summarize(dense_reports, top_k)
    hybrid_metrics = summarize(hybrid_reports, top_k)
    print("PROVISIONAL BM25, DENSE, AND HYBRID RETRIEVAL COMPARISON")
    print(
        f"Corpus freeze: {settings['corpus_freeze_id']} | Dataset: {dataset.get('dataset_id')} "
        f"({dataset.get('review_status')}) | top_k={top_k}"
    )
    print(f"Relevance: {relevance_method}")
    print("BM25, cosine similarity, and RRF scores use different scales; compare ranking metrics, not raw scores.")
    _display_summary("BM25", bm25_metrics, top_k)
    _display_summary("Dense", dense_metrics, top_k)
    _display_summary("Hybrid (RRF)", hybrid_metrics, top_k)

    print("\nPer-question comparison:")
    for question, bm25, dense, hybrid in zip(questions, bm25_reports, dense_reports, hybrid_reports):
        print(f"  {question['id']} | {question['answerability']} | supporting IDs={question['supporting_chunk_ids'] or '[]'}")
        for name, report in (("BM25", bm25), ("Dense", dense), ("Hybrid", hybrid)):
            recall = "n/a" if report["recall"] is None else f"{report['recall']:.3f}"
            rr = "n/a" if report["reciprocal_rank"] is None else f"{report['reciprocal_rank']:.3f}"
            print(
                f"    {name}: {report['hit_status']} Recall@{top_k}={recall} "
                f"RR={rr} retrieved={report['retrieved_ids']}"
            )

    print("\nManual inspection only (unanswerable or unsupported questions; excluded from metrics):")
    for question, bm25, dense, hybrid in zip(questions, bm25_reports, dense_reports, hybrid_reports):
        if bm25["scored"]:
            continue
        print(f"  {question['id']} | {question['answerability']} | {question['question']}")
        for name, report in (("BM25", bm25), ("Dense", dense), ("Hybrid", hybrid)):
            print(f"    {name}:")
            if not report["ranked"]:
                print("      No results.")
            for item in report["ranked"]:
                print(
                    f"      [{item['rank']}] score={item['score']:.4f} {item['source_title']} "
                    f"{json.dumps(item['location'], ensure_ascii=False, sort_keys=True)} "
                    f"{item['chunk_id']}"
                )
                print(f"        {_preview(item['text'])}")

    return {
        "generated_at_utc": settings["generated_at_utc"],
        "dataset": {
            "dataset_id": dataset.get("dataset_id"),
            "review_status": dataset.get("review_status"),
            "annotation_corpus_freeze_id": dataset.get("corpus_freeze_id"),
        },
        "settings": settings,
        "relevance_method": relevance_method,
        "score_scale_note": "BM25, dense similarity, and RRF fused scores are not directly comparable.",
        "metrics": {"bm25": bm25_metrics, "dense": dense_metrics, "hybrid": hybrid_metrics},
        "questions": [
            {
                "question_id": q["id"],
                "answerability": q["answerability"],
                "scored": bm["scored"],
                "supporting_chunk_ids": q["supporting_chunk_ids"],
                "relevant_keys": bm["relevant_keys"],
                "bm25": _machine_result(bm),
                "dense": _machine_result(de),
                "hybrid": _machine_result(hy),
            }
            for q, bm, de, hy in zip(questions, bm25_reports, dense_reports, hybrid_reports)
        ],
    }


def _machine_result(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "hit_status": report["hit_status"],
        "recall_at_k": report["recall"],
        "reciprocal_rank": report["reciprocal_rank"],
        "retrieved_ids": report["retrieved_ids"],
        "results": [
            {
                **{field: item[field] for field in RESULT_FIELDS},
                **{
                    key: item[key]
                    for key in (
                        "score", "rank", "bm25_rank", "bm25_score", "dense_rank", "dense_score"
                    )
                    if key in item
                },
            }
            for item in report["ranked"]
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=5, help="maximum results per retriever (default: 5)")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH, help="evaluation question set JSON")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH, help="frozen JSONL chunk corpus")
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE_PATH, help="matching corpus freeze JSON")
    parser.add_argument(
        "--annotation-corpus",
        type=Path,
        default=DEFAULT_CORPUS_PATH,
        help="corpus containing the IDs used by annotations (needed when freeze IDs differ)",
    )
    parser.add_argument(
        "--annotation-freeze",
        type=Path,
        default=DEFAULT_FREEZE_PATH,
        help="freeze matching --annotation-corpus (needed when freeze IDs differ)",
    )
    parser.add_argument("--bm25-k1", type=float, default=1.5, help="BM25 k1 setting (default: 1.5)")
    parser.add_argument("--bm25-b", type=float, default=0.75, help="BM25 b setting (default: 0.75)")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="Sentence Transformers model ID or path")
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION, help="model revision (default: pinned revision)")
    parser.add_argument("--hybrid-rrf-c", type=int, default=DEFAULT_RRF_C, help="RRF rank constant (default: 60)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="dense embedding batch size")
    parser.add_argument("--max-seq-length", type=int, help="optional dense model sequence-length override")
    parser.add_argument("--device", help="Sentence Transformers device, such as cpu or cuda")
    parser.add_argument("--local-files-only", action="store_true", help="require the model to exist in the local cache/path")
    parser.add_argument("--output", type=Path, help="optional path for a machine-readable JSON report")
    args = parser.parse_args(argv)

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")
    if args.bm25_k1 <= 0:
        parser.error("--bm25-k1 must be greater than 0.")
    if not 0 <= args.bm25_b <= 1:
        parser.error("--bm25-b must be between 0 and 1.")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")
    if args.max_seq_length is not None and args.max_seq_length < 1:
        parser.error("--max-seq-length must be at least 1.")
    if args.hybrid_rrf_c < 0:
        parser.error("--hybrid-rrf-c must be non-negative.")

    try:
        freeze = read_json_object(args.freeze, "Corpus freeze")
        chunks = load_chunks(args.corpus, args.freeze)
        dataset, questions, relevance_method = load_and_map_questions(
            args.questions,
            freeze,
            chunks,
            args.annotation_corpus,
            args.annotation_freeze,
        )
        bm25 = BM25Retriever(chunks, k1=args.bm25_k1, b=args.bm25_b)
        dense = DenseRetriever(
            chunks,
            model_name=args.model_name,
            revision=args.model_revision,
            batch_size=args.batch_size,
            max_seq_length=args.max_seq_length,
            device=args.device,
            local_files_only=args.local_files_only,
        )
        hybrid = HybridRetriever(bm25, dense, rrf_c=args.hybrid_rrf_c)
        bm25_reports = score_results(questions, bm25, args.top_k)
        dense_reports = score_results(questions, dense, args.top_k)
        hybrid_reports = score_results(questions, hybrid, args.top_k)
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
        parser.error(str(exc))

    settings = {
        "generated_at_utc": datetime.now().astimezone(UTC).isoformat(),
        "corpus_freeze_id": freeze["freeze_id"],
        "corpus_path": str(args.corpus),
        "top_k": args.top_k,
        "bm25": {
            "tokenizer": "Unicode NFKC then case-fold; regex lexical terms retain numeric and internal punctuation",
            "token_pattern": TOKEN_PATTERN.pattern,
            "k1": args.bm25_k1,
            "b": args.bm25_b,
        },
        "dense": {
            "model_name": dense.model_name,
            "model_revision": dense.model_revision,
            "batch_size": dense.batch_size,
            "max_seq_length": dense.max_seq_length,
            "query_prefix": dense.query_prefix,
            "document_prefix": dense.document_prefix,
            "normalize_embeddings": dense.normalize_embeddings,
            "similarity_method": dense.similarity_method,
            "requested_device": args.device,
        },
        "hybrid": {
            "method": "Reciprocal Rank Fusion",
            "rrf_c": hybrid.rrf_c,
            "formula": "sum(1 / (rrf_c + rank)) across component retrievers",
            "component_candidate_depth": args.top_k,
            "tie_breaking": "fused score descending, best component rank ascending, then BM25-first deterministic encounter order",
        },
    }
    report = print_report(
        dataset,
        questions,
        bm25_reports,
        dense_reports,
        hybrid_reports,
        settings,
        relevance_method,
        args.top_k,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nMachine-readable report written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
