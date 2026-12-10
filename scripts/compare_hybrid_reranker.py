"""Compare hybrid@k with a pinned cross-encoder reranking hybrid candidate pool."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from sentence_transformers import CrossEncoder

from compare_retrieval import (
    DEFAULT_MODEL_NAME, DEFAULT_MODEL_REVISION, build_retrievers,
    load_and_map_questions, read_json_object,
)
from insurag.retrieval.bm25 import DEFAULT_CORPUS_PATH, DEFAULT_FREEZE_PATH, load_chunks
from retrieval_eval_utils import binary_ndcg, metric_summary, review_provenance

DEFAULT_QUESTIONS = ROOT / "data/annotations/eval_set_v2_draft.json"
DEFAULT_REVIEW = ROOT / "data/annotations/eval_set_v2_review_record.json"
DEFAULT_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DEFAULT_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"


def _metric_row(question: dict[str, Any], ranked: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    relevant = question["relevant_keys"]
    scored = question["answerability"] in {"answerable", "ambiguous"} and bool(relevant)
    ranked_keys = []
    for item in ranked[:top_k]:
        keys = set()
        location = item.get("location", {})
        start = location.get("page_start")
        end = location.get("page_end", start)
        if isinstance(start, int) and isinstance(end, int):
            keys.update(("page", item["source_id"], page) for page in range(start, end + 1))
        keys.add(("chunk", item["chunk_id"]))
        ranked_keys.append(keys)
    found = set().union(*ranked_keys) & relevant if ranked_keys else set()
    hits = [rank for rank, keys in enumerate(ranked_keys, 1) if keys & relevant]
    return {
        "scored": scored,
        "answerability": question["answerability"],
        "recall": len(found) / len(relevant) if scored else None,
        "reciprocal_rank": (1 / hits[0] if hits else 0.0) if scored else None,
        "ndcg": binary_ndcg(relevant, ranked_keys, top_k) if scored else None,
    }


def rerank_candidates(candidates: list[dict[str, Any]], scores: Any, top_k: int) -> list[dict[str, Any]]:
    """Sort candidates by cross-encoder score, preserving hybrid order on ties."""
    ordered = sorted(zip(candidates, scores, strict=True),
                     key=lambda pair: (-float(pair[1]), pair[0].get("rank", 0)))
    return [
        {**candidate, "reranker_score": float(score), "reranker_rank": rank}
        for rank, (candidate, score) in enumerate(ordered[:top_k], 1)
    ]


def _summaries(rows: list[dict[str, Any]], raw_questions: dict[str, dict[str, Any]], top_k: int) -> dict[str, Any]:
    overall = metric_summary(rows, top_k)
    slices = {}
    for row in rows:
        slice_name = raw_questions[row["question_id"]].get("primary_slice", "unknown")
        slices.setdefault(slice_name, []).append(row)
    return {"overall": overall, "by_primary_slice": {
        name: metric_summary(items, top_k) for name, items in sorted(slices.items())
    }}


def run(*, questions_path: Path, review_path: Path, corpus_path: Path, freeze_path: Path,
        output_path: Path, top_k: int = 5, candidate_k: int = 20,
        model_name: str = DEFAULT_MODEL_NAME, model_revision: str = DEFAULT_MODEL_REVISION,
        reranker_name: str = DEFAULT_MODEL, reranker_revision: str = DEFAULT_REVISION,
        device: str = "cpu", local_files_only: bool = False) -> dict[str, Any]:
    if candidate_k < top_k:
        raise ValueError("candidate depth must be at least the final top-k")
    freeze = read_json_object(freeze_path, "Corpus freeze")
    chunks = load_chunks(corpus_path, freeze_path)
    dataset, questions, relevance_method = load_and_map_questions(
        questions_path, freeze, chunks, corpus_path, freeze_path,
    )
    review = read_json_object(review_path, "Review record")
    provenance = review_provenance(dataset, review)
    if not provenance["independent_review_validated"]:
        raise ValueError("reranker experiment requires independently reviewed evaluation questions")
    raw_questions = {question["id"]: question for question in dataset["questions"]}
    bm25, dense, hybrid = build_retrievers(chunks, model_name=model_name,
        model_revision=model_revision, device=device, local_files_only=local_files_only)
    reranker = CrossEncoder(reranker_name, revision=reranker_revision,
                            max_length=512, device=device, local_files_only=local_files_only)
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    baseline_rows = []
    reranked_rows = []
    details = []
    retrieval_seconds = rerank_seconds = 0.0
    start_total = time.perf_counter()
    for question in questions:
        start = time.perf_counter()
        candidates = hybrid.search(question["question"], top_k=candidate_k)
        retrieval_seconds += time.perf_counter() - start
        baseline_rows.append({"question_id": question["id"], **_metric_row(question, candidates, top_k)})
        pairs = [(question["question"], item["text"]) for item in candidates]
        start = time.perf_counter()
        scores = reranker.predict(pairs, batch_size=32, show_progress_bar=False)
        rerank_seconds += time.perf_counter() - start
        rescored = rerank_candidates(candidates, scores, top_k)
        ranked = []
        for item in rescored:
            record = dict(chunks_by_id[item["chunk_id"]])
            record["reranker_score"] = item["reranker_score"]
            record["rank"] = item["reranker_rank"]
            ranked.append(record)
        reranked_rows.append({"question_id": question["id"], **_metric_row(question, ranked, top_k)})
        pool = candidates[:candidate_k]
        details.append({
            "question_id": question["id"], "primary_slice": raw_questions[question["id"]].get("primary_slice"),
            "answerability": question["answerability"],
            "hybrid_top_k_ids": [item["chunk_id"] for item in candidates[:top_k]],
            "candidate_pool_ids": [item["chunk_id"] for item in pool],
            "reranked_top_k": [{"chunk_id": item["chunk_id"], "score": item["reranker_score"]} for item in ranked],
            "hybrid": baseline_rows[-1], "hybrid_reranked": reranked_rows[-1],
        })
    elapsed = time.perf_counter() - start_total
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dataset_id": dataset["dataset_id"], "question_set_sha256": provenance["question_set_sha256"],
        "review": provenance, "corpus_freeze_id": freeze["freeze_id"],
        "relevance_mapping": relevance_method,
        "settings": {"top_k": top_k, "candidate_depth": candidate_k,
            "retriever": "existing BM25 + multilingual-e5-small hybrid with RRF",
            "dense_model": model_name, "dense_revision": model_revision,
            "reranker_model": reranker_name, "reranker_revision": reranker_revision,
            "device": device, "batch_size": 32, "max_length": 512,
            "latency_seconds": {"candidate_retrieval_total": retrieval_seconds,
                "reranking_total": rerank_seconds, "experiment_total": elapsed},
            "package_versions": {name: importlib.metadata.version(name) for name in
                ("sentence-transformers", "rank-bm25", "numpy")}},
        "metrics": {"hybrid_top_k": _summaries(baseline_rows, raw_questions, top_k),
            "hybrid_candidate_pool_reranked_top_k": _summaries(reranked_rows, raw_questions, top_k)},
        "questions": details,
        "limitations": [
            "Reranking cannot recover evidence outside the hybrid candidate pool.",
            "Metrics are retrieval-only; they do not measure answer correctness or citation quality.",
            "Profile screening is evaluated separately and is not used to personalize retrieval.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--review-record", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE_PATH)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/controlled_hybrid_reranker_v2.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--reranker-model", default=DEFAULT_MODEL)
    parser.add_argument("--reranker-revision", default=DEFAULT_REVISION)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    try:
        report = run(questions_path=args.questions, review_path=args.review_record,
            corpus_path=args.corpus, freeze_path=args.freeze, output_path=args.output,
            top_k=args.top_k, candidate_k=args.candidate_k, reranker_name=args.reranker_model,
            reranker_revision=args.reranker_revision, device=args.device,
            local_files_only=args.local_files_only)
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report["metrics"], indent=2))
    print(f"report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
