"""Measure model initialization and warm hybrid-candidate/reranker latency."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from sentence_transformers import CrossEncoder  # noqa: E402

from compare_retrieval import (  # noqa: E402
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_REVISION,
    build_retrievers,
    load_and_map_questions,
    read_json_object,
)
from insurag.retrieval.bm25 import DEFAULT_CORPUS_PATH, DEFAULT_FREEZE_PATH, load_chunks  # noqa: E402
from retrieval_eval_utils import review_provenance  # noqa: E402
from analyze_reranker_report import DEFAULT_QUESTIONS, DEFAULT_REVIEW  # noqa: E402

MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MODEL_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"


def stratified_sample(questions: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Take examples in stable round-robin order across predeclared slices."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for question in questions:
        groups.setdefault(question.get("primary_slice", "unknown"), []).append(question)
    names = sorted(groups)
    selected = []
    depth = 0
    while len(selected) < limit:
        added = False
        for name in names:
            if depth < len(groups[name]) and len(selected) < limit:
                selected.append(groups[name][depth])
                added = True
        if not added:
            break
        depth += 1
    return selected


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"runs": 0, "mean_seconds": None, "median_seconds": None,
                "p95_seconds": None, "min_seconds": None, "max_seconds": None}
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, max(0, int(0.95 * len(ordered) + 0.999999) - 1))
    return {
        "runs": len(values),
        "mean_seconds": statistics.fmean(values),
        "median_seconds": statistics.median(values),
        "p95_seconds": ordered[p95_index],
        "min_seconds": min(values),
        "max_seconds": max(values),
    }


def run(*, questions_path: Path, review_path: Path, corpus_path: Path, freeze_path: Path,
        output_path: Path, candidate_k: int = 20, top_k: int = 5, limit: int = 12,
        runs: int = 3, warmup_queries: int = 1, device: str = "cpu",
        model_name: str = MODEL_NAME, model_revision: str = MODEL_REVISION,
        dense_model_name: str = DEFAULT_MODEL_NAME,
        dense_model_revision: str = DEFAULT_MODEL_REVISION,
        local_files_only: bool = True) -> dict[str, Any]:
    if candidate_k < top_k or limit < 1 or runs < 1 or warmup_queries < 0:
        raise ValueError("candidate depth, sample size, run count, or warm-up count is invalid")
    freeze = read_json_object(freeze_path, "Corpus freeze")
    chunks = load_chunks(corpus_path, freeze_path)
    dataset, prepared, _ = load_and_map_questions(
        questions_path, freeze, chunks, corpus_path, freeze_path,
    )
    review = read_json_object(review_path, "Review record")
    provenance = review_provenance(dataset, review)
    if not provenance["independent_review_validated"]:
        raise ValueError("latency benchmark requires an independently reviewed question set")
    raw_questions = {item["id"]: item for item in dataset["questions"]}
    for item in prepared:
        item["primary_slice"] = raw_questions[item["id"]].get("primary_slice", "unknown")
    sample = stratified_sample(prepared, limit)
    if not sample:
        raise ValueError("no questions available for latency assessment")

    started = time.perf_counter()
    _, _, hybrid = build_retrievers(
        chunks, model_name=dense_model_name, model_revision=dense_model_revision,
        device=device, local_files_only=local_files_only,
    )
    retrieval_index_init = time.perf_counter() - started
    started = time.perf_counter()
    reranker = CrossEncoder(
        model_name, revision=model_revision, max_length=512, device=device,
        local_files_only=local_files_only,
    )
    reranker_load = time.perf_counter() - started

    candidates_by_id = {item["id"]: hybrid.search(item["question"], top_k=candidate_k) for item in sample}
    warm_ids = [sample[index % len(sample)]["id"] for index in range(warmup_queries)]
    for question_id in warm_ids:
        question = next(item for item in sample if item["id"] == question_id)
        pairs = [(question["question"], row["text"]) for row in candidates_by_id[question_id]]
        reranker.predict(pairs, batch_size=32, show_progress_bar=False)

    retrieval_times: list[float] = []
    rerank_times: list[float] = []
    query_times: list[float] = []
    per_question: dict[str, dict[str, list[float]]] = {
        item["id"]: {"candidate_retrieval": [], "reranking": [], "combined": []}
        for item in sample
    }
    for _ in range(runs):
        for question in sample:
            started = time.perf_counter()
            candidates = hybrid.search(question["question"], top_k=candidate_k)
            retrieval_seconds = time.perf_counter() - started
            pairs = [(question["question"], row["text"]) for row in candidates]
            started = time.perf_counter()
            reranker.predict(pairs, batch_size=32, show_progress_bar=False)
            rerank_seconds = time.perf_counter() - started
            combined = retrieval_seconds + rerank_seconds
            retrieval_times.append(retrieval_seconds)
            rerank_times.append(rerank_seconds)
            query_times.append(combined)
            per_question[question["id"]]["candidate_retrieval"].append(retrieval_seconds)
            per_question[question["id"]]["reranking"].append(rerank_seconds)
            per_question[question["id"]]["combined"].append(combined)

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dataset_id": dataset["dataset_id"],
        "question_set_sha256": provenance["question_set_sha256"],
        "corpus_freeze_id": freeze["freeze_id"],
        "review": provenance,
        "settings": {
            "candidate_depth": candidate_k, "returned_depth": top_k,
            "reranker_model": model_name, "reranker_revision": model_revision,
            "dense_model": dense_model_name, "dense_revision": dense_model_revision,
            "device": device, "batch_size": 32, "max_length": 512,
            "sample_size": len(sample), "sample_slice_counts": {
                name: sum(item.get("primary_slice") == name for item in sample)
                for name in sorted({item.get("primary_slice", "unknown") for item in sample})
            },
            "measured_runs_per_question": runs, "warmup_queries_not_timed": warmup_queries,
            "warmup_policy": "candidate retrieval is precomputed once for every sample question outside timing; the first sample candidate list is also scored once as the cross-encoder warm-up",
            "model_load_policy": "local model cache initialization; downloads excluded; model load is timed separately from warm query latency",
            "local_files_only": local_files_only,
            "latency_seconds": {
                "hybrid_retriever_and_dense_index_initialization": retrieval_index_init,
                "reranker_model_initialization": reranker_load,
                "candidate_retrieval_per_query": distribution(retrieval_times),
                "reranking_per_query": distribution(rerank_times),
                "candidate_retrieval_plus_reranking_per_query": distribution(query_times),
                "per_question": {
                    qid: {name: distribution(values) for name, values in stages.items()}
                    for qid, stages in sorted(per_question.items())
                },
            },
            "environment": {
                "python": platform.python_version(), "platform": platform.platform(),
                "processor": platform.processor(), "logical_cpu_count": __import__("os").cpu_count(),
                "package_versions": {name: importlib.metadata.version(name) for name in
                    ("sentence-transformers", "rank-bm25", "numpy", "torch")},
            },
        },
        "sample_question_ids": [item["id"] for item in sample],
        "limitations": [
            "The sample and local hardware run characterize this setup only; they do not establish production latency.",
            "Model downloads, Streamlit startup, answer generation, and network/provider latency are excluded.",
            "Warm per-query timing includes candidate retrieval and CPU/GPU cross-encoder inference, not application rendering.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--review-record", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE_PATH)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/reranker_latency_v2.json")
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup-queries", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-model-download", action="store_true")
    args = parser.parse_args()
    try:
        report = run(
            questions_path=args.questions, review_path=args.review_record,
            corpus_path=args.corpus, freeze_path=args.freeze, output_path=args.output,
            candidate_k=args.candidate_k, top_k=args.top_k, limit=args.limit,
            runs=args.runs, warmup_queries=args.warmup_queries, device=args.device,
            local_files_only=not args.allow_model_download,
        )
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report["settings"]["latency_seconds"], indent=2))
    print(f"report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
