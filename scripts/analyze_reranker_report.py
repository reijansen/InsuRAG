"""Explain per-question reranker changes against the reviewed relevance set."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_retrieval import (  # noqa: E402
    load_and_map_questions,
    read_json_object,
)
from insurag.retrieval.bm25 import DEFAULT_CORPUS_PATH, DEFAULT_FREEZE_PATH, load_chunks  # noqa: E402
from retrieval_eval_utils import review_provenance  # noqa: E402

DEFAULT_REPORT = ROOT / "outputs/controlled_hybrid_reranker_v2.json"
DEFAULT_QUESTIONS = ROOT / "data/annotations/eval_set_v2_draft.json"
DEFAULT_REVIEW = ROOT / "data/annotations/eval_set_v2_review_record.json"


def _keys_for_ids(ids: list[str], chunks_by_id: dict[str, dict[str, Any]]) -> set[tuple[Any, ...]]:
    keys: set[tuple[Any, ...]] = set()
    for chunk_id in ids:
        row = chunks_by_id.get(chunk_id)
        if row is None:
            continue
        keys.add(("chunk", chunk_id))
        location = row.get("location") or {}
        start = location.get("page_start")
        end = location.get("page_end", start)
        if (isinstance(start, int) and not isinstance(start, bool)
                and isinstance(end, int) and not isinstance(end, bool) and end >= start):
            keys.update(("page", row["source_id"], page) for page in range(start, end + 1))
    return keys


def analyze_report(
    report: dict[str, Any], questions: list[dict[str, Any]], chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Classify per-question nDCG movement and locate candidate-pool misses."""
    question_by_id = {item["id"]: item for item in questions}
    chunk_by_id = {item["chunk_id"]: item for item in chunks}
    outcomes: Counter[str] = Counter()
    slices: dict[str, list[dict[str, Any]]] = defaultdict(list)
    details = []
    for row in report.get("questions", []):
        qid = row["question_id"]
        source_question = question_by_id[qid]
        label = source_question["answerability"]
        before = row["hybrid"]
        after = row["hybrid_reranked"]
        relevant = source_question["relevant_keys"]
        pool_keys = _keys_for_ids(row.get("candidate_pool_ids", []), chunk_by_id)
        reranked_ids = [item["chunk_id"] for item in row.get("reranked_top_k", [])]
        reranked_keys = _keys_for_ids(reranked_ids, chunk_by_id)
        if label not in {"answerable", "ambiguous"} or not relevant:
            outcome = "not_scored"
            pool_recall = None
            missing_pool = []
            pool_present_but_not_top = []
        else:
            delta = float(after["ndcg"]) - float(before["ndcg"])
            outcome = "improved" if delta > 1e-12 else "degraded" if delta < -1e-12 else "unchanged"
            pool_recall = len(relevant & pool_keys) / len(relevant)
            missing_pool = sorted(relevant - pool_keys, key=repr)
            pool_present_but_not_top = sorted((relevant & pool_keys) - reranked_keys, key=repr)
        outcomes[outcome] += 1
        slice_name = row.get("primary_slice") or "unknown"
        detail = {
            "question_id": qid,
            "primary_slice": slice_name,
            "answerability": label,
            "outcome_by_ndcg_at_5": outcome,
            "hybrid_ndcg_at_5": before["ndcg"],
            "reranked_ndcg_at_5": after["ndcg"],
            "ndcg_delta": (after["ndcg"] - before["ndcg"]) if before["ndcg"] is not None else None,
            "candidate_pool_relevant_key_recall": pool_recall,
            "relevant_keys_missing_from_pool": missing_pool,
            "relevant_keys_in_pool_but_not_reranked_top5": pool_present_but_not_top,
        }
        details.append(detail)
        slices[slice_name].append(detail)

    def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        scored = [item for item in items if item["outcome_by_ndcg_at_5"] != "not_scored"]
        wins = sum(item["outcome_by_ndcg_at_5"] == "improved" for item in scored)
        ties = sum(item["outcome_by_ndcg_at_5"] == "unchanged" for item in scored)
        losses = sum(item["outcome_by_ndcg_at_5"] == "degraded" for item in scored)
        pool_complete = sum(not item["relevant_keys_missing_from_pool"] for item in scored)
        return {
            "total_questions": len(items), "scored_questions": len(scored),
            "improved": wins, "unchanged": ties, "degraded": losses,
            "mean_ndcg_delta": (sum(item["ndcg_delta"] for item in scored) / len(scored)) if scored else None,
            "candidate_pool_contains_all_relevant_keys": pool_complete,
            "candidate_pool_missing_relevant_evidence": sum(bool(item["relevant_keys_missing_from_pool"]) for item in scored),
            "reranker_dropped_candidate_evidence_from_top5": sum(bool(item["relevant_keys_in_pool_but_not_reranked_top5"]) for item in scored),
        }

    return {
        "dataset_id": report.get("dataset_id"),
        "question_set_sha256": report.get("question_set_sha256"),
        "corpus_freeze_id": report.get("corpus_freeze_id"),
        "settings": report.get("settings"),
        "comparison_rule": "improved/degraded/tied is based on per-question nDCG@5; unanswerable items are not retrieval-metric scored",
        "overall": summarize(details),
        "by_primary_slice": {name: summarize(rows) for name, rows in sorted(slices.items())},
        "questions": details,
        "limitations": [
            "The comparison is retrieval-only and does not measure answer correctness or citation quality.",
            "Unanswerable questions have no relevance keys and are excluded from ranking metric outcomes.",
            "Results describe only this reviewed 100-question set and this candidate pool/model configuration.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--review-record", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE_PATH)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/reranker_error_analysis_v2.json")
    args = parser.parse_args()
    report = read_json_object(args.report, "Reranker report")
    freeze = read_json_object(args.freeze, "Corpus freeze")
    chunks = load_chunks(args.corpus, args.freeze)
    dataset, prepared, _ = load_and_map_questions(
        args.questions, freeze, chunks, args.corpus, args.freeze,
    )
    review = read_json_object(args.review_record, "Review record")
    if dataset.get("dataset_id") != report.get("dataset_id") or review.get("dataset_id") != report.get("dataset_id"):
        parser.error("report, question set, and review record dataset IDs must match")
    provenance = review_provenance(dataset, review)
    if not provenance["independent_review_validated"]:
        parser.error("reranker analysis requires the independently reviewed question set")
    if (report.get("question_set_sha256") != provenance["question_set_sha256"]
            or report.get("corpus_freeze_id") != freeze.get("freeze_id")):
        parser.error("report question hash or corpus freeze does not match the selected reviewed evaluation")
    result = analyze_report(report, prepared, chunks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["overall"], indent=2))
    print(f"report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
