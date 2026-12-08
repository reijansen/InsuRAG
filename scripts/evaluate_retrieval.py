"""Evaluate provisional BM25 rankings against the draft question set."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from insurag.retrieval.bm25 import BM25Retriever, load_chunks  # noqa: E402

DEFAULT_QUESTIONS = ROOT / "data" / "annotations" / "eval_set.json"
DEFAULT_CORPUS = ROOT / "data" / "processed" / "chunks" / "corpus_chunks.jsonl"
DEFAULT_FREEZE = ROOT / "data" / "corpus_freeze.json"
SCORED_LABELS = {"answerable", "ambiguous"}
ALL_LABELS = SCORED_LABELS | {"unanswerable"}
PREVIEW_CHARS = 240


def load_json_object(path: Path, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"{description} file not found: {path}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"{description} file is not valid UTF-8: {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {description} file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{description} file must contain a JSON object: {path}")
    return value


def load_questions(path: Path, expected_freeze_id: str, chunk_ids: set[str]) -> list[dict[str, Any]]:
    data = load_json_object(path, "Question set")
    actual_freeze_id = data.get("corpus_freeze_id")
    if actual_freeze_id != expected_freeze_id:
        raise ValueError(
            f"Question set {path} has corpus_freeze_id {actual_freeze_id!r}; "
            f"selected freeze expects {expected_freeze_id!r}."
        )

    questions = data.get("questions")
    if not isinstance(questions, list):
        raise ValueError(f"Question set {path} must contain a 'questions' array.")

    seen_ids: set[str] = set()
    for index, question in enumerate(questions):
        prefix = f"{path}: questions[{index}]"
        if not isinstance(question, dict):
            raise ValueError(f"{prefix} must be a JSON object.")
        question_id = question.get("id")
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError(f"{prefix} needs a non-empty string 'id'.")
        if question_id in seen_ids:
            raise ValueError(f"{prefix} duplicates question ID {question_id!r}.")
        seen_ids.add(question_id)

        text = question.get("question")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{prefix} ({question_id}) needs a non-empty 'question'.")
        answerability = question.get("answerability")
        if not isinstance(answerability, str) or answerability not in ALL_LABELS:
            raise ValueError(
                f"{prefix} ({question_id}) has unsupported answerability {answerability!r}; "
                f"expected one of {sorted(ALL_LABELS)}."
            )
        supporting_ids = question.get("supporting_chunk_ids")
        if not isinstance(supporting_ids, list) or any(
            not isinstance(chunk_id, str) or not chunk_id.strip() for chunk_id in supporting_ids
        ):
            raise ValueError(f"{prefix} ({question_id}) needs a list of non-empty supporting_chunk_ids.")
        if len(supporting_ids) != len(set(supporting_ids)):
            raise ValueError(f"{prefix} ({question_id}) contains duplicate supporting_chunk_ids.")
        for chunk_id in supporting_ids:
            if chunk_id not in chunk_ids:
                raise ValueError(
                    f"{prefix} ({question_id}) references missing chunk ID {chunk_id!r}; "
                    "check that the selected corpus matches the question set."
                )
    return questions


def _preview(text: str) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= PREVIEW_CHARS:
        return normalized
    return normalized[: PREVIEW_CHARS - 1].rstrip() + "…"


def _metric_summary(items: list[dict[str, Any]], top_k: int) -> str:
    if not items:
        return f"n=0  Recall@{top_k}=n/a  MRR=n/a"
    recall = sum(item["recall"] for item in items) / len(items)
    mrr = sum(item["reciprocal_rank"] for item in items) / len(items)
    return f"n={len(items)}  Recall@{top_k}={recall:.3f}  MRR={mrr:.3f}"


def evaluate(questions: list[dict[str, Any]], retriever: BM25Retriever, top_k: int) -> list[dict[str, Any]]:
    reports = []
    for question in questions:
        ranked = retriever.search(question["question"], top_k=top_k)
        retrieved_ids = [record["chunk_id"] for record in ranked]
        relevant_ids = question["supporting_chunk_ids"]
        answerability = question["answerability"]
        is_scored = answerability in SCORED_LABELS and bool(relevant_ids)

        if is_scored:
            retrieved_positions = {chunk_id: rank for rank, chunk_id in enumerate(retrieved_ids, start=1)}
            found_ranks = [retrieved_positions[chunk_id] for chunk_id in relevant_ids if chunk_id in retrieved_positions]
            recall = len(found_ranks) / len(relevant_ids)
            reciprocal_rank = 1 / min(found_ranks) if found_ranks else 0.0
            hit_status = "HIT" if found_ranks else "MISS"
        else:
            recall = None
            reciprocal_rank = None
            hit_status = "NOT SCORED"

        reports.append({
            "question": question,
            "ranked": ranked,
            "retrieved_ids": retrieved_ids,
            "relevant_ids": relevant_ids,
            "scored": is_scored,
            "hit_status": hit_status,
            "recall": recall,
            "reciprocal_rank": reciprocal_rank,
        })
    return reports


def print_report(reports: list[dict[str, Any]], top_k: int, freeze_id: str) -> None:
    print("PROVISIONAL BM25 EVALUATION — evaluation labels are draft and unreviewed")
    print(f"Corpus freeze: {freeze_id}  |  top_k: {top_k}")

    scored_by_label: dict[str, list[dict[str, Any]]] = {label: [] for label in SCORED_LABELS}
    for report in reports:
        if report["scored"]:
            scored_by_label[report["question"]["answerability"]].append(report)
    all_scored = scored_by_label["answerable"] + scored_by_label["ambiguous"]

    print("\nMetrics (macro-average per eligible question; misses count as 0 for MRR):")
    for label in ("answerable", "ambiguous"):
        print(f"  {label}: {_metric_summary(scored_by_label[label], top_k)}")
    print(f"  overall: {_metric_summary(all_scored, top_k)}")

    print("\nPer-question results:")
    for report in reports:
        question = report["question"]
        if report["scored"]:
            recall_text = f"{report['recall']:.3f}"
            reciprocal_text = f"{report['reciprocal_rank']:.3f}"
        else:
            recall_text = "n/a"
            reciprocal_text = "n/a"
        print(
            f"  {question['id']} | {question['answerability']} | {report['hit_status']} "
            f"| Recall@{top_k}={recall_text} | RR={reciprocal_text}"
        )
        print(f"    relevant chunk IDs: {report['relevant_ids'] or '[]'}")
        print(f"    retrieved chunk IDs: {report['retrieved_ids'] or '[]'}")

    inspection = [report for report in reports if not report["scored"]]
    print("\nManual inspection only (unanswerable or no supporting chunk IDs; excluded from metrics):")
    if not inspection:
        print("  None.")
    for report in inspection:
        question = report["question"]
        print(f"  {question['id']} | {question['answerability']} | {question['question']}")
        if not report["ranked"]:
            print("    No chunks retrieved.")
        for item in report["ranked"]:
            location = json.dumps(item["location"], ensure_ascii=False, sort_keys=True)
            print(
                f"    [{item['rank']}] score={item['score']:.4f} | {item['chunk_id']} | "
                f"{item['source_title']} | {location}"
            )
            print(f"        {_preview(item['text'])}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=5, help="maximum ranked chunks per question (default: 5)")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS, help="evaluation question set JSON")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="JSONL chunk corpus")
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE, help="corpus_freeze.json")
    args = parser.parse_args(argv)

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    try:
        freeze = load_json_object(args.freeze, "Corpus freeze")
        freeze_id = freeze.get("freeze_id")
        if not isinstance(freeze_id, str) or not freeze_id.strip():
            raise ValueError(f"Corpus freeze file {args.freeze} must contain a non-empty 'freeze_id'.")
        chunks = load_chunks(args.corpus, args.freeze)
        questions = load_questions(args.questions, freeze_id, {chunk["chunk_id"] for chunk in chunks})
        retriever = BM25Retriever(chunks)
        reports = evaluate(questions, retriever, args.top_k)
    except (ImportError, OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))

    print_report(reports, args.top_k, freeze_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
