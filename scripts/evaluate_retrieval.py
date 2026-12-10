"""Evaluate BM25 rankings against a validated retrieval-evaluation set."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from insurag.retrieval.bm25 import BM25Retriever, load_chunks  # noqa: E402
from retrieval_eval_utils import binary_ndcg, metric_summary, review_provenance  # noqa: E402

DEFAULT_QUESTIONS = ROOT / "data" / "annotations" / "eval_set.json"
DEFAULT_CORPUS = ROOT / "data" / "processed" / "chunks" / "corpus_chunks.jsonl"
DEFAULT_FREEZE = ROOT / "data" / "corpus_freeze.json"
DEFAULT_REVIEW_RECORD = ROOT / "data" / "annotations" / "eval_set_review_record.json"
DEFAULT_LEGACY_LOCATION_MAP = ROOT / "data" / "processed" / "chunks" / "legacy_chunk_locations.json"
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


def _result_keys(record: dict[str, Any]) -> set[tuple[Any, ...]]:
    keys = {("chunk", record["chunk_id"])}
    location = record.get("location", {})
    start = location.get("page_start")
    end = location.get("page_end", start)
    if isinstance(start, int) and not isinstance(start, bool) and isinstance(end, int) and end >= start:
        keys.update(("page", record["source_id"], page) for page in range(start, end + 1))
    return keys


def load_questions(path: Path, expected_freeze_id: str, chunk_ids: set[str], *,
                   current_chunks: list[dict[str, Any]] | None = None,
                   legacy_location_map: dict[str, Any] | None = None) -> list[dict[str, Any]]:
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
        relevant_keys: set[tuple[Any, ...]] = set()
        current_pages = {
            key for chunk in current_chunks or [] for key in _result_keys(chunk) if key[0] == "page"
        }
        locations = (legacy_location_map or {}).get("chunk_locations", {})
        for chunk_id in supporting_ids:
            if chunk_id not in chunk_ids:
                legacy = locations.get(chunk_id)
                loc = legacy.get("location", {}) if isinstance(legacy, dict) else {}
                source_id = legacy.get("source_id") if isinstance(legacy, dict) else None
                start = loc.get("page_start")
                end = loc.get("page_end", start)
                page_keys = {("page", source_id, page) for page in range(start, end + 1)} if (
                    isinstance(source_id, str) and isinstance(start, int) and not isinstance(start, bool)
                    and isinstance(end, int) and not isinstance(end, bool) and end >= start
                ) else set()
                if not page_keys or not page_keys.issubset(current_pages):
                    raise ValueError(
                        f"{prefix} ({question_id}) references missing chunk ID {chunk_id!r}; "
                        "no validated source-page mapping exists in the selected corpus."
                    )
                relevant_keys.update(page_keys)
            else:
                relevant_keys.add(("chunk", chunk_id))
        question["relevant_keys"] = relevant_keys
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
        relevant_keys = question.get("relevant_keys") or {("chunk", cid) for cid in question["supporting_chunk_ids"]}
        answerability = question["answerability"]
        is_scored = answerability in SCORED_LABELS and bool(relevant_keys)

        if is_scored:
            ranked_keys = [_result_keys(record) for record in ranked]
            found_ranks = [rank for rank, keys in enumerate(ranked_keys, start=1) if keys & relevant_keys]
            retrieved_keys = set().union(*ranked_keys) if ranked_keys else set()
            recall = len(retrieved_keys & relevant_keys) / len(relevant_keys)
            reciprocal_rank = 1 / min(found_ranks) if found_ranks else 0.0
            ndcg = binary_ndcg(relevant_keys, ranked_keys, top_k)
            hit_status = "HIT" if found_ranks else "MISS"
        else:
            recall = None
            reciprocal_rank = None
            ndcg = None
            hit_status = "NOT SCORED"

        reports.append({
            "question": question,
            "ranked": ranked,
            "retrieved_ids": retrieved_ids,
            "relevant_ids": question["supporting_chunk_ids"],
            "relevant_keys": sorted([list(key) for key in relevant_keys]),
            "scored": is_scored,
            "hit_status": hit_status,
            "recall": recall,
            "reciprocal_rank": reciprocal_rank,
            "ndcg": ndcg,
        })
    return reports


def print_report(reports: list[dict[str, Any]], top_k: int, freeze_id: str) -> None:
    print("BM25 EVALUATION (legacy helper; no review provenance supplied)")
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


def print_current_report(reports: list[dict[str, Any]], top_k: int, freeze_id: str,
                         dataset: dict[str, Any], provenance: dict[str, Any],
                         review_record: dict[str, Any]) -> None:
    print("BM25 RETRIEVAL EVALUATION")
    print(f"Dataset: {dataset.get('dataset_id')} | review: {provenance['review_status']} | "
          f"independent review validated: {provenance['independent_review_validated']}")
    print(f"Corpus freeze: {freeze_id} | top_k: {top_k} | questions SHA-256: {provenance['question_set_sha256']}")
    if any(any(key[0] == "page" for key in report.get("relevant_keys", [])) for report in reports):
        print("Relevance mapping: legacy chunk IDs map to the same source page; page-level retrieval is credited.")
    metric_reports = [{**r, "answerability": r["question"]["answerability"]} for r in reports]
    metrics = metric_summary(metric_reports, top_k)
    print("Metrics (binary required-evidence gains; macro-average per eligible question):")
    for label in ("answerable", "ambiguous", "overall"):
        values = metrics[label]
        fmt = lambda value: "n/a" if value is None else f"{value:.3f}"
        print(f"  {label}: n={values['eligible_questions']} Recall@{top_k}={fmt(values['recall_at_k'])} "
              f"MRR={fmt(values['mrr'])} nDCG@{top_k}={fmt(values['ndcg_at_k'])}")
    print("Denominators (eligible/total): " + ", ".join(
        f"{label}={metrics['denominators'][label]['eligible_questions']}/"
        f"{metrics['denominators'][label]['total_questions']}"
        for label in ("answerable", "ambiguous", "unanswerable", "overall")
    ))
    print("nDCG relevance grades: binary gain 1 per required evidence ID; macro-averaged per eligible question.")
    print("Unanswerable/unsupported cases use explicit related_but_insufficient labels where available; "
          "answer sufficiency remains manual-only.")
    for report in reports:
        question = report["question"]
        entry = next((item for item in review_record.get("entries", [])
                      if isinstance(item, dict) and item.get("question_id") == question["id"]), {})
        insufficient_ids = sorted({
            item.get("chunk_id") for item in entry.get("source_passages_inspected", [])
            if isinstance(item, dict) and item.get("role") == "related_but_insufficient"
        })
        if report["scored"]:
            print(f"  {question['id']} | {question['answerability']} | {report['hit_status']} | "
                  f"Recall@{top_k}={report['recall']:.3f} | RR={report['reciprocal_rank']:.3f} | "
                  f"nDCG@{top_k}={report['ndcg']:.3f}")
        else:
            print(f"  {question['id']} | {question['answerability']} | MANUAL ONLY | "
                  f"retrieved={report['retrieved_ids']}")
            print("    sufficient-answer judgment: manual-only; required passages are not a sufficiency label")
            for item in report["ranked"]:
                print(f"    [{item['rank']}] {item['chunk_id']} | {item['source_title']} | "
                      f"{json.dumps(item['location'], ensure_ascii=False, sort_keys=True)} | "
                      f"{_preview(item['text'])}")
        if insufficient_ids:
            found = sorted(set(report["retrieved_ids"]) & set(insufficient_ids))
            print(f"    explicit related_but_insufficient labels: {insufficient_ids}; "
                  f"retrieved labeled-insufficient IDs: {found}")
        elif not report["scored"]:
            print("    no explicit related_but_insufficient label; sufficiency remains manual-only")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=5, help="maximum ranked chunks per question (default: 5)")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS, help="evaluation question set JSON")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="JSONL chunk corpus")
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE, help="corpus_freeze.json")
    parser.add_argument("--review-record", type=Path, default=DEFAULT_REVIEW_RECORD,
                        help="review record used to validate/report review status")
    args = parser.parse_args(argv)

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    try:
        freeze = load_json_object(args.freeze, "Corpus freeze")
        freeze_id = freeze.get("freeze_id")
        if not isinstance(freeze_id, str) or not freeze_id.strip():
            raise ValueError(f"Corpus freeze file {args.freeze} must contain a non-empty 'freeze_id'.")
        chunks = load_chunks(args.corpus, args.freeze)
        legacy_location_map = load_json_object(DEFAULT_LEGACY_LOCATION_MAP, "Legacy chunk-location map")
        questions = load_questions(args.questions, freeze_id, {chunk["chunk_id"] for chunk in chunks},
                                   current_chunks=chunks, legacy_location_map=legacy_location_map)
        dataset = load_json_object(args.questions, "Question set")
        review_record = load_json_object(args.review_record, "Review record")
        provenance = review_provenance(dataset, review_record)
        retriever = BM25Retriever(chunks)
        reports = evaluate(questions, retriever, args.top_k)
    except (ImportError, OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))

    print_current_report(reports, args.top_k, freeze_id, dataset, provenance, review_record)
    return 0


if __name__ == "__main__":
    sys.exit(main())
