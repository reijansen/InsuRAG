"""Compare BM25, multilingual dense, and hybrid retrieval on one frozen corpus."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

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
from retrieval_eval_utils import binary_ndcg, metric_summary, review_provenance

DEFAULT_QUESTIONS_PATH = ROOT / "data" / "annotations" / "eval_set.json"
DEFAULT_REVIEW_RECORD_PATH = ROOT / "data" / "annotations" / "eval_set_review_record.json"
DEFAULT_LEGACY_LOCATION_MAP_PATH = ROOT / "data" / "processed" / "chunks" / "legacy_chunk_locations.json"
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
    location = record["location"]
    start = location.get("page_start")
    end = location.get("page_end", start)
    if (isinstance(start, int) and not isinstance(start, bool)
            and isinstance(end, int) and not isinstance(end, bool) and end >= start):
        keys.update(_page_key(record["source_id"], page) for page in range(start, end + 1))
    return keys


def load_and_map_questions(
    path: Path,
    freeze: dict[str, Any],
    chunks: list[dict[str, Any]],
    annotation_corpus_path: Path,
    annotation_freeze_path: Path,
    legacy_location_map_path: Path = DEFAULT_LEGACY_LOCATION_MAP_PATH,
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
    legacy_location_map = read_json_object(legacy_location_map_path, "Legacy chunk-location map")
    legacy_locations = legacy_location_map.get("chunk_locations", {})

    questions = dataset.get("questions")
    if not isinstance(questions, list):
        raise TypeError(f"Evaluation question set {path} must contain a 'questions' array.")

    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    pages = {
        key for chunk in chunks for key in _record_keys(chunk) if key[0] == "page"
    }
    seen_ids: set[str] = set()
    prepared: list[dict[str, Any]] = []
    used_chunking_map = False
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
        mapping_types: set[str] = set()
        for chunk_id in support_ids:
            if not page_mapping:
                if chunk_id in chunks_by_id:
                    relevant_keys.add(_chunk_key(chunk_id))
                    mapping_types.add("exact_chunk_id")
                    continue
                legacy = legacy_locations.get(chunk_id)
                locator = legacy.get("location", {}) if isinstance(legacy, dict) else {}
                source_id = legacy.get("source_id") if isinstance(legacy, dict) else None
                start = locator.get("page_start")
                end = locator.get("page_end", start)
                legacy_pages = {_page_key(source_id, page) for page in range(start, end + 1)} if (
                    isinstance(source_id, str) and isinstance(start, int) and not isinstance(start, bool)
                    and isinstance(end, int) and not isinstance(end, bool) and end >= start
                ) else set()
                if not legacy_pages or not legacy_pages.issubset(pages):
                    raise ValueError(
                        f"{where} ({question_id}) references missing chunk ID {chunk_id!r}; "
                        "no validated source-page mapping exists in the selected corpus."
                    )
                relevant_keys.update(legacy_pages)
                mapping_types.add("legacy_page_map")
                used_chunking_map = True
                continue

            original = annotation_chunks_by_id.get(chunk_id)
            if original is None:
                raise ValueError(
                    f"{where} ({question_id}) references chunk ID {chunk_id!r} that is absent from "
                    f"the annotation corpus {annotation_corpus_path}."
                )
            original_page_keys = {key for key in _record_keys(original) if key[0] == "page"}
            if original_page_keys:
                if not original_page_keys.issubset(pages):
                    raise ValueError(
                        f"{where} ({question_id}) cannot map supporting chunk {chunk_id!r}: "
                        "one or more source pages are absent from the selected corpus."
                    )
                relevant_keys.update(original_page_keys)
                mapping_types.add("lineage_page_overlap")
            elif chunk_id in chunks_by_id:
                relevant_keys.add(_chunk_key(chunk_id))
                mapping_types.add("exact_chunk_id")
            else:
                raise ValueError(
                    f"{where} ({question_id}) cannot map non-page supporting chunk {chunk_id!r}: "
                    "it is absent from the selected corpus."
                )

        source_ids = {
            key[1] if key[0] == "page" else chunks_by_id.get(key[1], {}).get("source_id")
            for key in relevant_keys
        }
        source_ids.discard(None)
        prepared.append({
            "id": question_id,
            "question": query,
            "answerability": label,
            "question_type": question.get("type") if isinstance(question.get("type"), str) else "unknown",
            "supporting_chunk_ids": support_ids,
            "relevant_keys": relevant_keys,
            "relevance_mapping_types": sorted(mapping_types),
            "required_source_ids": sorted(source_ids),
        })

    method = ("source-page span overlap (explicit lineage only)" if page_mapping else
              "source-page mapping for legacy chunk IDs; exact IDs otherwise" if used_chunking_map else
              "exact chunk-ID relevance")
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
        ranks_by_key: dict[tuple[Any, ...], list[int]] = {key: [] for key in relevant}
        for rank, item in enumerate(ranked, start=1):
            for key in _record_keys(item) & relevant:
                ranks_by_key[key].append(rank)
        found_ranks = [rank for ranks in ranks_by_key.values() for rank in ranks]
        retrieved_keys = {key for key, ranks in ranks_by_key.items() if ranks}
        missed_keys = relevant - retrieved_keys
        recall = (
            len(set().union(*(_record_keys(item) for item in ranked)) & relevant) / len(relevant)
            if scored else None
        )
        reciprocal_rank = (1 / min(found_ranks) if found_ranks else 0.0) if scored else None
        ndcg = binary_ndcg(relevant, [_record_keys(item) for item in ranked], top_k) if scored else None
        if not scored:
            failure_cause = "not_scored"
        elif not retrieved_keys:
            failure_cause = "no_relevant_result"
        elif missed_keys:
            failure_cause = "incomplete_retrieval"
        elif min(found_ranks) > 1:
            failure_cause = "low_ranking"
        else:
            failure_cause = None
        evidence_diagnostics = [
            {
                "evidence_key": list(key),
                "retrieved": bool(ranks_by_key[key]),
                "ranks": ranks_by_key[key],
                "first_rank": min(ranks_by_key[key]) if ranks_by_key[key] else None,
            }
            for key in sorted(relevant)
        ]
        reports.append({
            "question_id": question["id"],
            "answerability": question["answerability"],
            "question_type": question.get("question_type", "unknown"),
            "relevance_mapping_types": question.get("relevance_mapping_types", []),
            "required_source_ids": question.get("required_source_ids", []),
            "scored": scored,
            "hit_status": "HIT" if found_ranks else ("MISS" if scored else "NOT SCORED"),
            "retrieval_diagnostics": {
                "any_required_evidence_retrieved": bool(retrieved_keys) if scored else None,
                "required_evidence_count": len(relevant) if scored else None,
                "retrieved_required_evidence_count": len(retrieved_keys) if scored else None,
                "missed_required_evidence_count": len(missed_keys) if scored else None,
                "required_evidence_ranks": evidence_diagnostics if scored else [],
                "first_relevant_rank": min(found_ranks) if found_ranks else None,
                "failure_cause": failure_cause,
            },
            "supporting_chunk_ids": question["supporting_chunk_ids"],
            "relevant_keys": sorted([list(key) for key in relevant]),
            "recall": recall,
            "reciprocal_rank": reciprocal_rank,
            "ndcg": ndcg,
            "retrieved_ids": [item["chunk_id"] for item in ranked],
            "ranked": ranked,
        })
    return reports


def summarize(reports: list[dict[str, Any]], top_k: int) -> dict[str, dict[str, float | int | None]]:
    return metric_summary(reports, top_k)


def _display_summary(name: str, metrics: dict[str, dict[str, float | int | None]], top_k: int) -> None:
    print(f"\n{name} metrics (macro-average over eligible questions):")
    for label in ("answerable", "ambiguous", "overall"):
        values = metrics[label]
        recall = "n/a" if values["recall_at_k"] is None else f"{values['recall_at_k']:.3f}"
        mrr = "n/a" if values["mrr"] is None else f"{values['mrr']:.3f}"
        ndcg = "n/a" if values["ndcg_at_k"] is None else f"{values['ndcg_at_k']:.3f}"
        print(f"  {label}: n={values['eligible_questions']} Recall@{top_k}={recall} MRR={mrr} nDCG@{top_k}={ndcg}")


def _reviewed_passage_match(
    chunk_id: str,
    ranked: list[dict[str, Any]],
    legacy_locations: dict[str, Any],
    current_chunk_ids: set[str],
) -> dict[str, Any]:
    exact = [item for item in ranked if item.get("chunk_id") == chunk_id]
    if exact:
        return {
            "retrieved": True,
            "matched_chunk_ids": [chunk_id],
            "ranks": [item.get("rank", index + 1) for index, item in enumerate(ranked) if item.get("chunk_id") == chunk_id],
            "mapping": "exact_chunk_id",
        }
    if chunk_id in current_chunk_ids:
        return {"retrieved": False, "matched_chunk_ids": [], "ranks": [], "mapping": "exact_chunk_id"}

    legacy = legacy_locations.get(chunk_id)
    locator = legacy.get("location", {}) if isinstance(legacy, dict) else {}
    source_id = legacy.get("source_id") if isinstance(legacy, dict) else None
    start = locator.get("page_start") if isinstance(locator, dict) else None
    end = locator.get("page_end", start) if isinstance(locator, dict) else None
    valid = (
        isinstance(source_id, str)
        and isinstance(start, int) and not isinstance(start, bool)
        and isinstance(end, int) and not isinstance(end, bool)
        and 1 <= start <= end
    )
    if not valid:
        return {"retrieved": False, "matched_chunk_ids": [], "ranks": [], "mapping": "unmapped"}
    required_pages = {_page_key(source_id, page) for page in range(start, end + 1)}
    matches = [
        (index, item)
        for index, item in enumerate(ranked, start=1)
        if _record_keys(item) & required_pages
    ]
    return {
        "retrieved": bool(matches),
        "matched_chunk_ids": [item.get("chunk_id") for _, item in matches],
        "ranks": [item.get("rank", index) for index, item in matches],
        "mapping": "legacy_source_page" if matches else "legacy_source_page_not_retrieved",
    }


def insufficient_passage_diagnostic(
    review_record: dict[str, Any],
    questions: list[dict[str, Any]],
    reports_by_method: dict[str, list[dict[str, Any]]],
    legacy_location_map: dict[str, Any] | None = None,
    current_chunk_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Summarize reviewed evidence roles without treating context as support."""
    entries = {entry["question_id"]: entry for entry in review_record.get("entries", [])
               if isinstance(entry, dict) and isinstance(entry.get("question_id"), str)}
    legacy_locations = (legacy_location_map or {}).get("chunk_locations", {})
    current_chunk_ids = current_chunk_ids or set()
    rows = []
    for index, question in enumerate(questions):
        passages = entries.get(question["id"], {}).get("source_passages_inspected", [])
        role_refs: dict[str, list[str]] = {
            "required": [],
            "corroborating_or_context_only": [],
            "related_but_insufficient": [],
        }
        for passage in passages:
            if (
                isinstance(passage, dict)
                and passage.get("role") in role_refs
                and isinstance(passage.get("chunk_id"), str)
            ):
                role_refs[passage["role"]].append(passage["chunk_id"])
        role_refs = {role: sorted(set(ids)) for role, ids in role_refs.items()}
        insufficient_ids = role_refs["related_but_insufficient"]
        method_results = {}
        for method, reports in reports_by_method.items():
            report = reports[index]
            ranked = report.get("ranked", [])
            if not ranked and isinstance(report.get("retrieved_ids"), list):
                ranked = [
                    {"chunk_id": chunk_id, "rank": rank, "source_id": "", "location": {}}
                    for rank, chunk_id in enumerate(report["retrieved_ids"], start=1)
                ]
            matched_roles = {
                role: {
                    chunk_id: _reviewed_passage_match(
                        chunk_id, ranked, legacy_locations, current_chunk_ids
                    )
                    for chunk_id in ids
                }
                for role, ids in role_refs.items()
            }
            found_by_role = {
                role: sorted(chunk_id for chunk_id, detail in matches.items() if detail["retrieved"])
                for role, matches in matched_roles.items()
            }
            found = found_by_role["related_but_insufficient"]
            found_context = found_by_role["corroborating_or_context_only"]
            found_required = found_by_role["required"]
            has_context_or_insufficient = bool(role_refs["corroborating_or_context_only"] or insufficient_ids)
            method_results[method] = {
                "retrieved_labeled_insufficient_ids": found,
                "contains_labeled_insufficient": bool(found) if insufficient_ids else None,
                "retrieved_labeled_context_only_ids": found_context,
                "retrieved_labeled_required_ids": found_required,
                "retrieved_only_context_or_insufficient": (
                    bool(found_context or found) and not bool(found_required)
                    if has_context_or_insufficient else None
                ),
                "reviewed_passage_roles": matched_roles,
            }
        rows.append({
            "question_id": question["id"],
            "answerability": question["answerability"],
            "labeled_insufficient_chunk_ids": insufficient_ids,
            "has_explicit_insufficient_labels": bool(insufficient_ids),
            "sufficient_answer_retrieved": None,
            "sufficiency_status": "manual_only; no sufficient-answer label exists",
            "methods": method_results,
        })
    return {
        "status": "explicit_insufficient_labels_scored_where_available; answer sufficiency manual-only",
        "insufficient_label_role": "related_but_insufficient",
        "sufficient_answer_limitation": "required passages are not treated as a sufficient-answer label",
        "retrieved_something_is_success": False,
        "questions": rows,
    }


def aggregate_analysis(
    questions: list[dict[str, Any]],
    reports_by_method: dict[str, list[dict[str, Any]]],
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Describe metric variation by reviewed question and evidence dimensions."""
    source_types: dict[str, str] = {}
    for chunk in chunks:
        source_id = chunk.get("source_id")
        source_type = chunk.get("source_type") or chunk.get("metadata", {}).get("document_type")
        if isinstance(source_id, str) and isinstance(source_type, str) and source_type:
            source_types[source_id] = source_type

    dimensions: dict[str, list[str]] = {
        "answerability": [], "question_type": [], "required_evidence_count": [],
        "required_source_type": [], "relevance_mapping": [],
    }
    for question in questions:
        keys = question["relevant_keys"]
        source_ids = question.get("required_source_ids", [])
        types = sorted({source_types[sid] for sid in source_ids if sid in source_types})
        source_group = types[0] if len(types) == 1 else ("mixed" if len(types) > 1 else "unknown")
        mapping = question.get("relevance_mapping_types", [])
        mapping_group = mapping[0] if len(mapping) == 1 else ("mixed" if mapping else "none")
        count = len(keys)
        dimensions["answerability"].append(question["answerability"])
        dimensions["question_type"].append(question.get("question_type", "unknown"))
        dimensions["required_evidence_count"].append("0" if count == 0 else "1" if count == 1 else "2" if count == 2 else "3+")
        dimensions["required_source_type"].append(source_group)
        dimensions["relevance_mapping"].append(mapping_group)

    output: dict[str, Any] = {
        "small_sample_threshold": 5,
        "interpretation": "Descriptive macro averages; groups with fewer than five questions are flagged and should not be generalized.",
        "dimensions": {},
    }
    for dimension, labels in dimensions.items():
        groups: dict[str, list[int]] = {}
        for index, label in enumerate(labels):
            groups.setdefault(label, []).append(index)
        output["dimensions"][dimension] = {}
        for label, indices in sorted(groups.items()):
            group_result: dict[str, Any] = {"question_count": len(indices), "small_sample": len(indices) < 5, "methods": {}}
            for method, reports in reports_by_method.items():
                eligible = [reports[i] for i in indices if reports[i]["scored"]]
                denominator = len(eligible)
                metrics = {}
                for key, output_key in (("recall", "recall_at_k"), ("reciprocal_rank", "mrr"), ("ndcg", "ndcg_at_k")):
                    values = [report[key] for report in eligible if report[key] is not None]
                    metrics[output_key] = sum(values) / len(values) if values else None
                retrieved = [r["retrieval_diagnostics"]["any_required_evidence_retrieved"] for r in eligible]
                metrics["any_required_evidence_rate"] = sum(bool(value) for value in retrieved) / denominator if denominator else None
                metrics["eligible_questions"] = denominator
                metrics["questions_with_any_required_evidence_denominator"] = denominator
                group_result["methods"][method] = metrics
            output["dimensions"][dimension][label] = group_result
    output["multi_source_requirement"] = {
        "single_source": sum(len(q.get("required_source_ids", [])) == 1 for q in questions),
        "multi_source": sum(len(q.get("required_source_ids", [])) > 1 for q in questions),
        "unknown_or_no_required_source": sum(not q.get("required_source_ids") for q in questions),
    }
    return output


def unanswerable_summary(
    questions: list[dict[str, Any]], role_diagnostics: dict[str, Any]
) -> dict[str, Any]:
    """Report unanswerable retrievals without treating retrieval as answerability."""
    unanswerable = [q for q in questions if q["answerability"] == "unanswerable"]
    rows = {row["question_id"]: row for row in role_diagnostics.get("questions", [])}
    methods: dict[str, Any] = {}
    method_names = {name for row in rows.values() for name in row.get("methods", {})}
    for method in sorted(method_names):
        with_labeled_context = 0
        denom = 0
        for question in unanswerable:
            result = rows.get(question["id"], {}).get("methods", {}).get(method, {})
            if result.get("retrieved_only_context_or_insufficient") is not None:
                denom += 1
                with_labeled_context += bool(result["retrieved_only_context_or_insufficient"])
        methods[method] = {
            "questions_with_explicit_context_or_insufficient_labels": denom,
            "retrieved_only_context_or_insufficient_count": with_labeled_context,
            "retrieved_only_context_or_insufficient_rate": with_labeled_context / denom if denom else None,
            "ranking_metrics_available": False,
        }
    return {
        "question_count": len(unanswerable),
        "scored_as_answerable": False,
        "ranking_metrics_available": False,
        "interpretation": "Retrieval of a passage cannot establish that the answer is absent; no success rate is inferred for unanswerable questions.",
        "methods": methods,
    }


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
    review_record: dict[str, Any] | None = None,
    legacy_location_map: dict[str, Any] | None = None,
    current_chunks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    bm25_metrics = summarize(bm25_reports, top_k)
    dense_metrics = summarize(dense_reports, top_k)
    hybrid_metrics = summarize(hybrid_reports, top_k)
    print("BM25, DENSE, AND HYBRID RETRIEVAL COMPARISON")
    print(
        f"Corpus freeze: {settings['corpus_freeze_id']} | Dataset: {dataset.get('dataset_id')} "
        f"({dataset.get('review_status')}) | top_k={top_k}"
    )
    print(f"Question counts: {settings['review']['question_counts']} | "
          f"independent review validated: {settings['review']['independent_review_validated']}")
    print(f"Question-set SHA-256: {settings['question_set_sha256']} | Relevance: {relevance_method}")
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
            ndcg = "n/a" if report["ndcg"] is None else f"{report['ndcg']:.3f}"
            print(
                f"    {name}: {report['hit_status']} Recall@{top_k}={recall} "
                f"RR={rr} nDCG@{top_k}={ndcg} retrieved={report['retrieved_ids']}"
            )

    print("\nBounded diagnostic passage previews (unscored questions only; max 240 characters):")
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

    current_chunk_ids = {item["chunk_id"] for item in (current_chunks or [])}
    role_diagnostics = insufficient_passage_diagnostic(
        review_record or {},
        questions,
        {"bm25": bm25_reports, "dense": dense_reports, "hybrid": hybrid_reports},
        legacy_location_map,
        current_chunk_ids,
    )
    return {
        "report_schema_version": 2,
        "interpretation": "Descriptive results on this reviewed question set; not a general performance estimate or answer-quality measure.",
        "generated_at_utc": settings["generated_at_utc"],
        "dataset": {
            "dataset_id": dataset.get("dataset_id"),
            **settings["review"],
            "annotation_corpus_freeze_id": dataset.get("corpus_freeze_id"),
        },
        "settings": settings,
        "relevance_method": relevance_method,
        "relevance_definition": "binary gain 1 per required evidence key; no graded or alternate relevance is inferred",
        "insufficient_evidence_diagnostic": insufficient_passage_diagnostic(
            review_record or {}, questions,
            {"bm25": bm25_reports, "dense": dense_reports, "hybrid": hybrid_reports},
            legacy_location_map,
            current_chunk_ids,
        ),
        "review_role_diagnostic": role_diagnostics,
        "aggregate_analysis": aggregate_analysis(
            questions,
            {"bm25": bm25_reports, "dense": dense_reports, "hybrid": hybrid_reports},
            current_chunks or [],
        ),
        "unanswerable_summary": unanswerable_summary(
            questions, role_diagnostics
        ),
        "score_scale_note": "BM25, dense similarity, and RRF fused scores are not directly comparable.",
        "metrics": {"bm25": bm25_metrics, "dense": dense_metrics, "hybrid": hybrid_metrics},
        "questions": [
            {
                "question_id": q["id"],
                "answerability": q["answerability"],
                "question_type": q.get("question_type", "unknown"),
                "scored": bm["scored"],
                "relevance_mapping_types": q.get("relevance_mapping_types", []),
                "required_source_ids": q.get("required_source_ids", []),
                "supporting_chunk_ids": q["supporting_chunk_ids"],
                "relevant_keys": bm["relevant_keys"],
                "bm25": _machine_result(bm, role_diagnostics["questions"][index]["methods"]["bm25"]),
                "dense": _machine_result(de, role_diagnostics["questions"][index]["methods"]["dense"]),
                "hybrid": _machine_result(hy, role_diagnostics["questions"][index]["methods"]["hybrid"]),
            }
            for index, (q, bm, de, hy) in enumerate(zip(questions, bm25_reports, dense_reports, hybrid_reports))
        ],
    }


def _machine_result(
    report: dict[str, Any], reviewed_roles: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "hit_status": report["hit_status"],
        "recall_at_k": report["recall"],
        "reciprocal_rank": report["reciprocal_rank"],
        "ndcg_at_k": report["ndcg"],
        "retrieval_diagnostics": report["retrieval_diagnostics"],
        "reviewed_passage_roles": reviewed_roles,
        "retrieved_ids": report["retrieved_ids"],
        "results": [
            {
                **{field: item[field] for field in RESULT_FIELDS if field != "text"},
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


def build_retrievers(chunks: list[dict[str, Any]], *, bm25_k1: float = 1.5, bm25_b: float = 0.75,
                     model_name: str = DEFAULT_MODEL_NAME, model_revision: str = DEFAULT_MODEL_REVISION,
                     batch_size: int = DEFAULT_BATCH_SIZE, max_seq_length: int | None = None,
                     device: str | None = None, local_files_only: bool = False,
                     hybrid_rrf_c: int = DEFAULT_RRF_C) -> tuple[Any, Any, Any]:
    """Construct all comparison methods over the same validated chunk list."""
    bm25 = BM25Retriever(chunks, k1=bm25_k1, b=bm25_b)
    dense = DenseRetriever(
        chunks,
        model_name=model_name,
        revision=model_revision,
        batch_size=batch_size,
        max_seq_length=max_seq_length,
        device=device,
        local_files_only=local_files_only,
    )
    return bm25, dense, HybridRetriever(bm25, dense, rrf_c=hybrid_rrf_c)


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=5, help="maximum results per retriever (default: 5)")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH, help="evaluation question set JSON")
    parser.add_argument("--review-record", type=Path, default=DEFAULT_REVIEW_RECORD_PATH,
                        help="review record used to validate/report review status")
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
        legacy_location_map = read_json_object(DEFAULT_LEGACY_LOCATION_MAP_PATH, "Legacy chunk-location map")
        review_record = read_json_object(args.review_record, "Review record")
        provenance = review_provenance(dataset, review_record)
        bm25, dense, hybrid = build_retrievers(
            chunks,
            bm25_k1=args.bm25_k1,
            bm25_b=args.bm25_b,
            model_name=args.model_name,
            model_revision=args.model_revision,
            batch_size=args.batch_size,
            max_seq_length=args.max_seq_length,
            device=args.device,
            local_files_only=args.local_files_only,
            hybrid_rrf_c=args.hybrid_rrf_c,
        )
        bm25_reports = score_results(questions, bm25, args.top_k)
        dense_reports = score_results(questions, dense, args.top_k)
        hybrid_reports = score_results(questions, hybrid, args.top_k)
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
        parser.error(str(exc))

    settings = {
        "generated_at_utc": datetime.now().astimezone(UTC).isoformat(),
        "corpus_freeze_id": freeze["freeze_id"],
        "corpus_path": args.corpus.resolve().relative_to(ROOT).as_posix()
        if args.corpus.resolve().is_relative_to(ROOT) else args.corpus.name,
        "top_k": args.top_k,
        "question_set_sha256": provenance["question_set_sha256"],
        "review": provenance,
        "relevance": "binary required evidence; exact IDs for matching freezes; page overlap for permitted lineage mapping",
        "package_versions": {
            package: importlib.metadata.version(package)
            for package in ("rank-bm25", "sentence-transformers", "numpy")
        },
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
            "selected_device": str(getattr(dense._model, "device", "unknown")),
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
        review_record,
        legacy_location_map,
        chunks,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nMachine-readable report written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
