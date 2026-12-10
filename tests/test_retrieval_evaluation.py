import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import compare_retrieval  # noqa: E402
from compare_retrieval import insufficient_passage_diagnostic, load_and_map_questions, print_report, score_results, summarize  # noqa: E402
from retrieval_eval_utils import binary_ndcg, review_provenance  # noqa: E402


def record(chunk_id, *, source_id="s", start=1, end=None):
    location = {"page_start": start}
    if end is not None:
        location["page_end"] = end
    return {
        "chunk_id": chunk_id,
        "source_id": source_id,
        "source_title": "Source",
        "location": location,
        "text": chunk_id,
        "corpus_freeze_id": "selected",
        "score": 1.0,
        "rank": 1,
    }


@pytest.mark.parametrize(
    ("relevant", "ranked", "expected"),
    [
        ({"a"}, [{"a"}], 1.0),
        ({"a"}, [set(), {"a"}], 1 / math.log2(3)),
        ({"a"}, [set(), set()], 0.0),
        (set(), [{"a"}], None),
        ({"a", "b"}, [{"a"}, {"b"}], 1.0),
    ],
)
def test_binary_ndcg(relevant, ranked, expected):
    assert binary_ndcg(relevant, ranked, 5) == pytest.approx(expected) if expected is not None else binary_ndcg(relevant, ranked, 5) is None


def review_fixture(status="independently_reviewed"):
    question = {
        "id": "q1", "answerability": "answerable", "review_status": "draft_reviewed", "reviewer": "Julia"
    }
    dataset = {
        "dataset_id": "set", "corpus_freeze_id": "freeze", "review_status": status,
        "questions": [question],
    }
    entry_status = "independently_reviewed" if status == "independently_reviewed" else "reviewed_pending_independent"
    record_data = {
        "dataset_id": "set", "corpus_freeze_id": "freeze", "reviewer": "Julia",
        "review_status": entry_status,
        "independent_review_status": "completed" if status == "independently_reviewed" else "pending",
        "independent_reviewer": "Jansen" if status == "independently_reviewed" else None,
        "entries": [{"question_id": "q1", "review_status": entry_status}],
    }
    return dataset, record_data


def test_review_provenance_valid_completed_and_pending():
    dataset, record_data = review_fixture()
    completed = review_provenance(dataset, record_data)
    assert completed["independent_review_validated"] is True
    assert completed["question_counts"] == {"answerable": 1, "ambiguous": 0, "unanswerable": 0}
    pending_dataset, pending_record = review_fixture("partially_reviewed")
    pending = review_provenance(pending_dataset, pending_record)
    assert pending["independent_review_validated"] is False


@pytest.mark.parametrize("mutate", [
    lambda d, r: r.update(dataset_id="other"),
    lambda d, r: d.update(review_status="partially_reviewed"),
    lambda d, r: r.update(independent_reviewer="Julia"),
    lambda d, r: r["entries"][0].update(review_status="reviewed_pending_independent"),
])
def test_review_provenance_rejects_inconsistent_metadata(mutate):
    dataset, record_data = review_fixture()
    mutate(dataset, record_data)
    with pytest.raises(ValueError):
        review_provenance(dataset, record_data)


def write_corpus(path, freeze_path, chunks, freeze_id="selected", scope_change_from=None):
    freeze = {"freeze_id": freeze_id}
    if scope_change_from:
        freeze["scope_change_from"] = scope_change_from
    freeze_path.write_text(json.dumps(freeze), encoding="utf-8")
    path.write_text("\n".join(json.dumps({**c, "corpus_freeze_id": freeze_id}) for c in chunks), encoding="utf-8")


def test_exact_id_mapping_multiple_supports_and_duplicate_validation(tmp_path):
    chunks = [record("a"), record("b", start=2)]
    corpus, freeze_path = tmp_path / "chunks.jsonl", tmp_path / "freeze.json"
    write_corpus(corpus, freeze_path, chunks)
    dataset = {
        "corpus_freeze_id": "selected",
        "questions": [{"id": "q", "question": "query", "answerability": "answerable", "supporting_chunk_ids": ["a", "b"]}],
    }
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(json.dumps(dataset), encoding="utf-8")
    _, prepared, method = load_and_map_questions(questions_path, {"freeze_id": "selected"}, chunks, corpus, freeze_path)
    assert method == "exact chunk-ID relevance"
    assert prepared[0]["relevant_keys"] == {("chunk", "a"), ("chunk", "b")}
    dataset["questions"][0]["supporting_chunk_ids"].append("a")
    questions_path.write_text(json.dumps(dataset), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_and_map_questions(questions_path, {"freeze_id": "selected"}, chunks, corpus, freeze_path)


def test_freeze_mismatch_requires_explicit_lineage(tmp_path):
    chunks = [record("a")]
    corpus, freeze_path = tmp_path / "chunks.jsonl", tmp_path / "freeze.json"
    write_corpus(corpus, freeze_path, chunks)
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps({"corpus_freeze_id": "old", "questions": [{
        "id": "q", "question": "query", "answerability": "answerable", "supporting_chunk_ids": ["a"]
    }]}), encoding="utf-8")
    with pytest.raises(ValueError, match="directly names the annotation freeze"):
        load_and_map_questions(questions, {"freeze_id": "selected"}, chunks, corpus, freeze_path)


def test_lineage_page_mapping_and_span_overlap(tmp_path):
    annotation_chunks = [record("old", start=2, end=3)]
    selected_chunks = [record("new", start=1, end=2), record("other", start=3)]
    annotation_corpus, annotation_freeze = tmp_path / "old.jsonl", tmp_path / "old-freeze.json"
    selected_corpus, selected_freeze = tmp_path / "new.jsonl", tmp_path / "new-freeze.json"
    write_corpus(annotation_corpus, annotation_freeze, annotation_chunks, freeze_id="old")
    write_corpus(selected_corpus, selected_freeze, selected_chunks, freeze_id="new", scope_change_from="old")
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps({
        "corpus_freeze_id": "old",
        "questions": [{"id": "q", "question": "query", "answerability": "answerable", "supporting_chunk_ids": ["old"]}],
    }), encoding="utf-8")
    _, prepared, method = load_and_map_questions(
        questions, {"freeze_id": "new", "scope_change_from": "old"}, selected_chunks,
        annotation_corpus, annotation_freeze,
    )
    assert "page" in method
    assert prepared[0]["relevant_keys"] == {("page", "s", 2), ("page", "s", 3)}
    assert _record_keys_for_test(selected_chunks[0]) & prepared[0]["relevant_keys"]


def test_same_freeze_chunking_change_maps_legacy_ids_by_source_page(tmp_path):
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps({
        "corpus_freeze_id": "same-freeze",
        "questions": [{"id": "q", "question": "query", "answerability": "answerable",
                       "supporting_chunk_ids": ["old-p003-c002"]}],
    }), encoding="utf-8")
    location_map = tmp_path / "locations.json"
    location_map.write_text(json.dumps({"chunk_locations": {
        "old-p003-c002": {"source_id": "old", "location": {"page_start": 3, "page_end": 3}}
    }}), encoding="utf-8")
    selected = [{"chunk_id": "new-p003-c000", "source_id": "old", "location": {"page_start": 3, "page_end": 3}}]
    _, prepared, method = load_and_map_questions(
        questions, {"freeze_id": "same-freeze"}, selected,
        tmp_path / "unused.jsonl", tmp_path / "unused-freeze.json", location_map,
    )
    assert prepared[0]["relevant_keys"] == {("page", "old", 3)}
    assert "legacy chunk IDs" in method


def _record_keys_for_test(item):
    from compare_retrieval import _record_keys
    return _record_keys(item)


def test_lineage_mapping_rejects_missing_pages_and_unmappable_ids(tmp_path):
    annotation_chunks = [record("old", start=5)]
    selected_chunks = [record("new", start=2)]
    annotation_corpus, annotation_freeze = tmp_path / "old.jsonl", tmp_path / "old-freeze.json"
    write_corpus(annotation_corpus, annotation_freeze, annotation_chunks, freeze_id="old")
    write_corpus(tmp_path / "new.jsonl", tmp_path / "new-freeze.json", selected_chunks, freeze_id="new", scope_change_from="old")
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps({"corpus_freeze_id": "old", "questions": [{
        "id": "q", "question": "query", "answerability": "answerable", "supporting_chunk_ids": ["old"]
    }]}), encoding="utf-8")
    with pytest.raises(ValueError, match="pages are absent"):
        load_and_map_questions(questions, {"freeze_id": "new", "scope_change_from": "old"}, selected_chunks,
                              annotation_corpus, annotation_freeze)
    questions.write_text(json.dumps({"corpus_freeze_id": "old", "questions": [{
        "id": "q", "question": "query", "answerability": "answerable", "supporting_chunk_ids": ["missing"]
    }]}), encoding="utf-8")
    with pytest.raises(ValueError, match="absent from the annotation corpus"):
        load_and_map_questions(questions, {"freeze_id": "new", "scope_change_from": "old"}, selected_chunks,
                              annotation_corpus, annotation_freeze)


def test_unanswerable_questions_do_not_change_answerable_metrics():
    class FakeRetriever:
        def __init__(self):
            self.queries = []
        def search(self, query, *, top_k):
            self.queries.append(query)
            return [record("support")]

    questions = [
        {"id": "a", "question": "same", "answerability": "answerable", "supporting_chunk_ids": ["support"],
         "relevant_keys": {("chunk", "support")}},
        {"id": "u", "question": "same", "answerability": "unanswerable", "supporting_chunk_ids": ["tempting"],
         "relevant_keys": {("chunk", "tempting")}},
    ]
    retriever = FakeRetriever()
    reports = score_results(questions, retriever, 5)
    metrics = summarize(reports, 5)
    assert retriever.queries == ["same", "same"]
    assert metrics["overall"]["eligible_questions"] == 1
    assert metrics["overall"]["recall_at_k"] == 1.0
    assert reports[1]["scored"] is False
    assert reports[1]["recall"] is None


def test_ranking_order_changes_rr_and_ndcg_and_keeps_shared_inputs():
    ranked = [record("irrelevant"), record("support")]
    questions = [{
        "id": "q", "question": "query", "answerability": "answerable", "supporting_chunk_ids": ["support"],
        "relevant_keys": {("chunk", "support")},
    }]

    class FakeRetriever:
        def __init__(self):
            self.calls = []
        def search(self, query, *, top_k):
            self.calls.append((query, top_k))
            return ranked

    fakes = [FakeRetriever(), FakeRetriever(), FakeRetriever()]
    reports = [score_results(questions, fake, 2) for fake in fakes]
    assert all(fake.calls == [("query", 2)] for fake in fakes)
    assert all(report[0]["retrieved_ids"] == ["irrelevant", "support"] for report in reports)
    assert reports[0][0]["reciprocal_rank"] == 0.5
    assert reports[0][0]["ndcg"] == pytest.approx(1 / math.log2(3))


def test_comparison_builds_three_methods_from_same_chunk_records(monkeypatch):
    chunks = [record("a"), record("b", start=2)]
    observed = []

    class FakeBM25:
        def __init__(self, received, **kwargs):
            observed.append(("bm25", received))

    class FakeDense:
        def __init__(self, received, **kwargs):
            observed.append(("dense", received))

    class FakeHybrid:
        def __init__(self, bm25, dense, **kwargs):
            observed.append(("hybrid", bm25, dense))

    monkeypatch.setattr(compare_retrieval, "BM25Retriever", FakeBM25)
    monkeypatch.setattr(compare_retrieval, "DenseRetriever", FakeDense)
    monkeypatch.setattr(compare_retrieval, "HybridRetriever", FakeHybrid)
    bm25, dense, hybrid = compare_retrieval.build_retrievers(chunks)
    assert observed[0][1] is chunks
    assert observed[1][1] is chunks
    assert observed[2][1] is bm25 and observed[2][2] is dense
    assert hybrid is not None


def test_comparison_report_serializes_review_metrics_and_ranked_passages(capsys):
    dataset = {"dataset_id": "set", "corpus_freeze_id": "freeze", "review_status": "independently_reviewed"}
    question = {
        "id": "q", "question": "query", "answerability": "answerable", "supporting_chunk_ids": ["support"],
        "relevant_keys": {("chunk", "support")},
    }
    fake = type("Fake", (), {"search": lambda self, query, *, top_k: [record("support")]})()
    reports = score_results([question], fake, 1)
    provenance = review_provenance(*review_fixture())
    settings = {
        "generated_at_utc": "2026-12-10T00:00:00+00:00", "corpus_freeze_id": "freeze", "review": provenance,
        "question_set_sha256": provenance["question_set_sha256"],
    }
    report = print_report(dataset, [question], reports, reports, reports, settings, "exact chunk-ID relevance", 1)
    serialized = json.dumps(report)
    assert '"independent_review_validated": true' in serialized
    assert '"ndcg_at_k": 1.0' in serialized
    assert '"text": "support"' not in serialized
    assert '"required_evidence_ranks"' in serialized
    assert "sufficiency" in serialized


def test_score_diagnostics_identify_missing_required_evidence_and_rank(capsys):
    question = {
        "id": "multi", "question": "query", "answerability": "answerable",
        "supporting_chunk_ids": ["one", "two"],
        "relevant_keys": {("chunk", "one"), ("chunk", "two")},
    }
    fake = type("Fake", (), {"search": lambda self, query, *, top_k: [record("one")]})()
    report = score_results([question], fake, 1)[0]
    details = report["retrieval_diagnostics"]
    assert details["required_evidence_count"] == 2
    assert details["retrieved_required_evidence_count"] == 1
    assert details["missed_required_evidence_count"] == 1
    assert details["failure_cause"] == "incomplete_retrieval"
    assert [row["first_rank"] for row in details["required_evidence_ranks"]] == [1, None]


def test_aggregate_analysis_reports_denominators_and_small_groups():
    from compare_retrieval import aggregate_analysis

    questions = [{
        "id": "q", "question": "query", "answerability": "answerable", "question_type": "FACT",
        "supporting_chunk_ids": ["support"],
        "relevant_keys": {("chunk", "support")}, "required_source_ids": ["s"],
        "relevance_mapping_types": ["exact_chunk_id"],
    }]
    fake = type("Fake", (), {"search": lambda self, query, *, top_k: [record("support", source_id="s")]})()
    scored = score_results(questions, fake, 1)
    chunk = record("support", source_id="s")
    chunk["source_type"] = "law"
    analysis = aggregate_analysis(questions, {"bm25": scored}, [chunk])
    group = analysis["dimensions"]["question_type"]["FACT"]
    assert group["question_count"] == 1 and group["small_sample"] is True
    assert group["methods"]["bm25"]["eligible_questions"] == 1
    assert group["methods"]["bm25"]["any_required_evidence_rate"] == 1


def test_machine_result_omits_passage_text():
    from compare_retrieval import _machine_result

    fake = type("Fake", (), {"search": lambda self, query, *, top_k: [record("support")]})()
    question = {"id": "q", "question": "q", "answerability": "answerable", "supporting_chunk_ids": [],
                "relevant_keys": {("chunk", "support")}}
    item = _machine_result(score_results([question], fake, 1)[0])["results"][0]
    assert "text" not in item


def test_unanswerable_summary_does_not_score_retrieval_as_success():
    from compare_retrieval import unanswerable_summary

    question = {"id": "u", "answerability": "unanswerable"}
    roles = {"questions": [{"question_id": "u", "methods": {"bm25": {
        "retrieved_only_context_or_insufficient": True
    }}}]}
    result = unanswerable_summary([question], roles)
    assert result["question_count"] == 1
    assert result["ranking_metrics_available"] is False
    assert result["methods"]["bm25"]["retrieved_only_context_or_insufficient_rate"] == 1
    assert "success" not in result["methods"]["bm25"]


def test_insufficient_diagnostic_uses_only_explicit_review_roles():
    questions = [
        {"id": "u", "answerability": "unanswerable", "relevant_keys": set()},
        {"id": "a", "answerability": "unanswerable", "relevant_keys": {("chunk", "support")}},
    ]
    review = {"entries": [
        {"question_id": "u", "source_passages_inspected": [
            {"chunk_id": "tempting", "role": "related_but_insufficient"},
            {"chunk_id": "required", "role": "required"},
        ]},
        {"question_id": "a", "source_passages_inspected": [
            {"chunk_id": "context", "role": "corroborating_or_context_only"},
        ]},
    ]}
    fake_reports = [{"retrieved_ids": ["tempting", "required"]}, {"retrieved_ids": ["context"]}]
    diagnostic = insufficient_passage_diagnostic(review, questions, {"bm25": fake_reports})
    assert diagnostic["questions"][0]["methods"]["bm25"]["retrieved_labeled_insufficient_ids"] == ["tempting"]
    assert diagnostic["questions"][0]["sufficient_answer_retrieved"] is None
    assert diagnostic["questions"][1]["has_explicit_insufficient_labels"] is False
    assert diagnostic["questions"][1]["methods"]["bm25"]["contains_labeled_insufficient"] is None


def test_insufficient_legacy_labels_map_to_retrieved_source_page():
    questions = [{"id": "u", "answerability": "unanswerable", "relevant_keys": set()}]
    review = {"entries": [{"question_id": "u", "source_passages_inspected": [
        {"chunk_id": "old-p003-c002", "role": "related_but_insufficient"}
    ]}]}
    retrieved = record("new-p003-c000", source_id="old", start=3)
    report = {"retrieved_ids": [retrieved["chunk_id"]], "ranked": [retrieved]}
    location_map = {"chunk_locations": {"old-p003-c002": {
        "source_id": "old", "location": {"page_start": 3, "page_end": 3}
    }}}
    diagnostic = insufficient_passage_diagnostic(review, questions, {"bm25": [report]}, location_map)
    assert diagnostic["questions"][0]["methods"]["bm25"]["retrieved_labeled_insufficient_ids"] == ["old-p003-c002"]
