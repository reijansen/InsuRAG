import json
from pathlib import Path

import pytest

from insurag.ingestion.faq import build_faq_chunks, category_slug, clean, load_freeze_id, write_jsonl
from insurag.ingestion.primer import build_primer_chunks
from insurag.ingestion.validate import check_chunk, validate_file

FREEZE = "insurag-current-corpus-v1-2026-12-05"   


@pytest.fixture
def faq_file(tmp_path):
    data = {"source_id": "provided_insurer_faq_page", "retrieved_at": "2026-11-28T00:00:00+00:00",
            "categories": [
                {"category": "Life Insurance Basics", "items": [
                    {"question": "What is a rider?", "answer": "A rider is an  add-on\nbenefit."},
                    {"question": "Why choose the insurer as an insurer?", "answer": "Because of life cover."}]},
                {"category": "Health Insurance Basics", "items": [
                    {"question": "Why choose the insurer as an insurer?", "answer": "Because of health cover."}]}]}
    p = tmp_path / "faqs.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_one_chunk_per_entry_with_stable_ids(faq_file):
    a = build_faq_chunks(faq_file, FREEZE)
    b = build_faq_chunks(faq_file, FREEZE)
    assert a == b and len(a) == 3
    assert [c["location"]["question_id"] for c in a] == ["FAQ-LIFE-001", "FAQ-LIFE-002", "FAQ-HEALTH-001"]
    assert [c["chunk_index"] for c in a] == [0, 1, 2]
    assert len({c["chunk_id"] for c in a}) == 3


def test_text_keeps_question_and_answer_and_only_normalizes_whitespace(faq_file):
    c = build_faq_chunks(faq_file, FREEZE)[0]
    assert c["text"] == "Q: What is a rider?\nA: A rider is an add-on benefit."
    assert clean("a\u200b  b") == "a b"


def test_same_question_in_two_categories_stays_distinguishable(faq_file):
    chunks = build_faq_chunks(faq_file, FREEZE)
    same_q = [c for c in chunks if c["text"].startswith("Q: Why choose")]
    assert len(same_q) == 2 and same_q[0]["location"]["category"] != same_q[1]["location"]["category"]


def test_generated_file_validates(faq_file, tmp_path):
    out = tmp_path / "faq_chunks.jsonl"
    write_jsonl(build_faq_chunks(faq_file, FREEZE), out)
    rep = validate_file(out, expected_freeze_id=FREEZE)
    assert rep["n"] == 3 and rep["errors"] == []


def test_validator_catches_contract_violations():
    good = {"chunk_id": "S-x-c000", "source_id": "S", "source_title": "t", "source_type": "faq",
            "document_version": None, "corpus_freeze_id": FREEZE, "chunk_index": 0, "text": "hello",
            "location": {"category": "c", "question_id": "FAQ-C-001"}, "metadata": {}}
    assert check_chunk(good) == []
    assert any("missing field" in e for e in check_chunk({k: v for k, v in good.items() if k != "text"}))
    assert any("text is empty" in e for e in check_chunk({**good, "text": "  "}))
    assert any("page range" in e for e in check_chunk({**good, "location": {"page_start": 5, "page_end": 4}}))
    assert any("chunk_index" in e for e in check_chunk({**good, "chunk_id": "S-x-c007"}))
    assert any("source_type" in e for e in check_chunk({**good, "source_type": "blog"}))
    assert any("unexpected" in e for e in check_chunk({**good, "summary": "generated"}))


def test_file_level_checks(tmp_path):
    rec = lambda i, cid, fz=FREEZE: json.dumps({
        "chunk_id": cid, "source_id": "S", "source_title": "t", "source_type": "product_primer",
        "document_version": None, "corpus_freeze_id": fz, "chunk_index": i, "text": f"text {i}",
        "location": {"page_start": 2, "page_end": 9}, "metadata": {}})
    p = tmp_path / "c.jsonl"
    p.write_text("\n".join([rec(0, "S-p002-c000"), rec(1, "S-p002-c001"), rec(1, "S-p002-c001", "other")]), encoding="utf-8")
    msgs = " | ".join(m for _, _, m in validate_file(p, expected_freeze_id=FREEZE, page_counts={"S": 5})["errors"])
    assert "duplicate chunk_id" in msgs and "not 0.." in msgs and "more than one corpus_freeze_id" in msgs
    assert "exceeds the source's 5 pages" in msgs


def test_freeze_id_loader(tmp_path):
    p = tmp_path / "corpus_freeze.json"
    p.write_text(json.dumps({"corpus_freeze_id": FREEZE, "files": {}}), encoding="utf-8")
    assert load_freeze_id(p) == FREEZE
    p.write_text(json.dumps({"name": "x"}), encoding="utf-8")
    with pytest.raises(KeyError):
        load_freeze_id(p)


def test_category_slug():
    assert category_slug("Life Insurance Basics") == "LIFE"
    assert category_slug("New Category!") == "NEWCATEGORY"


def test_primer_chunks_preserve_pages_and_metadata(tmp_path):
    p = tmp_path / "iprotect.json"
    p.write_text(json.dumps({
        "source_id": "iprotect_primer",
        "source_file": "products/iprotect_product_primer.pdf",
        "title": "iProtect",
        "product": "iProtect",
        "version": None,
        "pages": [
            {"page": 1, "text": "iProtect\n  PRODUCT  PRIMER"},
            {"page": 2, "text": "Renewability"},
        ],
    }), encoding="utf-8")
    chunks = build_primer_chunks(p, FREEZE)
    assert len(chunks) == 2
    assert chunks[0]["chunk_id"] == "iprotect_primer-p001-c000"
    assert chunks[1]["chunk_id"] == "iprotect_primer-p002-c001"
    assert chunks[0]["location"] == {"page_start": 1, "page_end": 1}
    assert chunks[0]["text"] == "iProtect PRODUCT PRIMER"
    assert chunks[0]["metadata"]["product_name"] == "iProtect"


def test_primer_chunks_skip_blank_pages(tmp_path):
    p = tmp_path / "abundance.json"
    p.write_text(json.dumps({
        "source_id": "abundance_primer", "title": "Abundance", "product": "Abundance",
        "version": None, "pages": [{"page": 14, "text": "Content"}, {"page": 15, "text": "   "}],
    }), encoding="utf-8")
    chunks = build_primer_chunks(p, FREEZE)
    assert len(chunks) == 1
    assert chunks[0]["chunk_index"] == 0


def test_primer_known_extraction_problem_is_flagged(tmp_path):
    p = tmp_path / "abundance.json"
    p.write_text(json.dumps({
        "source_id": "abundance_primer", "title": "Abundance", "product": "Abundance",
        "version": None, "pages": [{"page": 12, "text": "garbled extracted text"}],
    }), encoding="utf-8")
    chunk = build_primer_chunks(p, FREEZE)[0]
    assert chunk["metadata"]["extraction_status"] == "known_extraction_problem"
    assert "garbled" in chunk["metadata"]["extraction_finding"]
