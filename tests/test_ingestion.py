import json
from pathlib import Path

import pytest

from insurag.ingestion.faq import build_faq_chunks, category_slug, clean, load_freeze_id, write_jsonl
from insurag.ingestion.primer import build_primer_chunks
from insurag.ingestion.law import build_law_chunks
from insurag.ingestion.philhealth import build_case_rate_chunks, build_benefit_chunks
from insurag.ingestion.validate import check_chunk, validate_file
from insurag.ingestion.chunking import chunk_text
from scripts.extract_corpus import extract_html

FREEZE = "insurag-current-corpus-v1-2026-12-05"   


class WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


@pytest.fixture
def tokenizer():
    return WordTokenizer()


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


def test_one_chunk_per_entry_with_stable_ids(faq_file, tokenizer):
    a = build_faq_chunks(faq_file, FREEZE, tokenizer=tokenizer)
    b = build_faq_chunks(faq_file, FREEZE, tokenizer=tokenizer)
    assert a == b and len(a) == 3
    assert [c["location"]["question_id"] for c in a] == ["FAQ-LIFE-001", "FAQ-LIFE-002", "FAQ-HEALTH-001"]
    assert [c["chunk_index"] for c in a] == [0, 1, 2]
    assert len({c["chunk_id"] for c in a}) == 3


def test_text_keeps_question_and_answer_and_only_normalizes_whitespace(faq_file, tokenizer):
    c = build_faq_chunks(faq_file, FREEZE, tokenizer=tokenizer)[0]
    assert c["text"] == "Q: What is a rider?\nA: A rider is an add-on benefit."
    assert clean("a\u200b  b") == "a b"


def test_same_question_in_two_categories_stays_distinguishable(faq_file, tokenizer):
    chunks = build_faq_chunks(faq_file, FREEZE, tokenizer=tokenizer)
    same_q = [c for c in chunks if c["text"].startswith("Q: Why choose")]
    assert len(same_q) == 2 and same_q[0]["location"]["category"] != same_q[1]["location"]["category"]


def test_generated_file_validates(faq_file, tmp_path, tokenizer):
    out = tmp_path / "faq_chunks.jsonl"
    write_jsonl(build_faq_chunks(faq_file, FREEZE, tokenizer=tokenizer), out)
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


def test_primer_chunks_preserve_pages_and_metadata(tmp_path, tokenizer):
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
    chunks = build_primer_chunks(p, FREEZE, tokenizer=tokenizer)
    assert len(chunks) == 2
    assert chunks[0]["chunk_id"] == "iprotect_primer-p001-c000"
    assert chunks[1]["chunk_id"] == "iprotect_primer-p002-c001"
    assert chunks[0]["location"] == {"page_start": 1, "page_end": 1}
    assert chunks[0]["text"] == "iProtect\nPRODUCT PRIMER"
    assert chunks[0]["metadata"]["parent_id"] == "iprotect_primer"
    assert chunks[0]["metadata"]["source_file"] == "products/iprotect_product_primer.pdf"
    assert chunks[0]["metadata"]["product_name"] == "iProtect"


def test_primer_chunks_skip_blank_pages(tmp_path, tokenizer):
    p = tmp_path / "abundance.json"
    p.write_text(json.dumps({
        "source_id": "abundance_primer", "title": "Abundance", "product": "Abundance",
        "version": None, "pages": [{"page": 14, "text": "Content"}, {"page": 15, "text": "   "}],
    }), encoding="utf-8")
    chunks = build_primer_chunks(p, FREEZE, tokenizer=tokenizer)
    assert len(chunks) == 1
    assert chunks[0]["chunk_index"] == 0


def test_primer_known_extraction_problem_is_audited_and_excluded(tmp_path, tokenizer):
    p = tmp_path / "abundance.json"
    p.write_text(json.dumps({
        "source_id": "abundance_primer", "title": "Abundance", "product": "Abundance",
        "version": None, "pages": [{"page": 12, "text": "garbled extracted text"}],
    }), encoding="utf-8")
    exclusions = []
    assert build_primer_chunks(p, FREEZE, tokenizer=tokenizer, exclusions=exclusions) == []
    assert exclusions == [{"source_id": "abundance_primer", "source_file": None,
                           "location": {"page_start": 12, "page_end": 12}, "status": "excluded",
                           "reason": "page text is garbled in the source extraction"}]


def test_law_chunks_preserve_pages_and_source_type(tmp_path, tokenizer):
    p = tmp_path / "ra_11765.json"
    p.write_text(json.dumps({
        "source_id": "ra_11765",
        "source_file": "regulatory/ra_11765_financial_consumer_protection_act.pdf",
        "title": "Republic Act No. 11765",
        "version": None,
        "pages": [{"page": 1, "text": "Section 1. Short Title."}, {"page": 2, "text": "  "}],
    }), encoding="utf-8")
    chunks = build_law_chunks(p, FREEZE, tokenizer=tokenizer)
    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == "ra_11765-p001-c000"
    assert chunks[0]["source_type"] == "law"
    assert chunks[0]["location"] == {"page_start": 1, "page_end": 1, "section": "Section 1. Short Title."}
    assert chunks[0]["text"] == "Section 1. Short Title."


def test_case_rate_chunks_preserve_record_locator(tmp_path, tokenizer):
    p = tmp_path / "case_rates.json"
    p.write_text(json.dumps({
        "dataset_id": "philhealth_case_rates_persona_relevant",
        "retrieved_at": "2026-11-29",
        "records": [{
            "record_id": "hypertension_i10_9",
            "care_setting": "inpatient",
            "search_type": "ICD-10 diagnosis",
            "code": "I10.9",
            "description": "Essential hypertension",
            "case_rate_php": 11700,
            "health_facility_fee_php": 8190,
            "professional_fee_php": 3510,
            "source": {"title": "Annex A", "published": "2024-02-28", "location": "Annex A row"},
            "limitations": ["Inpatient only."],
        }],
    }), encoding="utf-8")
    chunks = build_case_rate_chunks(p, FREEZE, tokenizer=tokenizer)
    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == "philhealth_case_rates_persona_relevant-hypertension_i10_9-c000"
    assert chunks[0]["source_type"] == "philhealth_case_rate"
    assert chunks[0]["location"]["record_id"] == "hypertension_i10_9"
    assert "PHP 11700" in chunks[0]["text"]


def test_benefit_chunks_use_token_overlap_and_keep_source_type(tmp_path, tokenizer):
    p = tmp_path / "benefits.json"
    p.write_text(json.dumps({
        "source_id": "philhealth_benefits_page",
        "title": "PhilHealth Benefits",
        "source_url": "https://example.test/benefits",
        "text": " ".join([f"word{i}" for i in range(420)]),
    }), encoding="utf-8")
    chunks = build_benefit_chunks(p, FREEZE, tokenizer=tokenizer, chunk_size=350, overlap=50)
    assert len(chunks) == 2
    assert chunks[0]["source_type"] == "philhealth_benefit"
    assert chunks[0]["location"] == {"section": "Text segment 1"}
    assert chunks[1]["text"] .split()[0] == "word250"


def test_token_chunking_respects_limit_and_overlap(tokenizer):
    text = " ".join(f"word{i}." for i in range(35))
    chunks = chunk_text(text, tokenizer, chunk_size=12, overlap=3)
    assert all(len(tokenizer.encode(chunk)) <= 12 for chunk in chunks)
    assert len(chunks) > 2
    assert set(chunks[0].split()[-3:]) & set(chunks[1].split()[:3])


def test_token_chunking_keeps_sentences_and_legal_sections(tokenizer):
    text = "Section 4. Eligibility. A member must apply. Coverage begins later."
    chunks = chunk_text(text, tokenizer, chunk_size=7, overlap=1)
    assert chunks[0].startswith("Section 4. Eligibility.")
    assert "A member must apply." in " ".join(chunks)
    assert "Coverage begins later." in " ".join(chunks)


def test_split_legal_section_keeps_heading_location(tmp_path, tokenizer):
    p = tmp_path / "law.json"
    p.write_text(json.dumps({"source_id": "law", "title": "Act", "document_type": "statute",
                            "pages": [{"page": 3, "text": "Section 4. Eligibility. This law applies to members. A member must file a form. The office shall review the form. The benefit begins after approval."}]}), encoding="utf-8")
    chunks = build_law_chunks(p, FREEZE, tokenizer=tokenizer, chunk_size=8, overlap=2)
    assert len(chunks) > 1
    assert all(chunk["location"]["section"] == "Section 4. Eligibility." for chunk in chunks)


def test_legal_chunk_location_lists_each_section_heading_it_contains(tmp_path, tokenizer):
    p = tmp_path / "law.json"
    p.write_text(json.dumps({
        "source_id": "law", "title": "Act", "document_type": "statute",
        "pages": [{"page": 1, "text": (
            "Section 1. Short Title. This Act has a title. "
            "Section 2. Declaration of Policy. The following rights are protected."
        )}],
    }), encoding="utf-8")
    chunks = build_law_chunks(p, FREEZE, tokenizer=tokenizer, chunk_size=100, overlap=0)
    assert len(chunks) == 1
    assert chunks[0]["location"]["section"] == (
        "Section 1. Short Title. | Section 2. Declaration of Policy."
    )
    assert chunks[0]["chunk_id"] == "law-p001-c000"


def test_table_rows_remain_structured_and_heading_is_retained(tokenizer, tmp_path):
    p = tmp_path / "benefits.json"
    p.write_text(json.dumps({"source_id": "html_benefits", "title": "Benefits", "document_type": "web_page",
                            "text": "Benefit Package | Amount\nMental health | PHP 9000\nDental | PHP 1200"}), encoding="utf-8")
    chunks = build_benefit_chunks(p, FREEZE, tokenizer=tokenizer, chunk_size=10, overlap=2)
    assert chunks[0]["text"].splitlines() == ["Benefit Package | Amount", "Mental health | PHP 9000"]
    assert "Benefit Package | Amount" in chunks[1]["text"]
    assert chunks[0]["metadata"]["document_type"] == "web_page"
    assert chunks[0]["metadata"]["parent_id"] == "html_benefits"


def test_html_extraction_keeps_table_rows_together(tmp_path, monkeypatch):
    raw = tmp_path / "benefits.html"
    raw.write_text("<html><title>Benefits</title><body><h2>Packages</h2><table><tr><th>Package</th><th>Amount</th></tr><tr><td>Mental health</td><td>PHP 9000</td></tr></table></body></html>", encoding="utf-8")
    monkeypatch.setattr("scripts.extract_corpus.RAW", tmp_path)
    record = extract_html("benefits", "benefits.html", {"title": "Benefits", "type": "benefit_page"})
    assert "Package | Amount" in record["text"]
    assert "Mental health | PHP 9000" in record["text"]
