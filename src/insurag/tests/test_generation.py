from types import SimpleNamespace
from insurag.generation.answer import Passage, generate_answer, ABSTAIN_TEXT


def fake_client(reply):
    msg = SimpleNamespace(content=reply)
    resp = SimpleNamespace(choices=[SimpleNamespace(message=msg)])
    create = lambda **kw: resp
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


P = [Passage(source_id="iprotect_primer", location="p.2",
             text="Death Benefit: 200% of Sum Insured")]


def test_no_passages_abstains():
    a = generate_answer("What is the death benefit?", [])
    assert a.abstained and a.text == ABSTAIN_TEXT


def test_valid_citation_passes():
    a = generate_answer("What is the death benefit?", P, client=fake_client("It is 200% of the sum insured [S1]."))
    assert not a.abstained and a.cited_tags == ["S1"]


def test_fake_citation_is_rejected():
    a = generate_answer("What is the death benefit?", P, client=fake_client("It is 300% [S9]."))
    assert a.abstained and a.invalid_tags == ["S9"]


def test_missing_citation_abstains():
    a = generate_answer("What is the death benefit?", P, client=fake_client("It is 200%."))
    assert a.abstained