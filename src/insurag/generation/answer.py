import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel

PROMPT_VERSION = "v1"
ABSTAIN_TEXT = ("I can't answer this from the documents I have. "
                "Please check with the insurer or a licensed professional.")
DISCLAIMER = "This is general information only. Confirm with the insurer or a licensed professional."

SYSTEM_PROMPT = """You explain insurance product documents in plain language.
Rules:
1. Use ONLY the numbered passages given. Do not use outside knowledge.
2. After every material claim, cite the passage tag like [S1].
3. If passages conflict, say they conflict and cite both.
4. If the passages do not answer the question, say you do not have enough information.
5. Never say the user is approved, covered, or guaranteed to qualify. Final eligibility is decided by underwriting.
6. Do not estimate prices. Quote numbers exactly as written."""


class Passage(BaseModel):
    source_id: str
    location: str
    text: str


class Answer(BaseModel):
    text: str
    cited_tags: list[str]
    invalid_tags: list[str]
    abstained: bool
    model: str
    prompt_version: str


def build_context(passages: list[Passage]) -> str:
    return "\n\n".join(
        f"[S{i}] ({p.source_id}, {p.location})\n{p.text}"
        for i, p in enumerate(passages, start=1)
    )


def _make_client():
    from openai import OpenAI
    load_dotenv()
    return OpenAI()


def generate_answer(question: str, passages: list[Passage],
                    screening_notes: Optional[str] = None, client=None) -> Answer:
    model = os.getenv("OPENAI_MODEL", "unset")
    if not passages:
        return Answer(text=ABSTAIN_TEXT, cited_tags=[], invalid_tags=[],
                      abstained=True, model=model, prompt_version=PROMPT_VERSION)

    if client is None:
        if model == "unset":
            raise RuntimeError("Set OPENAI_MODEL in .env before calling the model.")
        client = _make_client()
    user = f"Passages:\n{build_context(passages)}\n\nQuestion: {question}"
    if screening_notes:
        user += f"\n\nScreening notes (rule checks, not approval):\n{screening_notes}"

    resp = client.chat.completions.create(
        model=model, temperature=0,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": user}],
    )
    text = resp.choices[0].message.content or ""

    tags = sorted(set(re.findall(r"\[(S\d+)\]", text)))
    valid = {f"S{i}" for i in range(1, len(passages) + 1)}
    invalid = [t for t in tags if t not in valid]
    good = [t for t in tags if t in valid]

    if invalid or not good:   # no usable citation -> do not show an unsupported answer
        answer = Answer(text=ABSTAIN_TEXT, cited_tags=good, invalid_tags=invalid,
                        abstained=True, model=model, prompt_version=PROMPT_VERSION)
    else:
        answer = Answer(text=f"{text}\n\n{DISCLAIMER}", cited_tags=good, invalid_tags=[],
                        abstained=False, model=model, prompt_version=PROMPT_VERSION)
    _log(question, answer)
    return answer


def _log(question: str, answer: Answer) -> None:
    """Record settings for each run. Use fictional questions only."""
    Path("outputs").mkdir(exist_ok=True)
    row = {"time": datetime.now(timezone.utc).isoformat(), "question": question,
           "model": answer.model, "prompt_version": answer.prompt_version,
           "temperature": 0, "abstained": answer.abstained, "cited": answer.cited_tags}
    with open("outputs/generation_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")