# Grounded answer generation

Writes a plain-language answer from numbered passages only, with a citation after each claim. If the evidence is missing or not cited, it abstains.

## Files
- `answer.py`: `Passage`, `Answer`, and `generate_answer(question, passages, screening_notes=None)`.
- `examples.py`: four hand-built cases (direct answer, profile question, conflict, abstention) using passages copied from the primers.

## How it behaves
- Passages are numbered `[S1]`, `[S2]`, and so on, with their source ID and location.
- The answer must cite the passages. Fake or out-of-range tags are rejected.
- No passages, or no usable citation, returns the abstention text.
- A general-information disclaimer is added to every answer.
- Screening notes may be passed in. They are labeled as rule checks, not approval.
- Each run is logged to `outputs/generation_log.jsonl` (model, prompt version, temperature, citations). The log is not committed.

## Setup
Put these in a local `.env` file. Never commit it:

```
OPENAI_API_KEY=your-key
OPENAI_MODEL=the-model-your-team-uses
```

If `OPENAI_MODEL` is not set, a real call raises a clear error.

## Run the tests
The tests use a fake client and need no key:

```powershell
python -m pytest src/insurag/tests/test_generation.py -q
```

## Run the examples
These call the live model. Use fictional questions only:

```powershell
$env:PYTHONPATH="src"
python src/insurag/generation/examples.py
```

## Not covered yet
- The answer is checked for valid citation tags, but not for whether the cited passage actually supports the claim.
- Conflict handling relies on the prompt and has no automated test.
- The examples have not been run against the live model.
- Passages are supplied by hand. Retrieval will supply them later.