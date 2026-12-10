# Grounded answer generation

`answer.py` generates claim-based answers from supplied retrieval passages. It does not perform retrieval and does not add provider fallback.

## Interface

- `Passage` accepts `source_id`, `location`, and `text`; it also accepts optional `chunk_id` and `source_title`. Existing callers that pass a string location continue to work; retrieval can pass its structured location object directly.
- `generate_answer(question, passages, screening_notes=None, client=None)` remains the entry point. `client` is injectable for tests.
- `Answer` returns typed `status`, `abstained`, `claims`, source-resolved `citations`, `limitations`, `cited_tags`, and safe error metadata. Status is `answered`, `abstained`, `validation_error`, or `provider_error`.
- Citation tags are assigned by passage order for each request (`S1`, `S2`, ...). Each returned citation maps to the passage's chunk ID, source ID, title, and location. When no chunk ID is present, a request-local source/index ID is used.

## Grounding and validation

The model returns atomic claims with passage tags in JSON. The module rejects malformed output and tags that do not resolve to supplied passages. It then makes a separate, strict entailment-check call for every claim against only the cited passage text. Any unsupported claim or failed/malformed check causes the whole answer to abstain. Citation metadata is assembled from input passages, never from model-generated source details. Passage text is serialized as delimited data and treated as untrusted input.

This support check is model-based, not a formal proof. A model can still miss an unsupported inference or reject a valid paraphrase. Review answers and keep reviewed question/evidence cases in the project evaluation set. The validator intentionally fails closed when it cannot complete.

Screening notes are context for rule checks, not evidence of approval, coverage, suitability, or final eligibility. Claims about a screening result still need passage support. The generator never uses screening notes as a citation source.

## Setup and privacy

Set `OPENAI_API_KEY` and `OPENAI_MODEL` in `.env` or deployment secrets. The project uses OpenAI for both generation and evidence checking. This module does not implement retries or provider fallback.

Operational logging defaults to `outputs/generation_log.jsonl`. It records timestamp, provider/model, prompt version, status, abstention, citation tags, and error class only. It never writes the question, screening notes, passage text, raw provider error, or API key. Set `INSURAG_GENERATION_LOG=0` to disable logging, or set `INSURAG_GENERATION_LOG_PATH` to choose another path.

## Tests

Tests use fake clients and fixed passages. They do not make live provider calls:

```powershell
python -m pytest src/insurag/tests/test_generation.py -q
```

## Remaining limits

- Support validation uses the configured LLM and adds a second request per non-abstaining answer.
- Conflict reporting depends on the generator identifying conflicts; no independent corpus-wide contradiction search is performed.
- Provider fallback and live model quality evaluation are outside this module.
