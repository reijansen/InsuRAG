# Grounded answer generation

`answer.py` generates claim-based answers from supplied retrieval passages and can use OpenAI or Gemini. It does not perform retrieval or profile screening.

## Interface and grounding

- `Passage` accepts `source_id`, `location`, and `text`, plus optional `chunk_id` and `source_title`. Existing string locations continue to work; retrieval may pass structured location objects.
- `generate_answer(question, passages, screening_notes=None, client=None)` remains the entry point. `client` preserves the legacy OpenAI SDK test seam. For deterministic adapter tests, pass `provider_adapters`.
- `Answer` preserves `text`, `cited_tags`, `invalid_tags`, `abstained`, `model`, and `prompt_version`; it also returns typed status, source-resolved citations, claim data, provider attribution, retry/fallback metadata, latency, and token usage.
- Tags are assigned by passage order for each request (`S1`, `S2`, ...). Citations resolve to the input chunk ID, source ID, title, and location. No source metadata is accepted from the model.
- Claims and factual limitations must cite supplied passages. Each returned claim has a per-answer ID, resolved citations, an evidence classification (`direct_support` or `conflict_described`), and a `supported` verification status. Factual limitations are available as `limitation_claims` with the same fields.
- The evidence check receives each claim, its cited passage text, and all supplied passages so it can detect omitted conflicts. A malformed or unsupported answer fails closed.
- The support check is LLM-based, not a formal proof. It can miss an unsupported inference or reject a valid paraphrase. It does not independently search beyond the passages supplied for the request.
- Screening notes are rule-check context, never evidence of approval, coverage, suitability, or final eligibility. They cannot be cited as a source.
- Passage and screening text are treated as untrusted data. Provider output is buffered until generation and evidence checking finish, so no partial answer is returned during failover.

## Provider configuration

The defaults preserve current OpenAI-only deployments. Put keys in `.env` locally or in deployment secrets:

```dotenv
OPENAI_API_KEY=...
OPENAI_MODEL=...
INSURAG_PRIMARY_PROVIDER=openai
```

To enable Gemini as a fallback, add:

```dotenv
GEMINI_API_KEY=...
GEMINI_MODEL=...
INSURAG_FALLBACK_PROVIDER=gemini
```

`GOOGLE_API_KEY` is also accepted for Gemini credentials if `GEMINI_API_KEY` is unset.

`INSURAG_PRIMARY_PROVIDER` and `INSURAG_FALLBACK_PROVIDER` accept `openai` or `gemini`. The fallback is disabled unless explicitly configured. Existing `OPENAI_API_KEY` and `OPENAI_MODEL` settings continue to work. If a configured provider is missing its model or key, generation returns a typed configuration error before sending a request; it does not silently bypass the misconfiguration.

Optional bounds:

| Variable | Default | Allowed range | Meaning |
|---|---:|---:|---|
| `INSURAG_PROVIDER_RETRIES` | `1` | `0`–`3` | Retries after the initial attempt, per request stage |
| `INSURAG_PROVIDER_TIMEOUT` | `45` | `5`–`120` | Request timeout in seconds |

The adapters disable SDK-level retries so the project policy controls retry counts. Gemini's SDK `HttpRetryOptions` is set to one total attempt. The Google SDK documents that its default retry count can otherwise be five; see the [Google Gen AI Python SDK reference](https://googleapis.github.io/python-genai/genai.html).

## Retry and fallback behavior

The primary is tried first. Transient timeouts, connection errors, service overload, and ordinary rate limits receive bounded retries using exponential backoff with jitter. `Retry-After` and Gemini retry-delay guidance are honored up to the configured delay cap. Provider-specific exhausted quota can fail over immediately when marked as non-retryable exhaustion.

Invalid credentials, malformed requests, unsupported parameters, refusals, malformed model output, and unsupported claims do not trigger fallback. If both providers are unavailable, the function returns `provider_unavailable`; it never presents partial output as a generated answer. Generation and verification use the same provider/model for an accepted answer. If verification exhausts transient retries, the primary answer is discarded and the fallback regenerates and validates the full answer.

Fallback can improve availability, but providers can both be unavailable and may produce different answer quality or wording.

## Outcomes and logging

Statuses are `answered`, `abstained`, `validation_error`, `provider_error`, `provider_unavailable`, and `configuration_error`. Error categories are sanitized codes; raw SDK exception messages and response bodies are not returned or logged. `Answer` records generation and verification provider/model, retry count, failover use, final provider, latency, and token counts when provided by the SDK.

Operational logging defaults to `outputs/generation_log.jsonl` and stores metadata only. It never logs questions, profiles, screening notes, passages, prompt/response content, keys, or raw exceptions. Set `INSURAG_GENERATION_LOG=0` to disable it, or set `INSURAG_GENERATION_LOG_PATH` to choose the file path.

## Tests

Tests use fake provider adapters and clients; they do not make live provider calls:

```powershell
python -m pytest src/insurag/tests/test_generation.py src/insurag/tests/test_provider_fallback.py -q
```

## Evaluation baseline

The pre-change generation/provider baseline was 63 passing fake-provider tests (2.50 seconds on the local test run). This checks behavior and error handling, not answer correctness or real provider latency. The reviewed 28-question set measures retrieval relevance only; the available answer scenarios are marked draft and need a second review. There is no reviewed answer-level dataset for claim support, citation accuracy/completeness, abstention quality, or representative legal, benefit, waiting-period, age, limit, and exception questions, so those metrics are not reported.

## Remaining limits

- Evidence entailment is model-based and depends on the configured model's judgment.
- The fallback path provides no guarantee of service availability or equivalent responses.
- Gemini errors can vary in provider-specific detail; unknown errors fail closed instead of retrying.
