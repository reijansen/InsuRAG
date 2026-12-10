# Grounded answer generation

`answer.py` generates claim-based answers from supplied retrieval passages and can use OpenAI or Gemini. It does not perform retrieval or profile screening.

## Architecture audit and grounding

`generate_answer` in `answer.py` is the passage-to-answer entry point. It assigns request-local tags (`S1`, `S2`, ...), asks the configured provider for structured atomic claims and limitations, resolves each tag against the supplied passage list, and sends the proposed claims, their cited passages, and every supplied passage to a separate evidence-check call. Generation and verification use the same provider for an accepted answer. The provider router owns retry and eligible failover behavior; output is buffered until both stages complete.

The generator cannot create citation metadata. The resolver derives source ID, title, chunk ID, location, document type/version, corpus freeze ID, issuing authority, and available temporal fields from the matched `Passage`. A citation is rejected if its tag is not from this request or required provenance fields are missing. Quoted spans are checked deterministically after Unicode NFC normalization and whitespace folding. This confirms citation identity and quoted-text presence, not that the surrounding paraphrase is true.

Each accepted claim has a stable per-answer `claim_id`, text, resolved citations, `evidence_classification` (`direct`, `inference`, `partial`, `conflicting`, or `insufficient`), `support_status`, `verification_status`, and `temporal_status`. Material claims and factual limitations pass the same evidence check. Claims that are unsupported or only partially supported are omitted; if other claims are supported, the answer is marked `partially_answered` and includes a generic limitation. If none can be safely presented, the answer abstains. The evidence check sees all passages so a claim cannot pass simply by omitting an opposing passage.

`citation_validation_status` records deterministic provenance (`valid`, `invalid`, `incomplete`, or `unverifiable`); claim support is reported separately. Evidence sufficiency is classified as `sufficient`, `partially_sufficient`, `insufficient`, `conflicting`, or `unavailable`. Conflict reporting requires citations to both sides. The system never selects a legal interpretation by publication date, title, or presumed authority. A claim marked current is accepted only when the source metadata says current; publication date alone does not establish legal applicability.

`Passage` retains compatibility with string or structured locations, but a presented citation now requires a non-empty source ID, source title, chunk ID, and location. Retrieval results already carry these fields. Optional publication/effective/amendment dates, source status, document type/version, and issuing authority should be populated by the caller when the corpus has them. Current corpus metadata is incomplete, so temporal applicability often remains unknown.

Screening notes are rule-check context, never evidence of approval, coverage, suitability, or final eligibility. They cannot be cited. Passage and screening text are treated as untrusted data in both prompts.

The semantic support check remains model-based rather than a formal proof. It may miss an unsupported inference or reject a valid paraphrase, and it only evaluates evidence supplied for that request. Deterministic citation validation does not establish semantic support.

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

Statuses are `answered`, `partially_answered`, `abstained`, `validation_error`, `provider_error`, `provider_unavailable`, and `configuration_error`. Error categories are sanitized codes; raw SDK exception messages and response bodies are not returned or logged. `Answer` records generation and verification provider/model, retry count, failover use, final provider, latency, and token counts when provided by the SDK.

Operational logging defaults to `outputs/generation_log.jsonl` and stores metadata only. It never logs questions, profiles, screening notes, passages, prompt/response content, keys, or raw exceptions. Set `INSURAG_GENERATION_LOG=0` to disable it, or set `INSURAG_GENERATION_LOG_PATH` to choose the file path.

## Tests

Tests use fake provider adapters and clients; they do not make live provider calls:

```powershell
python -m pytest src/insurag/tests/test_generation.py src/insurag/tests/test_provider_fallback.py -q
```

## Evaluation baseline and reproducibility

Before implementation, the focused generation/provider baseline was 63 passing fake-provider tests (2.50 seconds). This is a behavioral test baseline only. It is not a measure of answer correctness, real-provider latency, or token use. No live provider baseline was run. The existing reviewed 28-question dataset is a retrieval evaluation set and was not modified.

`data/annotations/generation_eval_set.json` selects eight cases from that reviewed question set, including direct facts, a law, a waiting period, conflicting passages, an individual-coverage question, exclusions, a PhilHealth amount, and an unanswerable case. Source question IDs and supporting chunk IDs are retained. Its answer-level rubrics are explicitly pending human review; it is not a gold set and no answer-quality scores are reported.

Check corpus freeze consistency without provider calls:

```powershell
python scripts/evaluate_generation.py
```

To generate a review artifact using configured provider credentials (this makes provider calls):

```powershell
python scripts/evaluate_generation.py --run --output scripts/outputs/generation-evaluation.json
```

The artifact records raw structured answers and provider metadata. Answer correctness, claim support, citation precision/completeness, unsupported-claim rate, abstention accuracy, conflict detection, and temporal accuracy remain `null` until a human reviewer records claim-level and citation-level judgments. Keep the output private if evaluation questions or answers are sensitive.

Review the `review` fields in the artifact, then calculate rates from those judgments:

```powershell
python scripts/evaluate_generation.py --score scripts/outputs/generation-evaluation.json
```

The scorer uses only explicit human boolean labels and reports review counts with each rate. Claims, citations, or cases without a completed review are excluded from that metric.

Run the focused deterministic tests:

```powershell
python -m pytest src/insurag/tests/test_generation.py src/insurag/tests/test_provider_fallback.py -q -p no:cacheprovider
```

## Remaining limits

- Evidence entailment is model-based and depends on the configured model's judgment.
- The fallback path provides no guarantee of service availability or equivalent responses.
- Gemini errors can vary in provider-specific detail; unknown errors fail closed instead of retrying.
- Source applicability cannot be established when effective dates, amendment status, issuing authority, or supersession metadata are absent. No legal hierarchy engine is implemented.
- There is no answer-level human-reviewed reference set yet; model self-checks are not used as ground truth.
