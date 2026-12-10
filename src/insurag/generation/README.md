# Grounded answer generation

`answer.py` generates claim-based answers from supplied retrieval passages using the Gemini API. It does not perform retrieval or profile screening.

## Architecture audit and grounding

`generate_answer` in `answer.py` is the passage-to-answer entry point. It assigns request-local tags (`S1`, `S2`, ...), asks the configured provider for structured atomic claims and limitations, resolves each tag against the supplied passage list, and sends the proposed claims, their cited passages, and every supplied passage to a separate evidence-check call. Generation and verification use the same provider for an accepted answer. The provider router owns retry and eligible failover behavior; output is buffered until both stages complete.

The generator cannot create citation metadata. The resolver derives source ID, title, chunk ID, location, document type/version, corpus freeze ID, issuing authority, and available temporal fields from the matched `Passage`. A citation is rejected if its tag is not from this request or required provenance fields are missing. Quoted spans are checked deterministically after Unicode NFC normalization and whitespace folding. This confirms citation identity and quoted-text presence, not that the surrounding paraphrase is true.

Each accepted claim has a stable per-answer `claim_id`, text, resolved citations, `evidence_classification` (`direct`, `inference`, `partial`, `conflicting`, or `insufficient`), `support_status`, `verification_status`, and `temporal_status`. Material claims and factual limitations pass the same evidence check. Claims that are unsupported or only partially supported are omitted; if other claims are supported, the answer is marked `partially_answered` and includes a generic limitation. If none can be safely presented, the answer abstains. The evidence check sees all passages so a claim cannot pass simply by omitting an opposing passage.

`citation_validation_status` records deterministic provenance (`valid`, `invalid`, `incomplete`, or `unverifiable`); claim support is reported separately. Evidence sufficiency is classified as `sufficient`, `partially_sufficient`, `insufficient`, `conflicting`, or `unavailable`. Conflict reporting requires citations to both sides. The system never selects a legal interpretation by publication date, title, or presumed authority. A claim marked current is accepted only when the source metadata says current; publication date alone does not establish legal applicability.

`Passage` retains compatibility with string or structured locations, but a presented citation now requires a non-empty source ID, source title, chunk ID, and location. Retrieval results already carry these fields. Optional publication/effective/amendment dates, source status, document type/version, and issuing authority should be populated by the caller when the corpus has them. Current corpus metadata is incomplete, so temporal applicability often remains unknown.

Screening notes are rule-check context, never evidence of approval, coverage, suitability, or final eligibility. They cannot be cited. Passage and screening text are treated as untrusted data in both prompts.

The semantic support check remains model-based rather than a formal proof. It may miss an unsupported inference or reject a valid paraphrase, and it only evaluates evidence supplied for that request. Deterministic citation validation does not establish semantic support.

## Provider configuration

Put the Google AI Studio API key in `.env` locally or in deployment secrets:

```dotenv
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-4-hydrogen
GEMINI_FALLBACK_MODELS=gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemma-4-31b-it
```

`GEMINI_MODEL` selects the primary model. `GEMINI_FALLBACK_MODELS` is an ordered comma-separated list of up to five fallback models; each must be distinct from the primary and from the other fallbacks. The list takes precedence when set, including when it is empty. For older `.env` files, the single `GEMINI_FALLBACK_MODEL` is used only when `GEMINI_FALLBACK_MODELS` is unset. All models use the same Gemini API key and project. `GOOGLE_API_KEY` is accepted if `GEMINI_API_KEY` is unset. If model configuration is malformed or the key is missing, generation returns a typed configuration error before sending a request.

These are the requested Gemini API model IDs, in primary-then-fallback order. Gemini and Gemma models use the same API adapter and key. Free-tier model access and quotas are project-specific and can change; check the AI Studio model availability and rate-limit dashboard for the project behind your API key. Configuring a model ID does not guarantee that the project can call it. In particular, verify that `gemini-4-hydrogen` is enabled for the API project before relying on it as primary; the fallback chain is only used for eligible provider failures.

Optional bounds:

| Variable | Default | Allowed range | Meaning |
|---|---:|---:|---|
| `INSURAG_PROVIDER_RETRIES` | `1` | `0`–`3` | Retries after the initial attempt, per request stage |
| `INSURAG_PROVIDER_TIMEOUT` | `45` | `5`–`120` | Request timeout in seconds |

The adapters disable SDK-level retries so the project policy controls retry counts. Gemini's SDK `HttpRetryOptions` is set to one total attempt. The Google SDK documents that its default retry count can otherwise be five; see the [Google Gen AI Python SDK reference](https://googleapis.github.io/python-genai/genai.html).

## Retry and fallback behavior

The primary model is tried first, followed by fallback models in configured order. Transient timeouts, connection errors, service overload, and ordinary rate limits receive bounded retries using exponential backoff with jitter. `Retry-After` and Gemini retry-delay guidance are honored up to the configured delay cap. Gemini exhausted quota and model-specific unavailable/not-found errors move to the next model without retrying the same exhausted/unavailable model. A model-specific not-found result does not stop the remaining configured chain.

Invalid credentials, malformed requests, unsupported parameters, refusals, malformed model output, and unsupported claims do not trigger model fallback. If all configured models are unavailable, the function returns `provider_unavailable`; it never presents partial output as a generated answer or labels a provider failure as insufficient evidence. Generation and verification use the same model for an accepted answer. If verification exhausts eligible retries, that model's answer is discarded and the next model regenerates and validates the full answer. Total requests are bounded by the six configured model slots, two stages per accepted answer, and the configured per-stage retry limit (at most 48 requests with the maximum retry setting).

Model fallback can help with model-specific service issues. It does not provide provider independence: both models share the same Gemini API key, project, billing, and potentially project-level quota limits, and may produce different answer quality or wording.

## Outcomes and logging

Statuses are `answered`, `partially_answered`, `abstained`, `validation_error`, `provider_error`, `provider_unavailable`, and `configuration_error`. Error categories are sanitized codes; raw SDK exception messages and response bodies are not returned or logged. `Answer` records generation and verification provider/model, retry count, failover use, final provider, latency, and token counts when provided by the SDK.

Operational logging defaults to `outputs/generation_log.jsonl` and stores metadata only. It never logs questions, profiles, screening notes, passages, prompt/response content, keys, or raw exceptions. It records the bounded `provider_call_count` alongside retry and model metadata. Set `INSURAG_GENERATION_LOG=0` to disable it, or set `INSURAG_GENERATION_LOG_PATH` to choose the file path.

## Tests

Tests use fake provider adapters and clients; they do not make live provider calls:

```powershell
python -m pytest src/insurag/tests/test_generation.py src/insurag/tests/test_provider_fallback.py -q
```

## Evaluation baseline and reproducibility

Before implementation, the focused generation/provider baseline was 63 passing fake-provider tests (2.50 seconds). This is a behavioral test baseline only. It is not a measure of answer correctness, real-provider latency, or token use. No live provider baseline was run. The existing reviewed 28-question dataset is a retrieval evaluation set and was not modified.

`data/annotations/generation_eval_set.json` selects eight cases from that reviewed question set, including direct facts, a law, a waiting period, conflicting passages, an individual-coverage question, exclusions, a PhilHealth amount, and an unanswerable case. Source question IDs and supporting chunk IDs are retained. Its answer rubrics have been reviewed by Jansen and independently reviewed by Julia; generated answers still need human review before answer-quality scores can be reported.

Check corpus freeze consistency without provider calls:

```powershell
python scripts/evaluate_generation.py
```

To generate a review artifact using configured provider credentials (this makes provider calls):

```powershell
python scripts/evaluate_generation.py --run --case Q12,Q19
```

`--case` may be repeated or accept comma-separated IDs. When run without `--output`, new provider runs write to `scripts/outputs/generation-evaluation-v3.json`; existing files are never replaced unless `--overwrite` is supplied. Q26 has no evidence passages and abstains without calling a provider. The artifact separates `rubric_review_status` from `answer_review_status` and records the requested primary model alongside the models that generated and verified each answer. Answer correctness, claim support, citation precision/completeness, unsupported-claim rate, abstention accuracy, conflict detection, and temporal accuracy remain `null` until a human reviewer records explicit claim-level and citation-level judgments. Keep output private if evaluation questions or answers are sensitive.

Review the `review` fields in the artifact, then calculate rates from those judgments:

```powershell
python scripts/evaluate_generation.py --score scripts/outputs/generation-evaluation-v2.json
```

The scorer uses only explicit human boolean labels and reports review counts with each rate. Claims, citations, or cases without a completed review are excluded from that metric.

Run the focused deterministic tests:

```powershell
python -m pytest src/insurag/tests/test_generation.py src/insurag/tests/test_provider_fallback.py -q -p no:cacheprovider
```

## Remaining limits

- Evidence entailment is model-based and depends on the configured model's judgment.
- The fallback model shares Gemini API availability, key, billing, and project-level quota; it does not protect against a Gemini-wide outage or project-wide quota exhaustion.
- Gemini errors can vary in provider-specific detail; unknown errors fail closed instead of retrying.
- Source applicability cannot be established when effective dates, amendment status, issuing authority, or supersession metadata are absent. No legal hierarchy engine is implemented.
- There is no answer-level human-reviewed reference set yet; model self-checks are not used as ground truth.
