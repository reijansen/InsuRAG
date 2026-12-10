# InsuRAG Streamlit demo

This demo connects the pulled Phase 1 UI shell to the frozen corpus, existing retrieval implementations, and the grounded answer pipeline. It keeps the chosen question-first layout, sidebar logo/navigation, example prompts, temporary context, About view, Poppins type, and configured themes/assets.

## UI source of truth

The source of truth for visual and interaction direction is [`docs/ui_ux_direction.md`](../docs/ui_ux_direction.md), with the design assets and theme under `app/assets/`, `app/static/`, and `app/.streamlit/config.toml`. Keep changes to that interaction model: one question-first screen, optional non-sensitive session context, evidence inspection, visible uncertainty, and a separate About view. Context is currently used only to focus retrieval; it is not passed to profile screening or used as proof of eligibility.

## Architecture

```mermaid
flowchart LR
    U[Question and optional retrieval context] --> Q[QueryService validation]
    Q --> R[Configured retriever: BM25, dense, or hybrid]
    R --> C[Whole-passage context selection]
    C --> G[Structured grounded answer generation]
    G --> V[Claim evidence verification]
    V --> D[Deterministic citation and metadata validation]
    D --> F[Answer, abstention, conflict, or safe error]
    F --> UI[Answer and inspectable source passages]
    X[(Frozen corpus and freeze record)] --> R
    X --> C
```

`src/insurag/application.py` validates input, applies context to the retrieval query, enriches hits from canonical frozen-corpus records, selects whole passages within the context budget, and returns execution metadata. The context text is not given to generation. Retrieval, structured generation, claim verification, provider fallback, and citation validation remain in their existing modules. `app/runtime.py` loads configuration and caches the retriever; the embedding model initializes only when the user submits a question.

## Clean setup and launch (PowerShell)

From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set a generation provider, model, and key. For OpenAI, set `INSURAG_PRIMARY_PROVIDER=openai`, `OPENAI_MODEL`, and `OPENAI_API_KEY`. For Gemini, set `INSURAG_PRIMARY_PROVIDER=gemini`, `GEMINI_MODEL`, and `GEMINI_API_KEY`. A fallback provider is optional; configure its model and key too. Keep `.env` private.

Launch from the project root:

```powershell
python -m streamlit run app/streamlit_app.py
```

Dense and hybrid retrieval use the pinned `intfloat/multilingual-e5-small` model. Its first query may download model weights from Hugging Face. `HF_TOKEN` is optional and only authenticates Hugging Face Hub downloads. Set `INSURAG_LOCAL_FILES_ONLY=1` to require a cached model. BM25 does not need embedding weights.

## Configuration

Settings and defaults are listed in `.env.example`.

| Setting | Purpose |
|---|---|
| `INSURAG_PRIMARY_PROVIDER`, `INSURAG_FALLBACK_PROVIDER` | OpenAI/Gemini generation order |
| `OPENAI_MODEL`, `GEMINI_MODEL`, provider API keys | Hosted generation configuration |
| `INSURAG_PROVIDER_RETRIES`, `INSURAG_PROVIDER_TIMEOUT` | Bounded retries and provider timeout |
| `INSURAG_GENERATION_TEMPERATURE` | Temperature from 0 to 2; defaults to 0 |
| `INSURAG_MAX_OUTPUT_TOKENS` | Output cap from 128 to 16,384; defaults to 2,048 |
| `INSURAG_RETRIEVAL_STRATEGY` | Default `dense`, `bm25`, or `hybrid` strategy |
| `INSURAG_RETRIEVAL_TOP_K` | Number of passages to retrieve, from 1 to 20 |
| `INSURAG_CONTEXT_MAX_CHARS` | Maximum serialized evidence context in characters |
| `INSURAG_MAX_QUESTION_CHARS` | Maximum question/context input length |
| `INSURAG_EMBEDDING_MODEL`, `INSURAG_EMBEDDING_REVISION` | Dense model and pinned revision |
| `INSURAG_EMBEDDING_BATCH_SIZE`, `INSURAG_EMBEDDING_DEVICE` | Dense initialization options |
| `INSURAG_LOCAL_FILES_ONLY` | Disable model downloads when enabled |
| `INSURAG_CORPUS_PATH`, `INSURAG_FREEZE_PATH` | Frozen corpus and freeze record paths |
| `INSURAG_BM25_K1`, `INSURAG_BM25_B`, `INSURAG_HYBRID_RRF_C` | Existing retrieval settings |

The character cap is not a tokenizer-exact model context limit. Whole passages are selected in retrieval rank order; none are silently truncated. Optional reranking is not exposed because the repository has no reranker.

## Request behavior

1. The app preserves the skeleton's temporary session chat and clears both messages and context with **New chat**.
2. A submitted question is whitespace-normalized and validated. Optional context is appended only to the retrieval query; the generator receives the user's question without that context.
3. Retrieved chunk IDs are deduplicated, then source text and citation metadata are taken from the freeze-validated canonical corpus.
4. Whole passages are kept if they fit the configured serialized-context character cap; excluded passages are recorded.
5. The existing generation pipeline creates structured claims, checks their evidence support, validates citation identifiers and provenance, and applies its existing conflict/abstention behavior.
6. The UI displays the answer, status, validated citation metadata, and inspectable cited passage text. Retrieval scores are not presented as confidence. Errors are sanitized; raw provider exceptions, credentials, and filesystem paths are not shown.

## Tests

Run integration, generation, and provider tests without live API calls:

```powershell
python -m pytest src/insurag/tests/test_application.py src/insurag/tests/test_generation.py src/insurag/tests/test_provider_fallback.py -q -p no:cacheprovider
```

Run the full repository suite with:

```powershell
python -m pytest -q -p no:cacheprovider
```

## Evaluation and known limits

Retrieval benchmarks remain separate; use `scripts/compare_retrieval.py` against the reviewed retrieval set and a fixed corpus freeze. The answer-level set is not a reviewed gold set, so this integration does not claim answer correctness, claim-support, citation precision, or abstention metrics. No live-provider evaluation is run by these tests.

Source effective-date and supersession metadata are incomplete. The generator can report conflicts and unknown applicability but cannot establish legal applicability without source evidence. The app has no profile-screening flow, reranker, multi-turn evidence memory, or legal reasoning engine. It does not make coverage, approval, eligibility, or suitability decisions.
