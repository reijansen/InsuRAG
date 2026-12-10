# InsuRAG Next Steps and Task Ownership

This document records the team's agreed implementation split, expected deliverables, initial technology choices, and deployment direction. Keep the frozen source corpus unchanged while building the first prototype; record any deliberate corpus update separately.

## Developer ownership

| Developer | Workstream | Tasks | Deliverables | Suggested libraries or tech |
|---|---|---|---|---|
| **Julia** | Ingestion and chunking | Read the extracted corpus records; preserve source IDs, source versions, page/section or FAQ locations, and the corpus freeze ID; normalize text without removing qualifications; create context-preserving chunks; validate missing metadata, empty text, duplicate IDs, invalid locations, and known extraction issues. | Reproducible ingestion/chunking command; JSONL chunk set; build manifest with parser and chunking settings; extraction review notes for excluded or uncertain passages. | **PyMuPDF**, **BeautifulSoup**, **Pydantic**, Python `json` and `pathlib`. All are already in `requirements.txt` or the Python standard library. Follow the [chunk and citation contract](../src/insurag/ingestion/README.md). |
| **Julia** | Retrieval evaluation | Review questions and evidence locations; evaluate Jansen's retrieval outputs; measure whether relevant chunks appear near the top; separate answerable, ambiguous, and unanswerable cases; analyze misses and recommend targeted changes to chunking or retrieval. | Reviewed retrieval labels; repeatable evaluation script; Recall@k, MRR, and nDCG@k where labels support them; brief error analysis with denominators and corpus/index version. | **pandas**, **scikit-learn**, Python; draft questions and fictional personas under `data/annotations/`. |
| **Jansen** | Retrieval baseline | Implement BM25 and multilingual dense retrieval over Julia's agreed JSONL chunk schema; compare both on the same chunks and questions; add hybrid ranking only after recording the separate baselines; return scores and citation metadata with each result; record model and retrieval settings. | Reusable retrieval module; repeatable top-k results; comparison output for Julia's evaluation; retrieval configuration. | **rank-bm25**, **sentence-transformers**, **NumPy**. The existing Sentence Transformers package can support a cross-encoder reranker later if evaluation justifies it. |
| **Jansen** | Streamlit demo | Build question input and response display; show citations and retrieved passages; add optional profile input for user-provided facts; display conditional results, uncertainty, and abstentions; provide loading and error states; avoid persisting real profile or health details. | Runnable Streamlit demo connected to retrieval and generation; inspectable evidence for each answer; clear prototype limits. | **Streamlit**, **Pydantic**. Both are already in `requirements.txt`. Use Streamlit caching for model/resource loading where appropriate. |
| **Junel** | Profile screening | Define a validated profile schema with optional fields and explicit unknown values; implement comparisons only for rules found in cited sources; represent outcomes as consistent with stated rules, conflicting with a stated rule, or unknown/conditional; keep screening separate from suitability, approval, coverage, or purchase advice. | Profile schema and screening module; rule-to-source traceability; results for fictional persona scenarios. | **Pydantic** and plain Python rule functions. Do not delegate eligibility decisions to an LLM. |
| **Junel** | Grounded answer generation and provider fallback | Generate from retrieved passages with OpenAI and Gemini; use the configured primary provider, then switch to the other provider when the primary remains unavailable or rate/quota limited after bounded retries; validate source references against supplied retrieval results; handle conflicts and missing evidence; record provider, model, prompt, and fallback reason. | Provider adapter and bounded fallback policy; answer-generation module; citation validation; prompts/configuration; reviewed examples for direct answers, profile questions, conflicts, abstentions, and simulated provider failures. | Existing **OpenAI** SDK, add Google's **`google-genai`** SDK, and **Pydantic**. Use local environment variables or deployment secrets for both API keys. |
| **All three** | Integration and review | Agree on interfaces before parallel coding; connect ingestion → retrieval → screening/generation → Streamlit; review high-risk labels and answers; run the reviewed evaluation set; record failures and limitations; prepare the demo and report. | Integrated demo; reviewed question/persona set; error log and known limitations; reproducible run notes and project report. | **Git**, **pytest**, **ruff**. Already included in `requirements.txt`. |

## Shared interface and implementation order

1. **Agree on schemas first.** Julia and Jansen use the JSONL chunk format in the [ingestion documentation](../src/insurag/ingestion/README.md). Retrieval results preserve `chunk_id`, `source_id`, `source_title`, `location`, `text`, and the retrieval score. Junel's generation input consumes those results and returns references to the supplied chunk IDs. Jansen's UI renders citation locations from the returned source metadata.
2. **Build in parallel against those interfaces.** Julia produces an initial chunk set; Jansen can use a small sample fixture for retrieval and build the Streamlit shell; Junel can implement profile and answer modules against typed example inputs.
3. **Connect the pipeline.** Test one request through ingestion artifacts, retrieval, screening/generation, and the UI before tuning.
4. **Evaluate and revise.** Julia evaluates retrieval; all three review grounding, citation accuracy, profile-screening labels, and abstention. Record settings and results against the corpus freeze ID.
5. **Prepare deployment.** Confirm model startup time, dependency size, secrets handling for both providers, source redistribution rights, and whether any persistence is genuinely needed.

## LLM provider failover

Use both OpenAI and Gemini behind one small project-owned provider interface. Keep the provider clients separate, normalize their output into one response structure, and run the same citation validation after either provider responds. Start with one configured primary provider and one configured fallback; do not randomly switch models during ordinary requests.

The request flow should be:

1. Call the primary provider and allow only a small, bounded retry policy for temporary errors, honoring `Retry-After` or provider retry guidance when available.
2. After retries are exhausted, switch to the other provider for provider-specific rate limits, temporary service errors, timeouts, or exhausted provider quota, if the fallback is configured and available.
3. Do not retry malformed requests, unsupported parameters, content-policy refusals, or invalid credentials as if they were outages. Surface configuration and request errors clearly; avoid masking a broken key by silently relying on the fallback.
4. If both providers fail, return a clear temporary-unavailable response. Do not claim an answer was generated.
5. Validate output structure and citations regardless of provider. A fallback model must not bypass the evidence and abstention rules.

Keep retries bounded because provider SDKs may already retry some transient errors. OpenAI documents distinct rate-limit, spend-limit, credit, and overload errors; Gemini distinguishes transient errors from quota/resource exhaustion. Classify the error code and response details instead of treating every HTTP 429 or exception the same. See [OpenAI error codes](https://developers.openai.com/api/docs/guides/error-codes), [OpenAI rate limits](https://developers.openai.com/api/docs/guides/rate-limits), and [Gemini troubleshooting](https://ai.google.dev/gemini-api/docs/troubleshooting).

For Streamlit streaming, do not display partial output from the primary before deciding to fail over; either buffer the primary response until it succeeds or make fallback available only before streaming begins. Log provider/model, error class, whether failover occurred, latency, and token usage, but do not log user health/profile details or API keys. Evaluate both providers on the same reviewed questions and record which model produced each result because response quality and formatting can differ.

This failover can improve resilience but cannot guarantee service: both providers can be unavailable, over quota, or unreachable. It also does not guarantee identical answers. Keep provider choice configurable and disclose a provider switch in developer logs (and in the UI when it materially affects the interaction).

## Database choice

No database is needed for the first demo. The corpus is fixed and small; package the read-only JSONL chunks and generated embedding files with the app, then run BM25 and dense retrieval from those artifacts. Keep evaluation outputs in versioned project files. Do not save real user profiles, health details, or conversations for the prototype.

If later requirements call for persistent user feedback or online corpus updates, evaluate **Supabase Postgres**. Add **pgvector** only if embeddings need to be stored and queried in Postgres. Supabase documents Postgres connections for Python and vector columns through pgvector: [connect to Postgres](https://supabase.com/docs/guides/database/connecting-to-postgres) and [vector columns](https://supabase.com/docs/guides/ai/vector-columns). A direct Python Postgres connection would add `psycopg`; it is not a current dependency. Enable and test access controls before storing any user-specific records.

## Streamlit deployment options

| Platform | Recommendation | Notes |
|---|---|---|
| **Streamlit Community Cloud** | First choice for the course demo. | Connects to GitHub and supports app secrets configured outside the repository. Confirm model and memory requirements fit the available resources. See the [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [secrets guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management). |
| **Hugging Face Spaces** | Alternative for a model-focused demo. | Use the Docker SDK for a Streamlit app; the built-in Streamlit SDK is deprecated. See [Hugging Face Streamlit Spaces](https://huggingface.co/docs/hub/spaces-sdks-streamlit). |
| **Render** | Alternative when a managed web service and more deployment configuration are useful. | Supports Git-based deployment of Python web services. Its free web services spin down after 15 minutes of inactivity. See [Render's deployment guide](https://render.com/docs/your-first-deploy). |

For the first release, try Community Cloud and keep the corpus read-only. Store API keys only in platform secrets, never in the repository. Check redistribution terms before publishing source files in a public repository. If model download/startup or resource limits make that platform unsuitable, try Hugging Face Spaces with Docker or Render.

## Current dependency status

The main implementation dependencies are listed in [`requirements.txt`](../requirements.txt): PyMuPDF, BeautifulSoup, Pydantic, `rank-bm25`, Sentence Transformers, NumPy, OpenAI, Streamlit, pandas, and scikit-learn. Add `google-genai` for Gemini provider calls. Pytest and Ruff are listed for project checks. Do not add LangChain, LlamaIndex, a vector database, or deployment-specific dependency until the implementation demonstrates a need; a small provider adapter is enough for two-provider failover. OCR tooling is conditional on extraction review; a Python OCR package alone may also require installing the OCR engine on the host.
