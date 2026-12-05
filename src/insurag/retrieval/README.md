# Retrieval

Add BM25, dense retrieval, hybrid candidate combination, and reranking components here. Record retrieval settings so evaluation runs can be reproduced.

Consume the JSONL chunk contract in [the ingestion README](../ingestion/README.md). Each retrieval result must preserve at least `chunk_id`, `source_id`, `source_title`, `location`, `text`, and its retrieval score. Return these fields to answer generation and the Streamlit UI so citations can be validated and rendered from source metadata.
