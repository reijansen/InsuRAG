# Retrieval

## BM25 baseline

`bm25.py` provides a JSONL loader and a deterministic lexical retriever over the frozen corpus. The loader checks the required result fields, non-empty text, unique chunk IDs, a non-empty location object, and agreement with the `freeze_id` in `data/corpus_freeze.json`. It raises a path and line/chunk-specific error for invalid input.

Tokenization applies Unicode NFKC normalization and case folding, then extracts letter and number sequences while retaining internal periods, apostrophes, hyphens, and slashes. It does not stem words or discard numbers, policy codes, or negation.

```python
from insurag.retrieval.bm25 import BM25Retriever

retriever = BM25Retriever.from_files()
results = retriever.search("What is the waiting period for psychiatric treatment?", top_k=5)
```

Each result preserves `chunk_id`, `source_id`, `source_title`, `location`, `text`, and `corpus_freeze_id`, with an added numeric `score` and one-based `rank`. Blank or punctuation-only queries return an empty list. Non-matching queries also return no results instead of arbitrary zero-match chunks.

Run a command-line query from the repository root in PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m insurag.retrieval.bm25 --top-k 5 "What is the waiting period for psychiatric treatment?"
```

The CLI accepts these options:

| Option | Default | Purpose |
|---|---|---|
| `--top-k N` | `5` | Maximum number of ranked chunks to print. |
| `--corpus PATH` | `data/processed/chunks/corpus_chunks.jsonl` | Use another JSONL chunk corpus. |
| `--freeze PATH` | `data/corpus_freeze.json` | Use the freeze metadata that corresponds to the selected corpus. |

The positional query may be quoted as one string, or supplied as multiple words. Each result prints its rank, BM25 score, source title, source ID, location, chunk ID, and a passage preview shortened to 320 characters. Blank queries and queries with no matches produce an explanatory message. Invalid options, missing files, malformed corpus records, or freeze mismatches report an error and exit with a nonzero status.

The BM25 implementation uses `rank-bm25`, which is already listed in `requirements.txt`. No dependency installation is performed by this module. Retrieval results retain their source locations for later citation rendering; the module does not generate answers or formatted citations.

See [the ingestion README](../ingestion/README.md) for the chunk schema and citation contract. Dense retrieval, hybrid candidate combination, and reranking remain future retrieval components. Record index settings and corpus freeze IDs with evaluation results so runs are reproducible.

## Provisional BM25 evaluation

Run the draft question set from the repository root in PowerShell:

```powershell
python scripts/evaluate_retrieval.py --top-k 5
```

The script accepts `--questions PATH`, `--corpus PATH`, and `--freeze PATH` to select alternate inputs. It verifies that the question-set freeze ID matches the selected freeze and that every referenced supporting chunk ID exists in the selected corpus. It prints a console report and does not write result files.

For answerable and ambiguous questions that have supporting chunk IDs, **Recall@k** is computed per question as the fraction of its supporting IDs present in the top-k results, then macro-averaged across eligible questions. **MRR** is the reciprocal rank of the first supporting chunk, averaged across eligible questions; a question with no supporting result contributes zero. The report shows separate answerable and ambiguous metrics and an overall macro-average over both groups.

Unanswerable questions and questions without supporting IDs are excluded from both metrics. Their top-k results are printed with source, location, score, and passage previews for manual inspection of potentially misleading evidence. The question-level labels remain `draft_unreviewed`; the evaluation set records a partial source review for Q02, Q10, Q11, Q12, and Q21, pending an independent second review. All metrics are provisional and must not be treated as gold-standard retrieval quality until human review is complete.
