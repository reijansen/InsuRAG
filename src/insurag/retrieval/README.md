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

## Multilingual dense baseline

`dense.py` provides an independent dense retriever over the same frozen JSONL chunk schema. Its default model is [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small), pinned to revision [`614241f622f53c4eeff9890bdc4f31cfecc418b3`](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3). The model card documents multilingual support and retrieval prefixes. Model input is encoded as `passage: ...` for chunks and `query: ...` for searches.

```python
from insurag.retrieval.dense import DenseRetriever

retriever = DenseRetriever.from_files()
results = retriever.search("What is the waiting period for psychiatric treatment?", top_k=5)
```

`from_files()` uses the existing `load_chunks()` validation against `data/corpus_freeze.json`. Constructor options allow a different `model_name`, `revision` (the pinned revision is the default), `batch_size` (default `32`), `device`, `cache_folder`, `local_files_only`, or a shorter `max_seq_length`. For example, set `local_files_only=True` to require an already cached model. If loading fails, the error identifies the model and explains how to use a cached/local copy or permit the initial download. Model files use the Hugging Face cache by default; they are not written into the repository.

The model L2-normalizes embeddings, and retrieval ranks by their dot product, which is cosine similarity. Equal scores retain original corpus order. Results contain the same citation fields as BM25 (`chunk_id`, `source_id`, `source_title`, `location`, `text`, and `corpus_freeze_id`) plus a floating-point similarity `score` and one-based `rank`. Blank queries return an empty list. Search scores are similarity values, not probabilities.

The loaded model and all normalized corpus embeddings are held in memory for the lifetime of a `DenseRetriever` instance. Create one instance and reuse it across searches to avoid re-encoding the corpus. The default E5 model has a 512-token input limit; longer chunks are truncated by the model, so this baseline can miss evidence near the end of the current page-level chunks. The configured `max_seq_length` is recorded on the instance, but increasing it beyond the model's supported limit does not extend the model. A future persisted index would need to store embeddings together with chunk IDs, model/revision, normalization, input-prefix, tokenizer/sequence-length, and corpus-freeze metadata.

### Retrieval settings record

This section separates code defaults from settings verified in completed runs. The comparison script prints and optionally saves its effective settings for every successful run; use that record alongside any metrics you report.

#### Configured defaults

| Setting | BM25 | Dense |
|---|---|---|
| Corpus freeze | `insurag-current-corpus-v2-2026-12-08` | `insurag-current-corpus-v2-2026-12-08` |
| Tokenization / input | Unicode NFKC, case-folding, letter/number tokens preserving internal `.`, apostrophe, hyphen, and `/`; no stemming | E5 prefixes: `passage: ` for chunks and `query: ` for questions |
| Model | `rank-bm25` `BM25Okapi` | `intfloat/multilingual-e5-small` @ pinned revision `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| Main parameters | `k1=1.5`, `b=0.75` | batch size `32`; L2-normalized embeddings; cosine similarity via normalized dot product |
| Sequence length | Not applicable | Model limit is 512 tokens; no explicit override by default. Longer inputs are truncated. |
| `top_k` | Retriever default `5`; evaluation default `5` | Retriever default `5`; evaluation default `5` |
| Device | Not applicable | Not specified by default (`device=None`; selected by Sentence Transformers/runtime) |

For dense retrieval, the model and normalized chunk embeddings are held in memory by the retriever instance. The model files are expected in the external Hugging Face cache or a supplied local path; they are not stored in the repository. `max_seq_length` is the model-configured value unless a shorter override is explicitly supplied. Increasing it cannot exceed the model's supported limit.

#### Historical run record (2026-12-08)

| Run | Dataset / review status | Corpus | Settings actually recorded | Metrics / run metadata |
|---|---|---|---|---|
| BM25 partial-review rerun | `insurag_eval_v1_partial_review` / `partially_reviewed` | `insurag-current-corpus-v2-2026-12-08` | `BM25Okapi`; tokenizer as above; `k1=1.5`; `b=0.75`; `top_k=5`; exact supporting chunk-ID relevance | Answerable: Recall@5 `0.778`, MRR `0.534` (`n=18`); ambiguous: `0.250`, `0.125` (`n=2`); overall: `0.725`, `0.493` (`n=20`). Run date/time was not recorded. See [retrieval baseline findings](../../../docs/retrieval_baseline_findings.md). |
| Dense standalone run | — | — | No separate standalone evaluation run recorded | Dense metrics are available in the completed three-way comparison below. |
| Three-way comparison | `insurag_eval_v1_partial_review` / `partially_reviewed` | `insurag-current-corpus-v2-2026-12-08` | `top_k=5`; BM25 `k1=1.5`, `b=0.75`; dense `intfloat/multilingual-e5-small` @ `614241f622f53c4eeff9890bdc4f31cfecc418b3`, batch size `32`, model default max sequence length, E5 prefixes, normalized embeddings/cosine similarity; hybrid RRF `c=60`, candidate depth `5`; exact chunk-ID relevance; local-only model load; device auto-selected | Run date `2026-12-08` (exact UTC time not saved). Metrics by method are recorded below. |

The comparison script validates the evaluation set and review record before scoring. When annotation and selected corpus freezes match, relevance uses exact chunk IDs. If they differ, page-level mapping is allowed only when the selected freeze explicitly names the annotation freeze in `scope_change_from`. A required chunk maps to its `(source_id, page)` span, and a retrieved chunk counts for each annotated page its own span overlaps. All pages in an annotated span must exist in the selected corpus; otherwise evaluation stops. Page mapping is coarse: it can credit a chunk that covers only part of the evidence on a page, and page metadata must be accurate. Exact-ID scoring is used for the current run.

Successful comparisons report Recall@k, MRR, and binary nDCG@k for answerable, ambiguous, and overall eligible questions, with eligible and total denominators. nDCG assigns gain 1 to a ranked result that retrieves at least one new required evidence key; no graded relevance is inferred. Unanswerable and unsupported questions are excluded from answerable metrics and retained for manual inspection. The JSON report records `generated_at_utc`, dataset and freeze IDs, question-set SHA-256, review provenance, model and revision, selected device, encoding settings, BM25 settings, RRF settings, and package versions. BM25, dense, and RRF scores have different scales and must not be compared directly.

To reproduce the default comparison from the repository root in PowerShell:

```powershell
python scripts/compare_retrieval.py --top-k 5 --local-files-only
```

The pinned dense model must already be cached for `--local-files-only`. Omit that flag only when network access to the model host is available and downloading to the external model cache is acceptable. Supply `--output PATH` to write a machine-readable report; no report or query log is saved by default. The `sentence-transformers`, `numpy`, and `rank-bm25` packages are already listed in `requirements.txt`.

See [the ingestion README](../ingestion/README.md) for the chunk schema and citation contract. Learned reranking remains a future retrieval component. Record index settings and corpus freeze IDs with evaluation results so runs are reproducible.

## BM25, dense, and hybrid comparison

Run all three retrievers against the same question set and frozen corpus from the repository root:

```powershell
python scripts/compare_retrieval.py --top-k 5 --hybrid-rrf-c 60 --local-files-only
```

Omit `--local-files-only` for the first run if the pinned model is not cached and the machine can access Hugging Face. Model files are cached outside the repository by Sentence Transformers. The script accepts `--questions`, `--corpus`, `--freeze`, `--annotation-corpus`, `--annotation-freeze`, `--top-k`, `--bm25-k1`, `--bm25-b`, `--model-name`, `--model-revision`, `--batch-size`, `--max-seq-length`, `--device`, `--local-files-only`, and `--output`. The annotation corpus/freeze options identify the corpus version against which the question IDs were authored; they are used only when the selected corpus freeze differs. The dense model/revision defaults match the configuration above. `--output PATH` explicitly writes a JSON report; without it, no report or query log is saved.

All three retrievers receive identical query text and the same loaded chunk records. The script validates the selected corpus against its freeze and the question set against its annotation freeze. If the annotation and selected freeze IDs match, support is matched by exact chunk ID. If they differ, page-level mapping is allowed only when the selected freeze's `scope_change_from` directly names the annotation freeze. The script then loads the annotation corpus/freeze, verifies every supporting ID exists there, maps page-level supporting chunks to `(source_id, page)`, and verifies that each page exists in the selected corpus. A retrieved child chunk counts as retrieval of its annotated page; non-page support IDs must remain unchanged. Missing source pages or unresolvable IDs stop the run with an error. This mapping does not edit the evaluation set and deduplicates multiple annotations that point to the same source page.

Recall@k, MRR, and binary nDCG@k are computed for answerable and ambiguous questions with required support, plus their overall macro-average. Unanswerable and unsupported questions are excluded from those metrics; their passages remain available for manual inspection, with explicitly labeled `related_but_insufficient` IDs tracked where available. The validated set is independently reviewed; see the current run record below for its hash, timestamp, denominators, and metrics. BM25, dense, and RRF raw scores have different scales.

## Provisional BM25 evaluation

Run the draft question set from the repository root in PowerShell:

```powershell
python scripts/evaluate_retrieval.py --top-k 5
```

The script accepts `--questions PATH`, `--corpus PATH`, `--freeze PATH`, and `--review-record PATH` to select inputs. It verifies the question-set freeze and supporting chunk IDs, then checks the review record's dataset/freeze/question IDs and the Julia/Jansen review states before describing a set as independently reviewed. It prints a console report and does not write result files.

For answerable and ambiguous questions that have supporting chunk IDs, **Recall@k** is the fraction of unique required evidence IDs present in the top-k results. **MRR** is the reciprocal rank of the first required evidence ID; misses contribute zero. **nDCG@k** uses binary gain 1 for a ranked result that retrieves a new required key and an ideal ranking of up to `k` relevant keys. All three are macro-averaged across eligible questions; empty groups are `n/a`.

Unanswerable questions and questions without supporting IDs are excluded from answerable metrics. Their top-k results are printed with source, location, score, and passage previews for manual inspection. Review roles identify related-but-insufficient passages only for some cases; no role marks a result set as a sufficient answer. The latter judgment remains manual-only, and retrieval metrics do not measure abstention or answer safety.

## Source review of the evaluation questions

The current annotations are in `data/annotations/eval_set.json`. Julia's source review and Jansen's independent review of all 28 questions are recorded in `data/annotations/eval_set_review_record.json`. The validator checks that the dataset and record agree, each question retains Julia's `draft_reviewed` attribution, and each review entry reflects the pending or completed independent-review state. The validated dataset status is `independently_reviewed`; this does not make the small evaluation set a universal gold standard.

In the review record, `supporting_chunk_ids` are the required evidence IDs used by the current exact-ID evaluation. A passage marked `corroborating_or_context_only` adds context or repeats a fact but is not an independent sufficient alternative and is not counted as a hit. `related_but_insufficient` records a tempting passage inspected and rejected as support. The review did not introduce alternate IDs that should count as equivalent relevance; a future annotation with truly equivalent alternatives would need an explicit relevance-group schema and matching evaluator support before its metrics could count those alternatives.

The source review clarified that Q12 asks for both explicit conversion statements and is answerable as a report of the difference; Q17 remains ambiguous because the child's age is absent; Q20 is phrased to ask what the exclusion excerpt states with its policy-document caveat; and Q25 is answerable because the selected record explicitly says it does not establish outpatient payments or medicines. The current measured BM25 and three-way runs are recorded below and in `scripts/outputs/retrieval-comparison.json`.

Validate the annotations and full review record from the repository root in PowerShell:

```powershell
python scripts/validate_eval_set.py --review-record data/annotations/eval_set_review_record.json
```

## Hybrid retrieval with Reciprocal Rank Fusion

`hybrid.py` combines the existing BM25 and multilingual dense retrievers. It builds no separate index and does not change either baseline. The components use the same validated chunk records and are retained in memory for repeated searches.

```python
from insurag.retrieval.hybrid import HybridRetriever

retriever = HybridRetriever.from_files(local_files_only=True)
results = retriever.search("What is the waiting period for psychiatric treatment?", top_k=5)
```

The default RRF constant is `c=60`. For each component result at one-based rank `r`, the fused score adds `1 / (c + r)`. Fusion uses each component's top `top_k` candidates; a chunk returned by one component contributes only that component's term. Results sort by fused score descending, then best component rank ascending, then deterministic encounter order (BM25 results followed by dense-only candidates). Blank queries return no results. Each result retains the standard citation fields and exposes fused `score`/`rank`, plus `bm25_rank`, `bm25_score`, `dense_rank`, and `dense_score` when that component returned the chunk. The fused score is a ranking value, not a probability; it is not comparable to BM25 or cosine-similarity scores.

Run a hybrid query in PowerShell from the repository root:

```powershell
$env:PYTHONPATH = "src"
python -m insurag.retrieval.hybrid --top-k 5 --rrf-c 60 --local-files-only "What is the waiting period for psychiatric treatment?"
```

The CLI accepts `--corpus`, `--freeze`, `--model-name`, `--model-revision`, `--batch-size`, `--max-seq-length`, `--device`, and `--local-files-only` in addition to `--top-k` and `--rrf-c`. The default multilingual E5 model must be cached for local-only use; without it, allow access to the model host for initial download. Model files remain in the external Hugging Face cache.

### Three-way evaluation

`scripts/compare_retrieval.py` now evaluates BM25, dense, and hybrid retrieval against the same questions, selected chunk records, relevance mapping, and `top_k`:

```powershell
python scripts/compare_retrieval.py --top-k 5 --hybrid-rrf-c 60 --local-files-only
```

The command accepts the evaluation set and review record, corpus/freeze inputs, dense model/revision/device settings, and optional JSON output. `--hybrid-rrf-c` controls the RRF constant. The report gives Recall@k, MRR, and binary nDCG@k for eligible groups, per-question component results, and ranked passages for manual-only cases. Its settings record states the RRF method, `c`, candidate depth, and deterministic tie rule.

### Current validated settings and run record

| Setting | Configured default | Current run: 2026-12-10T11:11:02Z |
|---|---|---|
|---|---|---|
| Corpus freeze | `insurag-current-corpus-v2-2026-12-08` | `insurag-current-corpus-v2-2026-12-08` (606 chunks) |
| Dense model | `intfloat/multilingual-e5-small` @ `614241f622f53c4eeff9890bdc4f31cfecc418b3` | Same pinned model/revision; loaded from local cache with `--local-files-only` |
| Dense encoding | Batch size `32`; model-configured sequence length; E5 `query:` / `passage:` prefixes; L2-normalized embeddings; cosine similarity | Defaults used; device auto-selected (`--device` not supplied) |
| BM25 | `k1=1.5`, `b=0.75`; tokenizer described above | Defaults used |
| `top_k` / component candidate depth | `5` | `5` |
| RRF constant `c` | `60` | `60` |
| Fusion / tie-breaking | `sum(1 / (c + rank))`; fused score descending, best component rank ascending, then BM25-first deterministic encounter order | Same |
| Evaluation dataset | `insurag_eval_v1_partial_review` | Same; `independently_reviewed`; Julia source review and Jansen independent review validated; 28 questions (21 answerable, 1 ambiguous, 6 unanswerable) |
| Relevance | Exact chunk IDs for matching freeze; documented page-span mapping only for explicit lineage | Exact required chunk IDs |
| Question set | Dataset version plus SHA-256 | `209053aa038a239a83e0c27a748d41de512304a4a549a198b1bca3cf14cc83c8` |
| Device / packages | Runtime-selected device; package versions | `cpu`; rank-bm25 `0.2.2`, sentence-transformers `6.3.0`, numpy `2.5.5` |
| Output | `--output PATH` | `scripts/outputs/retrieval-comparison.json` |

#### Recorded metrics

| Retriever | Answerable (n=21) Recall / MRR / nDCG@5 | Ambiguous (n=1) Recall / MRR / nDCG@5 | Overall (n=22) Recall / MRR / nDCG@5 |
|---|---:|---:|---:|
| BM25 | `0.738` / `0.548` / `0.585` | `0.000` / `0.000` / `0.000` | `0.705` / `0.523` / `0.558` |
| Dense | `0.929` / `0.672` / `0.717` | `1.000` / `0.500` / `0.631` | `0.932` / `0.664` / `0.713` |
| Hybrid (RRF) | `0.762` / `0.640` / `0.650` | `1.000` / `0.250` / `0.431` | `0.773` / `0.623` / `0.640` |

The dense retriever has the highest aggregate scores in this run; this is a result on 22 eligible questions, with only one ambiguous case, and does not establish a general ranking advantage. The scored labels measure retrieval of required evidence IDs, not whether a generated answer is correct. The review record explicitly labels some related-but-insufficient passages (Q16, Q22, and Q28); none of the annotations labels a sufficient answer, so sufficiency remains manual-only and these metrics do not measure abstention or safety. Current answerable partial matches: Q11 BM25/Dense/Hybrid `0.5/0.5/0.5`; Q12 `0.5/1.0/0.5`; Q20 `0.5/0.5/0.5`. BM25 misses Q14, Q15, Q16, Q17, and Q21; dense has no complete miss among scored cases; hybrid misses Q15, Q16, and Q21. For explicit insufficient passages, BM25 and Dense retrieve at least one for Q22, Hybrid does not; all three retrieve the labeled Q28 family-discount passage; none retrieve Q16's labeled passage. These are evidence-retrieval observations, not answer-quality findings. The JSON retains full ranked passages for each question.

Unanswerable/insufficient-evidence diagnostic: the review record explicitly labels related-but-insufficient passages for Q16, Q22, and Q28; the comparison reports whether each appears in top-k by exact ID. Other questions without this role remain manual-only. No annotation role marks a retrieved set as a sufficient answer, so sufficiency judgment stays manual-only for all cases. A non-empty ranking is not counted as a success.

The source-page mapping is intentionally coarse. A retrieved chunk spanning multiple pages is credited for each page in its `page_start`–`page_end` range; for mapped support, every page in the annotated span must be represented in the selected corpus. This does not prove that each page's full relevant content is present in the retrieved chunk. Similar wording and neighboring pages are never used to infer relevance.
