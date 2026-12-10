# Retrieval evaluation

## What the comparison measures

`scripts/compare_retrieval.py` runs BM25, multilingual dense retrieval, and reciprocal-rank fusion over the same frozen corpus and reviewed question set. It reports macro Recall@k, MRR, and binary nDCG@k for answerable and ambiguous questions with required evidence labels. Unanswerable questions are excluded from those ranking metrics: finding a passage does not prove an answer exists or does not exist.

Relevance is binary. Current chunk IDs are matched exactly. Reviewed page-level IDs are mapped to current chunks through the validated legacy source/page locator; explicit freeze lineage uses source-page overlap. Each required evidence key has its own retrieval flag and rank in the report. A partially retrieved multi-evidence question is marked `incomplete_retrieval`; no required hit is `no_relevant_result`; all required evidence present but first found below rank one is `low_ranking`.

Review-record roles are reported separately. `required` passages are relevance labels; `corroborating_or_context_only` and `related_but_insufficient` passages are not treated as sufficient answers. The report identifies whether those inspected passages are retrieved but does not infer evidence sufficiency from retrieval alone.

## Reading the diagnostics

The machine report includes:

- Per-question required evidence ranks, missed evidence, and retrieval failure category.
- Review passage role matches, mapped to the current corpus only through exact IDs or validated legacy locations.
- Macro metrics grouped by answerability, annotation question type, required evidence count, source type, and relevance mapping method.
- Eligible-question denominators for each group and method. Groups with fewer than five questions carry `small_sample: true`; their metrics are descriptive and not generalizable.
- An unanswerable summary with no success rate or ranking metrics. Labeled context/insufficient passage retrieval is disclosed only as a diagnostic.

The aggregate groups use metadata present in the corpus. Missing source type metadata is shown as `unknown`; it is not inferred. The dimensions are descriptive and may be sparse or overlap in meaning. They are not causal analyses, confidence intervals, or significance tests.

JSON reports contain passage identifiers, titles, locations, and retrieval scores but omit full passage text. The console may show text previews (up to 240 characters) for unscored questions only. Keep generated reports as evaluation artifacts and do not treat their previews as evidence annotations.

## Reproduce the controlled comparison

First validate the reviewed dataset and its provenance:

```powershell
python scripts/validate_eval_set.py
```

Then run the comparison with pinned corpus, review set, top-k, model revision, and output path:

```powershell
python scripts/compare_retrieval.py `
  --questions data/annotations/eval_set.json `
  --review-record data/annotations/eval_set_review_record.json `
  --corpus data/processed/chunks/corpus_chunks.jsonl `
  --freeze data/corpus_freeze.json `
  --top-k 5 `
  --model-name intfloat/multilingual-e5-small `
  --model-revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 `
  --batch-size 32 `
  --output outputs/retrieval_evaluation_diagnostics.json `
  --local-files-only
```

The local-only option avoids an implicit Hugging Face download; remove it only when intentionally obtaining the pinned model. Omit `--device` to preserve automatic device selection. Record the generated report's settings and question-set hash with any comparison. Do not overwrite an earlier report when adding diagnostics; use a new output path.

## Current baseline and limits

The prior controlled report used the current freeze, top-k 5, the pinned `intfloat/multilingual-e5-small` revision, batch size 32, sequence length 512, automatic device selection (CPU selected), and the reviewed set hash recorded in `outputs/controlled_retrieval_comparison.json`. It scored 22 questions: 21 answerable and one ambiguous. Six unanswerable questions were excluded. The recorded macro results were:

| Method | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|
| BM25 | 0.7500 | 0.5621 | 0.5958 |
| Dense | 0.8636 | 0.6477 | 0.6795 |
| Hybrid | 0.7955 | 0.6265 | 0.6562 |

These are descriptive results for a small reviewed set, not general performance estimates. The labels identify required source passages, which may not be exhaustive alternative evidence. Retrieval metrics do not measure answer correctness, citation support, abstention accuracy, or whether a passage is sufficient. Compare future runs only when corpus freeze, question set/hash, relevance labels, top-k, and model/retrieval settings match. This diagnostics update does not change the retrieval algorithms or claim an improvement.

## Improving the evaluation set

Expand evaluation coverage through a separately reviewed, versioned question set. Include more examples across the existing question types and source types, single- and multi-source questions, partially answerable cases, conflicts, and genuinely unanswerable cases. Review both required evidence and acceptable alternatives, record explicit negative/insufficient evidence where applicable, and retain reviewer decisions and provenance. Do not edit the current reviewed set merely to improve metrics. Keep retrieval ranking experiments separate from annotation changes so each comparison has an interpretable baseline.
