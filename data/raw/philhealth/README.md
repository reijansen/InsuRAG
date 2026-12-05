# PhilHealth benefit sources

This folder contains public benefit-page snapshots and current benefit-related circulars collected on 2026-11-29. Source URLs and document titles are listed in `sources.json`.

- `benefits.html` is the static benefits page snapshot.
- `case_rates_search.html` is the search interface, not a downloadable full case-rate table. It searches by benefit or procedure description, ICD-10 code, or RVS code. Retrieve specific rates through that interface when a project question needs them.
- `case_rates.json` contains four targeted, source-linked inpatient case-rate records for hypertension and cesarean delivery scenarios. It does not provide a complete rate schedule or an outpatient mental-health package. Check per-record limitations; in particular, the online copy of the cited 2026 maternity circular has inconsistent date metadata.
- `circulars_2026.html` is the official 2026 circular index snapshot.
- `circulars_2026/` contains the benefit-related circular PDFs linked from that index. The contribution-payment validation circular was excluded because it does not describe health benefits.

Run `python scripts/process_philhealth_data.py` to create page-numbered text under `data/processed/philhealth/`. This is a secondary extraction of sources also represented in `data/processed/corpus/`; do not index both copies together. Recheck live pages before creating a later corpus version because packages and circulars can change.
