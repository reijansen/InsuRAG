# PhilHealth benefit sources

This folder contains public benefit-page snapshots and current benefit-related circulars collected on 2026-11-29. Source URLs and document titles are listed in `sources.json`.

- `benefits.html` is the static benefits page snapshot.
- `case_rates_search.html` is the search interface, not a downloadable full case-rate table. It searches by benefit or procedure description, ICD-10 code, or RVS code. Retrieve specific rates through that interface when a project question needs them.
- `case_rates.json` contains targeted, source-linked case-rate records for hypertension and cesarean delivery scenarios represented in the current persona set. It also records the outpatient mental health package separately because that is not an inpatient case rate. Check the per-record limitations; in particular, the online copy of the cited 2026 maternity circular has inconsistent date metadata.
- `circulars_2026.html` is the official 2026 circular index snapshot.
- `circulars_2026/` contains the benefit-related circular PDFs linked from that index. The contribution-payment validation circular was excluded because it does not describe health benefits.

Run `python scripts/process_philhealth_data.py` to create page-numbered text under `data/processed/philhealth/`. Recheck the live pages before a new evaluation run because package rates and circulars can change.
