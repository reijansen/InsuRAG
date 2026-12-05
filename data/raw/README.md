# Raw source documents

This directory contains the current source corpus. Keep it within the documented project scope: four product primers, FAQ source metadata, selected Philippine legislation, and selected PhilHealth materials. The assistant should not rely on files that are not collected here or under `data/processed/`.

The four scoped product primers are in `products/`. FAQ categories and the refresh command are recorded in `faq_source.json`; run `python scripts/fetch_faqs.py` to extract the current FAQ data into `data/processed/faqs.json`.

Do not replace an older source silently. Keep versions distinguishable and document known superseding files. Check redistribution terms before committing source documents. Missing product documents are limitations to disclose, not required internal materials.
