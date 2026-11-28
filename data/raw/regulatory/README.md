# Regulatory and public-program sources

These files provide general legal or public-benefit context. They do not establish the terms, eligibility, exclusions, or premiums of a particular private product; use the current product contract and benefit schedule for those claims.

## Assessment

| File | Role in this project | Indexing guidance |
|---|---|---|
| `ra_10607_insurance_code_amendment.pdf` | General insurance-law context for the life and health products. It is an amendment to the Insurance Code, not a product contract or a complete current-law consolidation. | Include as legal context; check for later relevant amendments before answering current-law questions. |
| `ra_11765_financial_consumer_protection_act.pdf` | General financial-consumer protection context. | Pair with the Insurance Commission implementing rules and amendments before answering detailed compliance questions. |
| `ra_11223_uhc_act.pdf` | Public health coverage framework. | Preferred text-based copy of the Act; pair with current PhilHealth benefit-package sources for benefit-specific answers. |
| `ra_11223_uhc_act_alternate.pdf` | Alternate PDF of the same Act. Text extraction is similar to the preferred copy, but the files are not byte-identical and the alternate has noisier extraction. | Keep for provenance; exclude from the index to avoid duplicate retrieval unless review shows unique content. |
| `ra_9829_pre_need_code_implementing_rules.pdf` | Rules for pre-need plans. | Conditional: include only if a scoped product is confirmed to be a pre-need plan. Do not apply it to an insurance product based on an education or savings goal alone. |

The first-page extraction from several Act PDFs includes a date-like prefix, and the Pre-Need rules PDF begins with website navigation text. Remove these extraction artifacts during preprocessing while retaining the actual legal text and document identity.

## Missing companion sources

- Insurance Commission implementing rules for the Financial Products and Services Consumer Protection Act, including later amendments.
- Current PhilHealth benefit-package and coverage pages relevant to the comparison questions.
- Current, complete policy wording and benefit schedules for the four scoped products.

See `regulatory_sources.json` for source records and indexing flags.
