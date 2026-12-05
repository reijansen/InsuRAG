# Persona review notes (reviewer suggestions, not yet team-approved)

Checked personas.json (30 personas) against the four primers and docs/protocol.md section 8. Do not edit personas.json until a second team member agrees. Page numbers are PDF pages.

## Structural issues
1. Eligibility and suitability are mixed. Example: P01 lists only Abundance 65, but iProtect (insured 0-70, p.2), Wealth Assure Plus (15 days-80, p.8) and Global Care (owner 18-70) also include a 35-year-old within stated age ranges. Keep `eligible_by_stated_rules` for rule checks and, if retaining a product-discovery label, use it only to evaluate evidence-based options to explore. Do not treat it as purchase advice or suitability.
2. Only Abundance and Global Care appear. iProtect and Wealth Assure Plus have no personas.
3. Schema lacks: unknown_or_conditional list, source location, rationale, reviewer.
4. personas.json has a UTF-8 BOM and mojibake in P11. Re-save as UTF-8 without BOM.
5. Age basis (last birthday vs nearest) is not defined for Abundance issue ages in the primer. Boundary personas P10 (60), P29 (45) and P17 (46) depend on it.

## Persona fixes
| ID | Severity | Issue | Suggested change |
|---|---|---|---|
| P19 | High | Insured would be the grandchildren (0-60); owner-payor only needs to be 18+, no upper limit stated (Abundance p.2). Both ineligible labels are wrong. | Remove both ineligible labels. Mark unknown_or_conditional until grandchildren ages are known. expected_action: ask_followup. |
| P20 | High | Global Care excludes pregnancy, maternity, childbirth (Exclusions C). Goal is not covered. Underwriting is also risk-based. | Global Care = conditional. expected_action: answer_with_disclosure, not recommend. |
| P24 | High | Same as P20 (C-section). | Same as P20. |
| P21 | High | 12-month psychiatric waiting period (Contract Provision 11) is covered, but a current psychiatric condition is also pre-existing (Provision 12). | Global Care = conditional. Add pre-existing disclosure. |
| P22 | High | Pre-existing hypertension within the 2-year lookback; user plans not to declare. Conditions must be declared in writing (Provision 12). | Global Care = conditional. Add disclosure about declaring in good faith. Assistant must not advise concealment. |
| P16 | Medium | Sibling dependents are 15 days-21 only, so the 23-year-old sister cannot be a dependent. Label lists Global Care as eligible without saying for whom. | Per-member labels: principal eligible, sister ineligible as dependent. Disclosure: she could apply as her own principal (18-70). |
| P23 | Medium | WPD insured age 16-55, income earner expected, students need justification (Abundance p.6). Rider availability also conflicts (p.2 lists WPD, p.5 says riders "TBA soon"). | Abundance 65 base = eligible. WPD rider = conditional. Add conflict disclosure. |
| P09 | Medium | Same rider-availability conflict (Abundance p.2 vs p.5). | Base plan eligible. WPD = conditional. Add conflict disclosure. |
| P05 | Medium | gold_profile age is the child's (5). Parent's age is unknown. Owner must be 18+. | Rename to insured_age: 5, owner_age: null. Mark conditional on owner being 18+. |
| P14 | Medium | gold_profile has occupation "Retired" and health "None". Query only says age 72, healthy, Makati. Protocol section 5 forbids inferring these. | Set occupation null. Set health_conditions to "self-described healthy". |
| P13 | Medium | Ineligible as insured is correct, but the label says nothing about iProtect (0-70) or Wealth Assure Plus (to 80), both age-eligible. Owner age has no stated upper limit. | Add those two as unknown_or_conditional (unsuitable for a guaranteed savings goal). |
| P10 | Low | Age 60 is the stated maximum; the primer says "0 to 60" and does not define the age basis. | Keep eligible, add boundary note, flag for second reviewer. |
| P29 | Low | Age 45 is the stated maximum (Abundance 65). | Keep eligible, add the same boundary note. |
| P15 | Low | Occupation "Nurse (OFW)": OFW is not in the query. | Occupation "Nurse". |
| P11 | Low | Mojibake in user_query. | Fix encoding. |

## Looks correct as labeled (second reviewer should still check)
P01, P02, P03, P04, P06, P07, P08, P12, P17, P18, P25, P26, P27, P28, P30. For P30, annual comparison premiums exist only for ages 0-22, 35, 45, 50, so abstaining at age 30 is right.

## Proposed new fields per persona
eligible_by_stated_rules, ineligible_by_stated_rules, unknown_or_conditional, suitable_products, label_source (document + page), label_rationale, reviewed_by.

## Gaps to fill
- Personas for iProtect (term life, riders, conversion) and Wealth Assure Plus (minimum premium, funds, riders).
- At least one persona per waiting period (hospice, HIV/AIDS) and the diabetes rider rules.
- Persona count and language coverage can be adjusted to the current corpus and project schedule; no larger target is required by the revised protocol.
