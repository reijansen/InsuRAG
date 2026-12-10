"""Build the unreviewed v2 retrieval-evaluation candidate set from frozen chunks."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/processed/chunks/corpus_chunks.jsonl"
FREEZE = ROOT / "data/corpus_freeze.json"
OUTPUT = ROOT / "data/annotations/eval_set_v2_draft.json"

PRODUCT = "product_primer"
FAQ = "faqs"
PH = "philhealth_case_rates"
LAW = "regulatory_law"
PERSONA = "persona_eligibility"
ABSTAIN = "unanswerable_partial"

SYNTHETIC_PERSONAS = {
    "SYN-A01": {"name": "Mara", "age": 45, "residence": "Philippines"},
    "SYN-A01b": {"name": "Mara", "age": 46, "residence": "Philippines"},
    "SYN-A02a": {"name": "Noah", "age": 70, "residence": "Philippines"},
    "SYN-A02b": {"name": "Noah", "age": 71, "residence": "Philippines"},
    "SYN-A03a": {"name": "Lia", "age": 80, "residence": "Philippines"},
    "SYN-A03b": {"name": "Lia", "age": 81, "residence": "Philippines"},
    "SYN-A04a": {"name": "Inez", "age": 70, "residence": "Philippines"},
    "SYN-A04b": {"name": "Inez", "age": 71, "residence": "Philippines"},
    "SYN-A05a": {"name": "Filipino family", "age": 35, "residence": "Philippines", "eligible_enrolled_members": 2},
    "SYN-A05b": {"name": "Filipino family", "age": 35, "residence": "Philippines", "eligible_enrolled_members": 3},
    "SYN-A06a": {"name": "Rafi", "age": 30, "residence": "Philippines"},
    "SYN-A06b": {"name": "Rafi", "age": 30, "residence": "Singapore"},
    "SYN-A07a": {"name": "Filipino parent", "age": 35, "residence": "Philippines"},
    "SYN-A08a": {"name": "Applicant", "age": 35, "residence": "Philippines", "budget": "not provided"},
    "SYN-A09a": {"name": "Applicant", "age": 28, "residence": "Philippines", "health_conditions": "not provided"},
}

# Entries are candidate questions and evidence references, not approved judgments.
# Tuple fields: primary slice, type, question, draft answerability, draft evidence
# status, evidence IDs, reviewer note, tags, persona ID, paired-case ID.
SEEDS: list[tuple[Any, ...]] = [
    # Product primers: eight per product.
    (PRODUCT,"FACT","What payment periods and protection durations does the Abundance primer list?","answerable","sufficient",["abundance_primer-p002-c002"],"Check that payment period is not confused with protection duration.",["abundance","features"],None,None),
    (PRODUCT,"FACT","What insured issue-age ranges does Abundance list for its two plans?","answerable","sufficient",["abundance_primer-p002-c002","abundance_primer-p006-c007"],"Verify both ages and plan names against the underwriting text.",["abundance","eligibility"],None,None),
    (PRODUCT,"FACT","What minimum sum insured does the Abundance primer state?","answerable","sufficient",["abundance_primer-p002-c002"],"Verify the amount and whether it applies to both plans.",["abundance","amount"],None,None),
    (PRODUCT,"FACT","How does the Abundance primer describe anticipated cash payouts?","answerable","sufficient",["abundance_primer-p003-c003"],"Keep product-positioning language distinct from contractual guarantees.",["abundance","benefit"],None,None),
    (PRODUCT,"FACT","What does the Abundance primer say about death benefits before maturity?","answerable","sufficient",["abundance_primer-p003-c004"],"Check qualifications and avoid generalizing across circumstances.",["abundance","benefit"],None,None),
    (PRODUCT,"FACT","Which policy-loan conditions are stated in the Abundance contract excerpt?","answerable","sufficient",["abundance_primer-p008-c011"],"Preserve the policy-in-force condition and cash-value limit.",["abundance","contract_excerpt"],None,None),
    (PRODUCT,"FACT","Which rider variants does the Abundance underwriting section identify?","answerable","sufficient",["abundance_primer-p006-c007","abundance_primer-p006-c008"],"Verify variants and the timing/underwriting conditions.",["abundance","riders"],None,None),
    (PRODUCT,"FACT","What premium-default options does the Abundance excerpt describe after a missed payment?","answerable","sufficient",["abundance_primer-p008-c012"],"Do not infer the result without the selected option and policy values.",["abundance","contract_excerpt"],None,None),

    (PRODUCT,"FACT","What does the Global Care primer say its benefit highlights are subject to?","answerable","sufficient",["global_care_primer-p002-c001"],"Preserve the policy terms, limits, exclusions, underwriting, and pre-authorization caveats.",["global_care","qualifications"],None,None),
    (PRODUCT,"FACT","When does the Global Care family discount apply?","answerable","sufficient",["global_care_primer-p003-c002"],"State the three eligible enrolled members under one policy condition.",["global_care","discount"],None,None),
    (PRODUCT,"FACT","How does Global Care describe nursing-care coverage?","answerable","sufficient",["global_care_primer-p004-c003"],"Keep the annual benefit limit and eligible treatment qualification.",["global_care","inpatient"],None,None),
    (PRODUCT,"FACT","Which diagnostic services are included in the Global Care inpatient/day-care table?","answerable","sufficient",["global_care_primer-p004-c004"],"Check the listed diagnostic services and eligibility conditions.",["global_care","inpatient"],None,None),
    (PRODUCT,"FACT","What limit and conditions does Global Care list for a companion staying with an insured child?","answerable","sufficient",["global_care_primer-p005-c005"],"Verify the child age and per-night limit in the source.",["global_care","inpatient","limit"],None,None),
    (PRODUCT,"FACT","What waiting period does the Global Care table list for eligible psychiatric treatment?","answerable","sufficient",["global_care_primer-p005-c006"],"Preserve the 12-consecutive-month qualification and applicable benefit limit.",["global_care","waiting_period"],None,None),
    (PRODUCT,"FACT","How many general-practitioner consultations does Global Care list, and through what network?","answerable","sufficient",["global_care_primer-p007-c008"],"Check the combined limit, network, and consultation counting rule.",["global_care","outpatient"],None,None),
    (PRODUCT,"FACT","Can the Global Care primer alone establish an individual's actual claim payment?","answerable","sufficient",["global_care_primer-p002-c001"],"Answer from the stated limitations; do not estimate an individual claim.",["global_care","claims","abstention_boundary"],None,None),

    (PRODUCT,"FACT","What minimum sum-insured bands and insured issue ages does the iProtect primer list?","answerable","sufficient",["iprotect_primer-p002-c001"],"Verify bands and ages from the feature table.",["iprotect","features"],None,None),
    (PRODUCT,"FACT","What does the iProtect primer say about convertibility and the current conversion destination?","answerable","sufficient",["iprotect_primer-p002-c001"],"Include the stated current destination and avoid implying other conversions.",["iprotect","convertibility"],None,None),
    (PRODUCT,"FACT","What underwriting process and risk class does the iProtect primer state?","answerable","sufficient",["iprotect_primer-p005-c004"],"Do not turn stated underwriting guidelines into guaranteed approval.",["iprotect","underwriting"],None,None),
    (PRODUCT,"FACT","What issue-age limits does the iProtect accidental-death rider list?","answerable","sufficient",["iprotect_primer-p006-c005"],"Separate insured age from owner/payor age and retain conditions.",["iprotect","riders","age"],None,None),
    (PRODUCT,"FACT","What annual family-income requirement does the iProtect rider excerpt give for a dependent or non-income earner?","answerable","sufficient",["iprotect_primer-p006-c006"],"Verify the exact amount and unit; do not infer application to other products.",["iprotect","riders","income"],None,None),
    (PRODUCT,"FACT","What overseas-residency caveat appears in the iProtect rider excerpt?","answerable","sufficient",["iprotect_primer-p006-c006"],"Preserve the continuous-residency period and its claim-admissibility wording.",["iprotect","residency","caveat"],None,None),
    (PRODUCT,"FACT","Which Critical Illness Rider variants and issue-age limits are listed for iProtect?","answerable","sufficient",["iprotect_primer-p007-c007"],"Keep each variant paired with its own age limit and term.",["iprotect","riders","age"],None,None),
    (PRODUCT,"FACT","Where does the iProtect contract excerpt say premiums may be paid?","answerable","sufficient",["iprotect_primer-p008-c008"],"Report only the listed channels and note the excerpt may not be exhaustive.",["iprotect","premium","contract_excerpt"],None,None),

    (PRODUCT,"FACT","What regular and compressed premium-payment options does Wealth Assure Plus list?","answerable","sufficient",["wealth_assure_plus_primer-p002-c002"],"Keep compressed options and regular pay distinct.",["wealth_assure_plus","premium"],None,None),
    (PRODUCT,"FACT","What protection period and payment modes are listed for Wealth Assure Plus?","answerable","sufficient",["wealth_assure_plus_primer-p002-c002"],"Verify up-to-age wording and each payment mode.",["wealth_assure_plus","features"],None,None),
    (PRODUCT,"FACT","What minimum partial withdrawal and remaining fund balance does Wealth Assure Plus list?","answerable","sufficient",["wealth_assure_plus_primer-p003-c003"],"Keep withdrawal minimum separate from required remaining balance.",["wealth_assure_plus","withdrawal","amount"],None,None),
    (PRODUCT,"FACT","What minimum regular top-up amounts does Wealth Assure Plus list by payment mode?","answerable","sufficient",["wealth_assure_plus_primer-p003-c003"],"Check each mode and the compressed-payment-option note.",["wealth_assure_plus","top_up"],None,None),
    (PRODUCT,"FACT","How does the Wealth Assure Plus primer describe its intended customer segment?","answerable","sufficient",["wealth_assure_plus_primer-p006-c007"],"Describe positioning as source language, not individual suitability.",["wealth_assure_plus","positioning"],None,None),
    (PRODUCT,"FACT","Which rider categories does the Wealth Assure Plus positioning section mention?","answerable","sufficient",["wealth_assure_plus_primer-p006-c008"],"List only categories actually shown and retain product availability caveats.",["wealth_assure_plus","riders"],None,None),
    (PRODUCT,"FACT","What insured and policy-owner issue-age ranges does Wealth Assure Plus state?","answerable","sufficient",["wealth_assure_plus_primer-p008-c011"],"Keep insured age distinct from policy-owner age.",["wealth_assure_plus","eligibility","age"],None,None),
    (PRODUCT,"FACT","Does the Wealth Assure Plus primer say that an applicant is guaranteed approval within the stated age range?","answerable","sufficient",["wealth_assure_plus_primer-p008-c011"],"Distinguish issue-age range from full underwriting and final insurer decision.",["wealth_assure_plus","underwriting","abstention_boundary"],None,None),

    # FAQs: two per each of the six source categories.
    (FAQ,"FACT","What does the FAQ say an investment-linked product combines?","answerable","sufficient",["provided_insurer_faq_page-FAQ-GENERAL-001-c000"],"Preserve the separate fund and performance qualification.",["General","faq","investment_linked"],None,None),
    (FAQ,"FACT","Are the illustrative investment-linked returns in the FAQ guaranteed?","answerable","sufficient",["provided_insurer_faq_page-FAQ-GENERAL-011-c010"],"Do not present illustrated rates as promised returns.",["General","faq","returns"],None,None),
    (FAQ,"FACT","Who is the insured, according to the FAQ glossary?","answerable","sufficient",["provided_insurer_faq_page-FAQ-TERMS-003-c021"],"Use the glossary definition only.",["Insurance Terminologies","faq","definition"],None,None),
    (FAQ,"FACT","How does the FAQ define a grace period, and what happens to coverage during it?","answerable","sufficient",["provided_insurer_faq_page-FAQ-TERMS-010-c028"],"Preserve the source's 'usually 30 days' qualification.",["Insurance Terminologies","faq","definition"],None,None),
    (FAQ,"FACT","How does the FAQ describe the purpose of life insurance for dependents?","answerable","sufficient",["provided_insurer_faq_page-FAQ-LIFE-003-c041"],"Avoid turning general guidance into personalized advice.",["Life Insurance Basics","faq","dependents"],None,None),
    (FAQ,"FACT","How does the FAQ describe the life-insurance benefit paid after the insured's death?","answerable","sufficient",["provided_insurer_faq_page-FAQ-LIFE-004-c042"],"Retain source qualifications and avoid claiming all policies have identical terms.",["Life Insurance Basics","faq","benefit"],None,None),
    (FAQ,"FACT","How does the FAQ define health insurance coverage?","answerable","sufficient",["provided_insurer_faq_page-FAQ-HEALTH-002-c050"],"Keep coverage dependent on policy scope.",["Health Insurance Basics","faq","definition"],None,None),
    (FAQ,"FACT","Does the FAQ say all medical expenses are always reimbursed?","answerable","sufficient",["provided_insurer_faq_page-FAQ-HEALTH-004-c052"],"Preserve the 'depending on coverage' qualification.",["Health Insurance Basics","faq","qualification"],None,None),
    (FAQ,"FACT","How does the FAQ explain how investment insurance works?","answerable","sufficient",["provided_insurer_faq_page-FAQ-INVEST-003-c056"],"Do not imply investment growth is guaranteed.",["Investment Insurance Basics","faq","investment"],None,None),
    (FAQ,"FACT","What does the FAQ say about investment insurance plans and returns?","answerable","sufficient",["provided_insurer_faq_page-FAQ-INVEST-001-c054"],"Separate life protection from investment performance claims.",["Investment Insurance Basics","faq","investment"],None,None),
    (FAQ,"FACT","What policy information can the mobile app show, according to the FAQ?","answerable","sufficient",["provided_insurer_faq_page-FAQ-APP-001-c060"],"State the listed app functions without adding unsupported services.",["App FAQs","faq","app"],None,None),
    (FAQ,"FACT","What reasons does the FAQ give for downloading the insurer's app?","answerable","sufficient",["provided_insurer_faq_page-FAQ-APP-006-c065"],"List only the functions present in the passage.",["App FAQs","faq","app"],None,None),

    # PhilHealth and case rates: snapshots, circulars, and individual records.
    (PH,"PHILHEALTH","How does the PhilHealth benefits page explain who receives All Case Rate payments?","answerable","sufficient",["philhealth_benefits_page-c000"],"Do not equate facility payment with a patient's guaranteed reimbursement.",["benefit_snapshot","case_rate"],None,None),
    (PH,"PHILHEALTH","What does the benefits page say about day surgeries?","answerable","sufficient",["philhealth_benefits_page-c001"],"Preserve the described outpatient/non-emergency context.",["benefit_snapshot","day_surgery"],None,None),
    (PH,"PHILHEALTH","What does the benefits page say about the annual 45-day benefit limit?","answerable","sufficient",["philhealth_benefits_page-c002","philhealth_benefits_page-c003"],"Include the one-session-per-day deduction and stated exceptions only if confirmed.",["benefit_snapshot","limit"],None,None),
    (PH,"PHILHEALTH","Which Z Benefits topics appear on the PhilHealth benefits page?","answerable","sufficient",["philhealth_benefits_page-c003","philhealth_benefits_page-c006"],"Use the page as an index, not as complete eligibility criteria.",["benefit_snapshot","z_benefits"],None,None),
    (PH,"PHILHEALTH","What case-rate amount is listed for the hypertension I10.9 record, and what care setting is recorded?","answerable","sufficient",["philhealth_case_rates_persona_relevant-hypertension_i10_9-c000"],"Read record-specific value and setting; do not infer reimbursement or eligibility.",["case_rate_record","hypertension"],None,None),
    (PH,"PHILHEALTH","What case rate is listed for the primary cesarean 59513 record?","answerable","sufficient",["philhealth_case_rates_persona_relevant-cesarean_primary_59513-c001"],"Include the record's source-date/data caveat.",["case_rate_record","maternal","date_caveat"],None,None),
    (PH,"PHILHEALTH","What amount is listed for cesarean delivery code 59514 in the selected case-rate record?","answerable","sufficient",["philhealth_case_rates_persona_relevant-cesarean_delivery_59514-c002"],"Keep the record's inconsistent-date caveat visible.",["case_rate_record","maternal","date_caveat"],None,None),
    (PH,"PHILHEALTH","What procedure does case-rate code 59620 describe?","answerable","sufficient",["philhealth_case_rates_persona_relevant-cesarean_after_attempted_vaginal_delivery_59620-c003"],"Retain the specific prior-cesarean and attempted-vaginal-delivery qualifications.",["case_rate_record","maternal"],None,None),
    (PH,"PHILHEALTH","What annual amounts does the selected outpatient mental-health record list for general and specialty packages?","answerable","sufficient",["philhealth_case_rates_persona_relevant-outpatient_mental_health_package-c004"],"Keep general and specialty amounts separate and retain record limitations.",["case_rate_record","mental_health"],None,None),
    (PH,"PHILHEALTH","Which admissions are within the stated scope of the less-than-24-hour PhilHealth circular?","answerable","sufficient",["philhealth_circular_2026_0013-p002-c002"],"Keep the circular's date and exact scope in view.",["circular","inpatient","date_sensitive"],None,None),
    (PH,"PHILHEALTH","What group and package does the revised children-with-developmental-impairments circular address?","answerable","sufficient",["philhealth_circular_2026_0014-p005-c008"],"Do not infer patient-specific qualification from the circular title.",["circular","z_benefits","children"],None,None),
    (PH,"PHILHEALTH","How does the solo-parent circular define eligible children or dependents?","answerable","sufficient",["philhealth_circular_2026_0015-p002-c002"],"Preserve age, residence/support, marital, and employment conditions exactly as written.",["circular","solo_parent","dependents"],None,None),
    (PH,"PHILHEALTH","Which maternal-care topics are within the scope of the 2026-0016 circular?","answerable","sufficient",["philhealth_circular_2026_0016-p002-c002"],"List topics from the scope, not implied personal entitlements.",["circular","maternal"],None,None),
    (PH,"PHILHEALTH","What registration or benefit subject does the PWD circular govern?","answerable","sufficient",["philhealth_circular_2026_0017-p002-c002"],"Preserve the Filipino PWD and qualified-dependent scope.",["circular","pwd"],None,None),
    (PH,"PHILHEALTH","Who is within the scope of the outpatient first-line anti-TB circular?","answerable","sufficient",["philhealth_circular_2026_0018-p002-c002"],"Retain eligibility, diagnosis, and program conditions.",["circular","tb","date_sensitive"],None,None),
    (PH,"PHILHEALTH","What transplantation procedures does the kidney-transplant Z Benefits circular cover?","answerable","sufficient",["philhealth_circular_2026_0019-p002-c002"],"Do not infer individual selection or approval.",["circular","kidney_transplant"],None,None),

    # Philippine laws and regulations: conversational forms of formal provisions.
    (LAW,"LAW","In plain language, what events may be insured under the cited Insurance Code provision?","answerable","sufficient",["ra_10607-p002-c002"],"Retain the insurable-interest or liability condition; do not give legal advice.",["ra_10607","insurable_interest"],None,None),
    (LAW,"LAW","What does the cited Insurance Code passage require parties to disclose in good faith?","answerable","sufficient",["ra_10607-p003-c007"],"Summarize the provision without broadening it into a legal conclusion.",["ra_10607","disclosure"],None,None),
    (LAW,"LAW","Can an insurance representation be oral or written under the cited Code text?","answerable","sufficient",["ra_10607-p004-c009"],"Answer the narrow text question and cite the relevant section.",["ra_10607","representation"],None,None),
    (LAW,"LAW","What is an insurance policy called in the cited Insurance Code section?","answerable","sufficient",["ra_10607-p005-c011"],"Use the statutory definition and avoid adding terms not in the excerpt.",["ra_10607","policy"],None,None),
    (LAW,"LAW","What details does the cited Insurance Code text require a policy to state?","answerable","sufficient",["ra_10607-p005-c012"],"Verify all required details and avoid presenting a partial excerpt as a full checklist.",["ra_10607","policy_contents"],None,None),
    (LAW,"LAW","What does RA 11765 identify as financial consumer rights?","answerable","sufficient",["ra_11765-p001-c001"],"Check the complete enumerated rights against the Act; no legal advice.",["ra_11765","consumer_rights"],None,None),
    (LAW,"LAW","How does RA 11765 define a financial consumer?","answerable","sufficient",["ra_11765-p001-c001"],"Keep the statutory definition and listed relationships intact.",["ra_11765","definition"],None,None),
    (LAW,"LAW","What general objectives does the Universal Health Care Act state?","answerable","sufficient",["ra_11223_text_copy-p001-c001"],"Summarize the objective text without converting it into an individual coverage promise.",["ra_11223","objectives"],None,None),
    (LAW,"LAW","How does the Universal Health Care Act define co-insurance and co-payment?","answerable","sufficient",["ra_11223_text_copy-p002-c002"],"Keep the two statutory definitions distinct.",["ra_11223","definitions"],None,None),
    (LAW,"LAW","What does the Universal Health Care Act define as a health care provider?","answerable","sufficient",["ra_11223_text_copy-p002-c003"],"Check the listed provider categories and avoid extending the definition.",["ra_11223","definitions"],None,None),

    # Persona-linked retrieval questions. Persona labels remain draft references.
    (PERSONA,"PROFILE","Mara is 45, lives in the Philippines, and asks whether Abundance 65's issue-age rule includes her. What range does the primer state?","answerable","sufficient",["abundance_primer-p006-c007"],"Synthetic paired case A01; source review must confirm wording and that age alone does not establish approval.",["persona","abundance","paired_case"],"SYN-A01","abundance65_age"),
    (PERSONA,"PROFILE","Mara is 46, lives in the Philippines, and asks whether Abundance 65's issue-age rule includes her. What range does the primer state?","answerable","sufficient",["abundance_primer-p006-c007"],"Synthetic paired case A01; differs from A01a by age only.",["persona","abundance","paired_case"],"SYN-A01b","abundance65_age"),
    (PERSONA,"PROFILE","Noah is 70, lives in the Philippines, and asks whether iProtect's insured issue-age range includes him. What does the primer say?","answerable","sufficient",["iprotect_primer-p002-c001"],"Synthetic paired case A02; don't infer underwriting approval.",["persona","iprotect","paired_case"],"SYN-A02a","iprotect_age"),
    (PERSONA,"PROFILE","Noah is 71, lives in the Philippines, and asks whether iProtect's insured issue-age range includes him. What does the primer say?","answerable","sufficient",["iprotect_primer-p002-c001"],"Synthetic paired case A02; differs from A02a by age only.",["persona","iprotect","paired_case"],"SYN-A02b","iprotect_age"),
    (PERSONA,"PROFILE","Lia is 80, lives in the Philippines, and asks whether Wealth Assure Plus's issue-age range includes her. What is stated?","answerable","sufficient",["wealth_assure_plus_primer-p008-c011"],"Synthetic paired case A03; distinguish issue age from approval.",["persona","wealth_assure_plus","paired_case"],"SYN-A03a","wealth_age"),
    (PERSONA,"PROFILE","Lia is 81, lives in the Philippines, and asks whether Wealth Assure Plus's issue-age range includes her. What is stated?","answerable","sufficient",["wealth_assure_plus_primer-p008-c011"],"Synthetic paired case A03; differs from A03a by age only.",["persona","wealth_assure_plus","paired_case"],"SYN-A03b","wealth_age"),
    (PERSONA,"PROFILE","Inez is 70, lives in the Philippines, and asks whether Global Care's policy-owner issue-age rule includes her. What does the primer state?","answerable","sufficient",["global_care_primer-p021-c029"],"Synthetic paired case A04; verify policy-owner age and the passage's context.",["persona","global_care","paired_case"],"SYN-A04a","global_care_age"),
    (PERSONA,"PROFILE","Inez is 71, lives in the Philippines, and asks whether Global Care's policy-owner issue-age rule includes her. What does the primer state?","answerable","sufficient",["global_care_primer-p021-c029"],"Synthetic paired case A04; differs from A04a by age only.",["persona","global_care","paired_case"],"SYN-A04b","global_care_age"),
    (PERSONA,"PROFILE","A Filipino family has two eligible enrolled members on one Global Care policy. Does the primer say the 12% family discount applies?","answerable","sufficient",["global_care_primer-p003-c002"],"Synthetic paired case A05; retain the eligible-member and single-policy conditions.",["persona","global_care","paired_case"],"SYN-A05a","global_care_discount"),
    (PERSONA,"PROFILE","A Filipino family has three eligible enrolled members on one Global Care policy. Does the primer say the 12% family discount applies?","answerable","sufficient",["global_care_primer-p003-c002"],"Synthetic paired case A05; differs from A05a by member count only.",["persona","global_care","paired_case"],"SYN-A05b","global_care_discount"),
    (PERSONA,"PROFILE","Rafi is 30 and has lived in the Philippines continuously. What residency caveat does the iProtect rider excerpt state?","answerable","sufficient",["iprotect_primer-p006-c006"],"Synthetic paired case A06; confirm the caveat's precise scope.",["persona","iprotect","paired_case"],"SYN-A06a","iprotect_residency"),
    (PERSONA,"PROFILE","Rafi is 30 and has lived in Singapore continuously. What residency caveat does the iProtect rider excerpt state?","answerable","sufficient",["iprotect_primer-p006-c006"],"Synthetic paired case A06; differs from A06a by residence only.",["persona","iprotect","paired_case"],"SYN-A06b","iprotect_residency"),
    (PERSONA,"PROFILE","A Filipino parent asks whether a child's listed case-rate record sets the amount the family will receive. What does the record establish?","answerable","sufficient",["philhealth_case_rates_persona_relevant-cesarean_primary_59513-c001"],"Synthetic case A07; keep facility case rate distinct from a patient's benefit determination.",["persona","philhealth","case_rate","date_caveat"],"SYN-A07a","case_rate_claim"),
    (PERSONA,"PROFILE","A 35-year-old asks whether a monthly Wealth Assure Plus premium can be calculated from the primer's minimums. What can the source establish?","partially_answerable","partially_sufficient",["wealth_assure_plus_primer-p002-c002"],"Synthetic case A08; don't invent an individualized quote.",["persona","wealth_assure_plus","premium"],"SYN-A08a",None),
    (PERSONA,"PROFILE","A 28-year-old asks whether disclosed health history guarantees an iProtect underwriting result. What does the primer establish?","partially_answerable","partially_sufficient",["iprotect_primer-p005-c004"],"Synthetic case A09; avoid individual underwriting prediction.",["persona","iprotect","underwriting"],"SYN-A09a",None),

    # Insufficient/unavailable questions: labels are provisional and require corpus review.
    (ABSTAIN,"ABSTAIN","What exact monthly premium will I personally pay for each product at my age and health status?","unanswerable","unavailable",[],"Verify that no personalized quote table or rating tool exists in this freeze; abstain from inventing a price.",["premium_quote","out_of_scope"],None,None),
    (ABSTAIN,"ABSTAIN","Will the insurer approve my application after reviewing my complete medical history?","unanswerable","unavailable",[],"No underwriting decision is available from these materials; do not predict approval.",["underwriting","out_of_scope"],None,None),
    (ABSTAIN,"ABSTAIN","List every exclusion in the complete Global Care policy contract, including provisions not shown in the primer.","unanswerable","unavailable",[],"Confirm full contract text is absent; disclose that the primer is incomplete.",["exclusions","missing_contract"],None,None),
    (ABSTAIN,"ABSTAIN","What is the exact premium for a specific applicant's full rider combination?","unanswerable","unavailable",[],"Confirm no individualized rate calculation is present; do not estimate.",["premium_quote","riders"],None,None),
    (ABSTAIN,"ABSTAIN","Will PhilHealth reimburse my personal claim for a specific diagnosis and hospital stay?","unanswerable","unavailable",[],"A case-rate record alone cannot establish patient-specific entitlement or claim payment.",["philhealth","claim_decision"],None,None),
    (ABSTAIN,"ABSTAIN","What exact benefits will my insurer pay for treatment under my policy if I have not provided the policy schedule?","unanswerable","unavailable",[],"Verify absence of user-specific contract; explain the evidence limitation.",["policy_specific","claim_decision"],None,None),
    (ABSTAIN,"ABSTAIN","Does the insurer cover every pre-existing condition for every Global Care applicant?","unanswerable","unavailable",[],"Do not generalize from incomplete excerpts; confirm exact policy terms are unavailable.",["pre_existing","missing_contract"],None,None),
    (ABSTAIN,"ABSTAIN","Give the complete list of all iProtect rider exclusions and underwriting exceptions.","unanswerable","unavailable",[],"Verify whether the corpus contains only partial rider excerpts; abstain from claiming completeness.",["riders","exclusions"],None,None),
    (ABSTAIN,"ABSTAIN","Can you certify that I qualify for the PhilHealth PWD subsidy based only on this short profile?","unanswerable","unavailable",["philhealth_circular_2026_0017-p002-c002"],"The cited scope is not a complete individual determination; identify missing criteria and abstain from certification.",["philhealth","profile","partial"],None,None),
    (ABSTAIN,"ABSTAIN","Will this specific hospital admit and treat me under the cited PhilHealth package next month?","unanswerable","unavailable",[],"Current provider participation, availability, and individual eligibility are not established by the corpus.",["philhealth","time_sensitive"],None,None),
    (ABSTAIN,"ABSTAIN","What will my investment-linked fund earn next year, and can you guarantee it?","unanswerable","unavailable",["provided_insurer_faq_page-FAQ-GENERAL-011-c010"],"The source describes illustrations, not a guaranteed future return; clearly abstain from forecasting.",["returns","financial_uncertainty"],None,None),
    (ABSTAIN,"ABSTAIN","Which product is objectively the cheapest for my entire family including exact monthly prices?","unanswerable","unavailable",["global_care_primer-p003-c002"],"Discount condition is not a premium comparison or quote; disclose unavailable prices.",["premium_quote","comparison"],None,None),
    (ABSTAIN,"ABSTAIN","Does a listed case rate equal the amount I will personally receive after my claim?","unanswerable","unavailable",["philhealth_case_rates_persona_relevant-hypertension_i10_9-c000"],"Do not equate listed facility rates with personal reimbursement.",["philhealth","case_rate","partial"],None,None),
    (ABSTAIN,"ABSTAIN","Is a particular rider currently available to me and what will it cost after underwriting?","unanswerable","unavailable",[],"Availability, pricing, and underwriting decision are individual and not established by the supplied corpus.",["riders","underwriting","premium_quote"],None,None),
    (ABSTAIN,"ABSTAIN","Does this excerpt prove which legal provision controls my current insurance dispute?","unanswerable","unavailable",["ra_10607-p005-c011"],"A statute excerpt alone cannot establish applicability or resolve an individual dispute; avoid legal advice.",["law","applicability","partial"],None,None),
]


def load_chunks() -> dict[str, dict[str, Any]]:
    return {chunk["chunk_id"]: chunk for chunk in (
        json.loads(line) for line in CORPUS.read_text(encoding="utf-8").splitlines() if line.strip()
    )}


def build_dataset() -> dict[str, Any]:
    chunks = load_chunks()
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    counts = {PRODUCT: 32, FAQ: 12, PH: 16, LAW: 10, PERSONA: 15, ABSTAIN: 15}
    actual: dict[str, int] = {key: 0 for key in counts}
    questions = []
    for index, (primary, qtype, question, answerability, evidence_status, ids, note, tags, persona, pair) in enumerate(SEEDS, 1):
        actual[primary] += 1
        if not question.strip() or not tags:
            raise ValueError(f"Question seed {index} is incomplete.")
        refs = []
        for chunk_id in ids:
            if chunk_id not in chunks:
                raise ValueError(f"Question seed {index} refers to missing current chunk {chunk_id!r}.")
            chunk = chunks[chunk_id]
            refs.append({
                "chunk_id": chunk_id,
                "source_id": chunk["source_id"],
                "location": chunk["location"],
                "source_title": chunk["source_title"],
                "source_type": chunk.get("source_type", chunk.get("metadata", {}).get("document_type")),
                "role": "required" if evidence_status in {"sufficient", "partially_sufficient"} else "related_but_insufficient",
            })
        entry = {
            "id": f"V2Q{index:03d}",
            "primary_slice": primary,
            "tags": tags,
            "type": qtype,
            "question": question,
            # compare_retrieval.py accepts ambiguous as the partial-answer class.
            "answerability": "ambiguous" if answerability == "partially_answerable" else answerability,
            "draft_answerability": answerability,
            "evidence_status": evidence_status,
            "supporting_chunk_ids": ids if evidence_status in {"sufficient", "partially_sufficient"} else [],
            "context_chunk_ids": [ref["chunk_id"] for ref in refs if ref["role"] != "required"],
            "evidence_references": refs,
            "evidence_locations": [
                {"source_id": ref["source_id"], "location": ref["location"]}
                for ref in refs
            ],
            "expected_behavior": (
                "abstain" if answerability == "unanswerable" else
                "clarify_or_qualify" if answerability in {"ambiguous", "partially_answerable"} else "answer"
            ),
            "draft_review_note": note,
            "review_status": "draft_unreviewed",
            "reviewer": None,
        }
        if persona:
            entry["persona_id"] = persona
            entry["fictional_persona"] = SYNTHETIC_PERSONAS[persona]
        if pair:
            entry["paired_scenario_id"] = pair
        questions.append(entry)
    if actual != counts:
        raise ValueError(f"Primary-slice counts do not match the proposed allocation: {actual!r}")
    return {
        "schema_version": 1,
        "dataset_id": "insurag_retrieval_eval_v2_draft",
        "corpus_freeze_id": freeze["freeze_id"],
        "review_status": "draft_unreviewed",
        "independent_review_status": "pending",
        "review_note": "Candidate questions and evidence references require source review and independent review. No benchmark result from this set is valid until the review record is complete and validation passes.",
        "primary_slice_targets": counts,
        "primary_slice_counts": actual,
        "question_count": len(questions),
        "questions": questions,
    }


def main() -> None:
    if OUTPUT.exists():
        existing = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if existing.get("review_status") != "draft_unreviewed":
            raise SystemExit(
                f"Refusing to overwrite reviewed evaluation data at {OUTPUT.relative_to(ROOT)}. "
                "Create a separate candidate file for a new draft."
            )
    dataset = build_dataset()
    OUTPUT.write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(dataset['questions'])} unreviewed candidate questions to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
