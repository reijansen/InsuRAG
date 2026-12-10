from dotenv import load_dotenv

load_dotenv()

from insurag.generation.answer import Passage, generate_answer
from insurag.profile.model import Profile
from insurag.profile.screening import format_screening_notes, screen_all

DEATH = Passage(chunk_id="iprotect_primer-p002-c001", source_id="iprotect_primer",
                source_title="iProtect Primer", location="p.2",
                text="Death Benefit: 200% of Sum Insured")
UW_TABLE = Passage(chunk_id="iprotect_primer-p004-c003", source_id="iprotect_primer",
                   source_title="iProtect Primer", location="p.4",
                   text="Automatically renewable: No underwriting required. Continuous protection.")
UW_GUIDE = Passage(chunk_id="iprotect_primer-p005-c004", source_id="iprotect_primer",
                   source_title="iProtect Primer", location="p.5",
                   text="UNDERWRITING GUIDELINES: Risk Class: Standard up to Class C. Underwriting Process: Full Underwriting.")
ABUNDANCE = Passage(chunk_id="abundance_primer-p002-c001", source_id="abundance_primer",
                    source_title="Abundance Primer", location="p.2",
                    text="Issue Age: 20 years cover: Insured 0 to 60 years old. Until age 65 cover: Insured 0 to 45 years old. Owner-Payor 18 years old and above.")

CASES = {
    "1 direct answer": ("What death benefit does iProtect pay?", [DEATH], None),
    "2 profile question": ("I am 50. Which Abundance plan fits my age?", [ABUNDANCE],
                           format_screening_notes(screen_all(Profile(age=50)))),
    "3 conflict": ("Does iProtect require underwriting?", [UW_TABLE, UW_GUIDE], None),
    "4 abstention": ("How much is iProtect for a 45-year-old man with a 3M sum insured?", [], None),
}

for name, (q, passages, notes) in CASES.items():
    a = generate_answer(q, passages, screening_notes=notes)
    print(f"\n=== {name} ===\nQ: {q}\nabstained={a.abstained} cited={a.cited_tags}\n{a.text}")
