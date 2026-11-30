"""Tiny clinical lexicon for the rule-based extractor (stand-in for an LLM / scispaCy extractor).
concept -> (type, topic tags). Tags drive the synthetic 'relevant to the current encounter' labels."""

LEXICON = {
    # problems
    "atrial fibrillation": ("PROBLEM", {"anticoag", "cardiac"}),
    "pulmonary embolism": ("PROBLEM", {"anticoag", "dyspnea"}),
    "heart failure": ("PROBLEM", {"cardiac", "dyspnea"}),
    "chronic kidney disease": ("PROBLEM", {"renal"}),
    "type 2 diabetes": ("PROBLEM", {"renal", "metabolic"}),
    "pneumonia": ("PROBLEM", {"dyspnea"}),
    "gi bleed": ("PROBLEM", {"anticoag"}),
    "copd": ("PROBLEM", {"dyspnea"}),
    # treatments
    "apixaban": ("TREATMENT", {"anticoag"}),
    "metformin": ("TREATMENT", {"renal", "metabolic"}),
    "furosemide": ("TREATMENT", {"cardiac", "dyspnea"}),
    "lisinopril": ("TREATMENT", {"cardiac", "renal"}),
    "prednisone": ("TREATMENT", {"dyspnea"}),
    "azithromycin": ("TREATMENT", {"dyspnea"}),
    # investigations
    "chest ct": ("INVESTIGATION", {"dyspnea", "anticoag"}),
    "echocardiogram": ("INVESTIGATION", {"cardiac", "dyspnea"}),
    "serum creatinine": ("INVESTIGATION", {"renal"}),
    "hemoglobin": ("INVESTIGATION", {"anticoag"}),
}
CONCEPTS_BY_LEN = sorted(LEXICON, key=len, reverse=True)
CHANGE_CUES = [
    ("started", "started"), ("initiated", "started"), ("stopped", "stopped"),
    ("discontinued", "stopped"), ("improved", "improved"), ("worsened", "worsened"),
    ("diagnosed with", "diagnosed"), ("obtained", "obtained"),
]
