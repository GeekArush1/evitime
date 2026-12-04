"""Report type: keyword rules on the first page, LLM fallback when no rule fires."""
from __future__ import annotations

REPORT_TYPES = ("case_sheet", "discharge_summary", "radiology", "lab", "other")


def classify_report(text: str, llm=None) -> str:
    t = " " + " ".join(text[:3000].lower().split()) + " "
    if "impression" in t and any(k in t for k in ("study", "modality", "ultrasound", "x-ray", " ct ", "mri")):
        return "radiology"
    if any(k in t for k in ("course in hospital", "discharge summary", "date of discharge")):
        return "discharge_summary"
    if any(k in t for k in ("casesheet", "case sheet", "nurse order", "encounter summary")):
        return "case_sheet"
    lab_hits = sum(k in t for k in ("reference range", "units", "specimen")) + ("haemoglobin" in t or "hemoglobin" in t)
    if lab_hits >= 3:
        return "lab"
    if llm is None:
        return "other"
    reply = llm.complete("Classify this hospital document. Answer with exactly one word from: "
                         + ", ".join(REPORT_TYPES) + ".\n\n" + text[:3000]).strip().lower()
    return reply if reply in REPORT_TYPES else "other"
