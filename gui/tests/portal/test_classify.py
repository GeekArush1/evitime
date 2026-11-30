import pytest
from evitime.portal.classify import classify_report
from evitime.portal.llm import FakeLLM


@pytest.mark.parametrize("text,label", [
    ("Patient ID: Study: Ultrasound KUB Study Date: ULTRASOUND K U B * FINDINGS : normal * IMPRESSION : normal", "radiology"),
    ("DIAGNOSIS ? CONSTIPATION CASE HISTORY INFORMANT-MOTHER ... COURSE IN HOSPITAL treated conservatively", "discharge_summary"),
    ("Patient Document Record Encounter Summary Casesheet DIAGNOSIS Dermatitis Nurse order for 13-05-2026", "case_sheet"),
    ("Specimen: blood. Haemoglobin 11.2 g/dL Units Reference range 13-17", "lab"),
])
def test_rules(text, label):
    assert classify_report(text) == label


def test_llm_fallback():
    assert classify_report("random letter text", llm=FakeLLM(["lab"])) == "lab"
    assert classify_report("random letter text", llm=FakeLLM(["banana"])) == "other"
    assert classify_report("random letter text") == "other"
