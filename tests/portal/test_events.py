import json
from datetime import date
from evitime.portal.events import extract_report_events
from evitime.portal.llm import FakeLLM

TEXT = "DIAGNOSIS: Type 2 diabetes.\nOn 12/05/2026 metformin was stopped.\nPatient denies fever."


def reply(*evs):
    return json.dumps([dict(concept=c, type=t, change=ch, value=None, evidence=ev) for c, t, ch, ev in evs])


def test_valid_event_gets_span_and_code_date():
    llm = FakeLLM([reply(("Metformin", "TREATMENT", "stopped", "On 12/05/2026 metformin was stopped."))])
    [e] = extract_report_events(7, 3, TEXT, None, llm)
    assert TEXT[e["span_start"]:e["span_end"]] == "On 12/05/2026 metformin was stopped."
    assert e["time"] == "2026-05-12" and e["certainty"] == "exact"
    assert e["concept"] == "metformin" and e["report_id"] == 7 and e["patient_id"] == 3


def test_hallucinated_evidence_dropped():
    llm = FakeLLM([reply(("insulin", "TREATMENT", "started", "Insulin was started."))])
    assert extract_report_events(7, 3, TEXT, None, llm) == []


def test_bad_type_dropped():
    llm = FakeLLM([reply(("fever", "SYMPTOM", "denied", "Patient denies fever."))])
    assert extract_report_events(7, 3, TEXT, None, llm) == []


def test_bad_json_returns_empty():
    assert extract_report_events(7, 3, TEXT, None, FakeLLM(["Sure! here you go"])) == []


def test_ids_stable():
    r = reply(("type 2 diabetes", "PROBLEM", "diagnosed", "DIAGNOSIS: Type 2 diabetes."))
    a = extract_report_events(7, 3, TEXT, None, FakeLLM([r]))
    b = extract_report_events(7, 3, TEXT, None, FakeLLM([r]))
    assert [e["id"] for e in a] == [e["id"] for e in b] and len(a[0]["id"]) == 12


def test_undated_event_uses_report_date_or_is_uncertain():
    r = reply(("type 2 diabetes", "PROBLEM", "diagnosed", "DIAGNOSIS: Type 2 diabetes."))
    [u] = extract_report_events(7, 3, TEXT, None, FakeLLM([r]))
    assert u["time"] is None and u["certainty"] == "uncertain"
    [d] = extract_report_events(7, 3, TEXT, date(2026, 5, 1), FakeLLM([r]))
    assert d["time"] == "2026-05-01" and d["certainty"] == "doc-time"


def test_long_report_is_chunked():
    text = "\n".join(f"Line {i} hemoglobin checked." for i in range(100))
    llm = FakeLLM(["[]"])
    extract_report_events(1, 1, text, None, llm)
    assert len(llm.calls) == 3


def test_two_events_in_one_sentence_both_kept():
    text = "Started metformin and lisinopril."
    r = reply(("metformin", "TREATMENT", "started", text), ("lisinopril", "TREATMENT", "started", text))
    evs = extract_report_events(1, 1, text, None, FakeLLM([r]))
    assert sorted(e["concept"] for e in evs) == ["lisinopril", "metformin"] and len({e["id"] for e in evs}) == 2
