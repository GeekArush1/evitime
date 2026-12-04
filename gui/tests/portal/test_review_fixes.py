"""Regression tests for the final review's Important findings."""
from datetime import date
from evitime.extract import normalize_time
from evitime.portal.verify import StrictVerifier
from evitime.portal.qa import answer, NOT_FOUND, _event_lines
from evitime.portal.events import extract_report_events
from evitime.portal.llm import FakeLLM
from tests.portal.conftest import llm_reply

V = StrictVerifier()
MET = dict(id="a1b2c3d4e5f6", concept="metformin", change="stopped", time="2026-05-12", certainty="exact")
DM = dict(id="0123456789ab", concept="diabetes", change="diagnosed", time="2026-05-12", certainty="doc-time")


# finding 2: change and negation
def test_verifier_rejects_negation_and_wrong_change():
    assert not V.verify("Patient does not have metformin stopped [Ea1b2c3d4e5f6].", [MET])[0]
    assert not V.verify("Metformin started on 12/05/2026 [Ea1b2c3d4e5f6].", [MET])[0]
    assert V.verify("Metformin stopped on 12/05/2026 [Ea1b2c3d4e5f6].", [MET])[0]


# finding 3: partial and relative dates
def test_verifier_rejects_partial_and_relative_dates():
    for s in ("Metformin stopped in June 2026 [Ea1b2c3d4e5f6].", "Metformin stopped in 2019 [Ea1b2c3d4e5f6].",
              "Metformin stopped 3 days ago [Ea1b2c3d4e5f6]."):
        assert not V.verify(s, [MET])[0], s


# finding 4: NONE. is not a dropped sentence
def test_none_with_period_not_counted_as_dropped():
    a = answer("allergies?", [dict(MET, type="TREATMENT", evidence="x", report_id=1, value=None, episode_id=None)],
               FakeLLM(["NONE."]), V)
    assert a.sentences == [(NOT_FOUND, [])] and a.dropped == 0


# finding 5: two-digit years
def test_two_digit_year_pivot():
    assert normalize_time("seen 12/03/98", None)[0] == date(1998, 3, 12)
    assert normalize_time("seen 12/03/26", None)[0] == date(2026, 3, 12)


# finding 6: evidence fragments expand to their sentence, skipping negated sentences
def test_fragment_evidence_expands_to_non_negated_sentence():
    text = "Denies fever.\nFever since admission on 01/02/2026."
    [e] = extract_report_events(1, 1, text, None, FakeLLM([llm_reply(("fever", "PROBLEM", "diagnosed", "Fever"))]))
    assert text[e["span_start"]:e["span_end"]] == "Fever since admission on 01/02/2026."
    assert e["time"] == "2026-02-01"


# finding 7: report-date-only events are not stated as dated facts
def test_doc_time_events_are_not_given_dates():
    assert "date uncertain (noted 12/05/2026)" in _event_lines([dict(DM, type="PROBLEM")])
    assert not V.verify("Diabetes diagnosed on 12/05/2026 [E0123456789ab].", [DM])[0]
    assert V.verify("Diabetes diagnosed [E0123456789ab].", [DM])[0]
