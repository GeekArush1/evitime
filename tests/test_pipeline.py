from datetime import date
from evitime.schema import Note
from evitime.extract import extract_events, normalize_time, dedup_sentences
from evitime.generate import verify_claims, template_summary
from evitime.synth import make_case


def test_normalize_explicit_and_relative():
    d = date(2130, 5, 20)
    assert normalize_time("On 2130-05-01, started apixaban.", d) == (date(2130, 5, 1), "exact")
    assert normalize_time("2 weeks ago, started apixaban.", d) == (date(2130, 5, 6), "relative")
    assert normalize_time("Started apixaban.", d)[1] == "doc-time"


def test_dedup_keeps_first_occurrence():
    s = "2 weeks ago, started apixaban."
    n1 = Note("a", "p", date(2130, 1, 15), s)
    n2 = Note("b", "p", date(2131, 1, 15), "History: " + s)
    evs = extract_events([n1, n2])
    assert len(evs) == 1 and evs[0].time == date(2130, 1, 1)


def test_verifier_rejects_wrong_date_and_missing_citation():
    n = Note("a", "p", date(2130, 1, 15), "On 2130-01-01, started apixaban.")
    evs = extract_events([n])
    good = template_summary(evs)[0]
    assert verify_claims([good], evs)[0][1]
    assert not verify_claims([good.replace("2130", "2999")], evs)[0][1]
    assert not verify_claims(["Apixaban started."], evs)[0][1]


def test_synthetic_case_has_gold():
    c = make_case(3)
    assert len(c.notes) == 5 and c.gold_events and c.query.text


def test_llm_extractor_parses_and_filters():
    from evitime.llm_extract import llm_extract_events
    n = Note("a", "p", date(2130, 1, 15), "2 weeks ago, started apixaban.")
    raw = 'Sure: [{"concept":"apixaban","type":"TREATMENT","change":"started","date":"2130-01-01","evidence":"2 weeks ago, started apixaban."},' \
          '{"concept":"aspirin","type":"TREATMENT","change":"started","date":"2130-01-01","evidence":"x"}]'
    evs = llm_extract_events([n], lambda p: raw)
    assert len(evs) == 1 and evs[0].time == date(2130, 1, 1) and evs[0].evidence_span[0] == 0
