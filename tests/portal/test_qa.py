from evitime.portal.qa import answer, summarize, NOT_FOUND
from evitime.portal.llm import FakeLLM
from evitime.portal.verify import StrictVerifier

EVS = [
    dict(id="a1b2c3d4e5f6", type="TREATMENT", concept="metformin", change="stopped", value=None, time="2026-05-12",
         certainty="exact", evidence="On 12/05/2026 metformin was stopped.", episode_id="EP1", report_id=1),
    dict(id="0123456789ab", type="PROBLEM", concept="type 2 diabetes", change="diagnosed", value=None, time=None,
         certainty="uncertain", evidence="DIAGNOSIS: Type 2 diabetes.", episode_id="EP2", report_id=1),
]
V = StrictVerifier()


def test_good_cited_reply_kept_and_prompt_lists_events():
    llm = FakeLLM(["Metformin stopped on 12/05/2026 [Ea1b2c3d4e5f6]."])
    a = answer("When was metformin stopped?", EVS, llm, V)
    assert a.sentences == [("Metformin stopped on 12/05/2026 [Ea1b2c3d4e5f6].", ["a1b2c3d4e5f6"])]
    assert a.dropped == 0 and a.verifier == "strict"
    assert "[Ea1b2c3d4e5f6] 12/05/2026: metformin stopped (TREATMENT)" in llm.calls[0]
    assert "date uncertain" in llm.calls[0]


def test_mixed_reply_drops_uncited():
    llm = FakeLLM(["Metformin stopped on 12/05/2026 [Ea1b2c3d4e5f6]. The patient is doing well."])
    a = answer("metformin?", EVS, llm, V)
    assert len(a.sentences) == 1 and a.dropped == 1


def test_uncited_reply_is_not_found():
    a = answer("How is the patient?", EVS, FakeLLM(["I think the patient is fine."]), V)
    assert a.sentences == [(NOT_FOUND, [])] and a.dropped == 1


def test_no_events_does_not_call_llm():
    assert answer("anything?", [], FakeLLM([]), V).sentences == [(NOT_FOUND, [])]


def test_summary_orders_by_type():
    llm = FakeLLM(["Metformin stopped on 12/05/2026 [Ea1b2c3d4e5f6].\nType 2 diabetes diagnosed [E0123456789ab]."])
    s = summarize(EVS, llm, V)
    assert [c for _, c in s.sentences] == [["0123456789ab"], ["a1b2c3d4e5f6"]]
