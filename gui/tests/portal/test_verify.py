import pytest
from evitime.portal.verify import StrictVerifier, get_verifier, cited_ids

MET = dict(id="a1b2c3d4e5f6", concept="metformin", change="stopped", time="2026-05-12", certainty="exact")
AF = dict(id="0123456789ab", concept="atrial fibrillation", change="diagnosed", time=None, certainty="uncertain")
V = StrictVerifier()


def test_passes_cited_concept_and_matching_date():
    s = "Metformin stopped on 12/05/2026 [Ea1b2c3d4e5f6]."
    assert cited_ids(s) == ["a1b2c3d4e5f6"]
    assert V.verify(s, [MET]) == (True, "ok")


def test_wrong_date_fails():
    ok, why = V.verify("Metformin stopped on 13/05/2026 [Ea1b2c3d4e5f6].", [MET])
    assert not ok and "date" in why


def test_no_citation_fails():
    assert V.verify("Metformin stopped on 12/05/2026.", [])[0] is False


def test_concept_not_named_fails():
    assert V.verify("A drug was stopped on 12/05/2026 [Ea1b2c3d4e5f6].", [MET])[0] is False


def test_undated_event_without_date_passes_and_with_date_fails():
    assert V.verify("Atrial fibrillation diagnosed [E0123456789ab].", [AF])[0] is True
    assert V.verify("Atrial fibrillation diagnosed on 01/01/2026 [E0123456789ab].", [AF])[0] is False


def test_plural_and_spacing_tolerated():
    assert V.verify("Metformins  stopped on 12/05/2026 [Ea1b2c3d4e5f6].", [MET])[0] is True


def test_get_verifier():
    assert get_verifier("strict").name == "strict"
    with pytest.raises(ValueError):
        get_verifier("judge")
