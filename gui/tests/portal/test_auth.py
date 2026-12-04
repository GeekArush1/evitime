import pytest
from evitime.portal import db as D, auth as A


def test_password_roundtrip():
    h1, h2 = A.hash_password("s3cret"), A.hash_password("s3cret")
    assert A.check_password("s3cret", h1) and not A.check_password("wrong", h1)
    assert h1 != h2


def test_patient_user_needs_patient_id(tmp_path):
    con = D.connect(str(tmp_path / "p.db"))
    with pytest.raises(ValueError):
        A.add_user(con, "p", "pw", "patient")
    pid = D.add_patient(con, "P", 1, "F", "H")
    with pytest.raises(ValueError):
        A.add_user(con, "s", "pw", "staff", patient_id=pid)


def test_patient_cannot_access_other_patient(tmp_path):
    con = D.connect(str(tmp_path / "p.db"))
    p1 = D.add_patient(con, "A", 1, "F", "H1"); p2 = D.add_patient(con, "B", 2, "M", "H2")
    A.add_user(con, "pat", "pw", "patient", patient_id=p1); A.add_user(con, "st", "pw", "staff")
    pat, st = A.authenticate(con, "pat", "pw"), A.authenticate(con, "st", "pw")
    assert A.authenticate(con, "pat", "nope") is None
    assert A.can_access_patient(pat, p1) and not A.can_access_patient(pat, p2)
    assert A.can_access_patient(st, p2)
