import sqlite3
import pytest
from evitime.portal import db as D


def ev(i, rid, pid, time):
    return dict(id=f"{i:012x}", patient_id=pid, report_id=rid, type="PROBLEM", concept=f"c{i}", change="diagnosed",
                value=None, time=time, certainty="exact" if time else "uncertain", span_start=0, span_end=3,
                evidence="abc", episode_id=None, duplicate_of=None)


def test_schema_and_roundtrip(tmp_path):
    con = D.connect(str(tmp_path / "p.db"))
    pid = D.add_patient(con, "Patient 1", 60, "M", "H1")
    rid = D.add_report(con, pid, "a.pdf", "/x/a.pdf", uploaded_by=None)
    D.replace_events(con, rid, [ev(1, rid, pid, None), ev(2, rid, pid, "2026-05-12")])
    rows = D.patient_events(con, pid)
    assert [r["time"] for r in rows] == ["2026-05-12", None]
    D.set_report(con, rid, status="done", report_type="radiology")
    assert D.patient_reports(con, pid)[0]["status"] == "done"
    D.replace_events(con, rid, [ev(3, rid, pid, None)])
    assert len(D.patient_events(con, pid)) == 1


def test_bad_role_rejected(tmp_path):
    con = D.connect(str(tmp_path / "p.db"))
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO users(username, pw_hash, role) VALUES ('x','h','admin')")
