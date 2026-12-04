from datetime import date
from evitime.portal import db as D
from evitime.portal.jobs import process_report, confirm_report_date
from evitime.portal.llm import FakeLLM
from tests.portal.conftest import llm_reply

REPLY = llm_reply(("cellulitis", "PROBLEM", "diagnosed", "DIAGNOSIS: Cellulitis of left leg."),
                  ("cefazolin", "TREATMENT", "started", "Started on cefazolin 3 days ago."))


def new_report(tmp_path, path):
    dbp = str(tmp_path / "p.db"); con = D.connect(dbp)
    pid = D.add_patient(con, "P", 60, "M", "H"); rid = D.add_report(con, pid, "r.pdf", path, None)
    return dbp, con, rid


def test_typed_pdf_processed(tmp_path, report_pdf):
    dbp, con, rid = new_report(tmp_path, report_pdf())
    process_report(dbp, rid, FakeLLM([REPLY]))
    r = D.get_report(con, rid)
    assert (r["status"], r["report_type"], r["source"]) == ("done", "discharge_summary", "text")
    assert r["report_date"] == "2026-03-02" and r["date_confirmed"] == 0
    assert len(D.patient_events(con, r["patient_id"])) == 2


def test_garbage_file_fails_cleanly(tmp_path):
    bad = tmp_path / "x.pdf"; bad.write_bytes(b"junk")
    dbp, con, rid = new_report(tmp_path, str(bad))
    process_report(dbp, rid, FakeLLM([REPLY]))
    r = D.get_report(con, rid)
    assert r["status"] == "failed" and r["error"]


def test_unconfirmed_date_leaves_relative_events_uncertain_until_confirmed(tmp_path, report_pdf):
    dbp, con, rid = new_report(tmp_path, report_pdf())
    process_report(dbp, rid, FakeLLM([REPLY]))
    ev = {e["concept"]: e for e in D.patient_events(con, 1)}
    assert ev["cefazolin"]["time"] is None and ev["cefazolin"]["certainty"] == "uncertain"
    confirm_report_date(dbp, rid, date(2026, 3, 2), FakeLLM([REPLY]))
    ev = {e["concept"]: e for e in D.patient_events(con, 1)}
    assert ev["cefazolin"]["time"] == "2026-02-27" and ev["cefazolin"]["certainty"] == "relative"
    assert ev["cellulitis"]["time"] == "2026-03-02" and ev["cellulitis"]["certainty"] == "doc-time"
    assert D.get_report(con, rid)["date_confirmed"] == 1
