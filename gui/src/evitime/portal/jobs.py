"""Background processing of one uploaded report. Never raises: failures are stored on the report."""
from __future__ import annotations
import logging
from datetime import date
from evitime.extract import normalize_time
from . import db as D
from .classify import classify_report
from .events import extract_report_events
from .linking import relink_patient
from .reading import UnreadableDocument, read_document
from .report_date import parse_report_date

log = logging.getLogger(__name__)


def process_report(db_path: str, report_id: int, llm, ocr=None, embed=None) -> None:
    con = D.connect(db_path)
    try:
        r = D.get_report(con, report_id)
        D.set_report(con, report_id, status="processing", error=None)
        doc = read_document(r["path"], ocr=ocr)
        rtype = classify_report(doc.text, llm)
        confirmed = bool(r["date_confirmed"])
        rdate = date.fromisoformat(r["report_date"]) if confirmed and r["report_date"] else None
        guess = None if confirmed else parse_report_date(doc.text)
        if not confirmed and D.get_report(con, report_id)["date_confirmed"]:
            confirmed = True  # the uploader confirmed a date while we were reading the file
            rdate = date.fromisoformat(D.get_report(con, report_id)["report_date"])
        D.set_report(con, report_id, report_type=rtype, source=doc.source, text=doc.text,
                     **({} if confirmed else {"report_date": guess.isoformat() if guess else None}))
        D.replace_events(con, report_id, extract_report_events(report_id, r["patient_id"], doc.text, rdate, llm))
        D.set_report(con, report_id, status="done")
        relink_patient(con, r["patient_id"], embed=embed)
    except UnreadableDocument as e:
        D.set_report(con, report_id, status="failed", error=str(e))
    except Exception as e:  # keep the app serving; show a short reason
        log.exception("processing report %s failed", report_id)
        D.set_report(con, report_id, status="failed", error=f"Processing error: {type(e).__name__}")
    finally:
        con.close()


def confirm_report_date(db_path: str, report_id: int, d: date, llm=None, embed=None) -> None:
    """Store the uploader-confirmed date and re-date this report's events from their evidence (no LLM call)."""
    con = D.connect(db_path)
    try:
        D.set_report(con, report_id, report_date=d.isoformat(), date_confirmed=1)
        with con:
            for e in con.execute("SELECT id, evidence FROM events WHERE report_id = ?", (report_id,)).fetchall():
                t, cert = normalize_time(e["evidence"], d)
                con.execute("UPDATE events SET time = ?, certainty = ? WHERE id = ?",
                            (t.isoformat() if t else None, cert, e["id"]))
        relink_patient(con, D.get_report(con, report_id)["patient_id"], embed=embed)
    finally:
        con.close()
