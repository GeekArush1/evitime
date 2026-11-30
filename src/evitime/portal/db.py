"""SQLite schema and small data-access helpers for the portal."""
from __future__ import annotations
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients(
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, age INTEGER, sex TEXT, hospital_id TEXT);
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, pw_hash TEXT NOT NULL,
  role TEXT NOT NULL CHECK(role IN ('staff','patient')),
  patient_id INTEGER REFERENCES patients(id));
CREATE TABLE IF NOT EXISTS reports(
  id INTEGER PRIMARY KEY, patient_id INTEGER NOT NULL REFERENCES patients(id),
  filename TEXT NOT NULL, path TEXT NOT NULL, uploaded_by INTEGER REFERENCES users(id),
  report_type TEXT, report_date TEXT, date_confirmed INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'queued' CHECK(status IN ('queued','processing','done','failed')),
  error TEXT, source TEXT CHECK(source IN ('text','ocr')), text TEXT);
CREATE TABLE IF NOT EXISTS events(
  id TEXT PRIMARY KEY, patient_id INTEGER NOT NULL REFERENCES patients(id),
  report_id INTEGER NOT NULL REFERENCES reports(id) ON DELETE CASCADE,
  type TEXT NOT NULL, concept TEXT NOT NULL, change TEXT, value TEXT, time TEXT, certainty TEXT NOT NULL,
  span_start INTEGER NOT NULL, span_end INTEGER NOT NULL, evidence TEXT NOT NULL,
  episode_id TEXT, duplicate_of TEXT);
CREATE INDEX IF NOT EXISTS ev_patient ON events(patient_id);
"""
EVENT_COLS = ("id", "patient_id", "report_id", "type", "concept", "change", "value", "time", "certainty",
              "span_start", "span_end", "evidence", "episode_id", "duplicate_of")
REPORT_FIELDS = {"report_type", "report_date", "date_confirmed", "status", "error", "source", "text"}


def connect(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    return con


def add_patient(con, name, age, sex, hospital_id) -> int:
    with con:
        return con.execute("INSERT INTO patients(name, age, sex, hospital_id) VALUES (?,?,?,?)",
                           (name, age, sex, hospital_id)).lastrowid


def add_report(con, patient_id, filename, path, uploaded_by) -> int:
    with con:
        return con.execute("INSERT INTO reports(patient_id, filename, path, uploaded_by) VALUES (?,?,?,?)",
                           (patient_id, filename, path, uploaded_by)).lastrowid


def set_report(con, report_id, **fields) -> None:
    bad = set(fields) - REPORT_FIELDS
    if bad:
        raise ValueError(f"unknown report fields: {sorted(bad)}")
    if not fields:
        return
    cols = ", ".join(f"{k} = ?" for k in fields)
    with con:
        con.execute(f"UPDATE reports SET {cols} WHERE id = ?", (*fields.values(), report_id))


def replace_events(con, report_id, events: list[dict]) -> None:
    with con:
        con.execute("DELETE FROM events WHERE report_id = ?", (report_id,))
        con.executemany(f"INSERT INTO events({', '.join(EVENT_COLS)}) VALUES ({', '.join('?' * len(EVENT_COLS))})",
                        [tuple(e.get(c) for c in EVENT_COLS) for e in events])


def patient_events(con, patient_id, include_duplicates=False) -> list[sqlite3.Row]:
    dup = "" if include_duplicates else "AND duplicate_of IS NULL"
    return con.execute(f"SELECT * FROM events WHERE patient_id = ? {dup} "
                       "ORDER BY time IS NULL, time, report_id, span_start", (patient_id,)).fetchall()


def patient_reports(con, patient_id) -> list[sqlite3.Row]:
    return con.execute("SELECT * FROM reports WHERE patient_id = ? ORDER BY id", (patient_id,)).fetchall()


def get_report(con, report_id):
    return con.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()


def get_patient(con, patient_id):
    return con.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
