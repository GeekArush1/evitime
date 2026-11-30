# EviTime Report Portal Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A demo web portal where staff and patients upload reports (typed PDFs, scans, photos), the system extracts dated, source-linked events, and each patient gets a timeline, Q&A and a summary that only states verified, cited facts.

**Architecture:** A FastAPI app with server-rendered Jinja2 pages and a vis-timeline graph, storing everything in one SQLite file. Each upload goes through a background pipeline: read (PyMuPDF text, or docTR OCR) → classify → confirm the report date → LLM extraction (dates resolved by code) → patient-level dedup → episode linking. Q&A and summaries use the existing retriever plus a pluggable verifier, with the strict verifier as the default. For the demo, the app, database, OCR and LLM server all run in one Slurm GPU job on Ada, and the laptop browser connects through an SSH tunnel.

**Tech Stack:** Python 3.10, FastAPI, Jinja2, htmx 1.9.12 and vis-timeline 7.7.3 (pinned CDN), sqlite3 (stdlib), itsdangerous (session cookie), hashlib.pbkdf2_hmac (passwords), PyMuPDF, python-doctr[torch], vLLM serving Qwen2.5-7B-Instruct through its OpenAI-compatible API (called with httpx), and sentence-transformers with BAAI/bge-base-en-v1.5. Tests use pytest with FastAPI TestClient and a fake LLM.

**Spec:** `docs/superpowers/specs/2026-11-30-report-portal-design.md`

> Execution notes: built inline on branch `feat/report-portal`, tracked in GitHub issues #1-#14. Deviations from this plan (rulings) are listed in the PR description: transformers model server instead of vLLM (Pascal GPUs), Qwen2.5-3B default, event IDs include the concept, exact-form strict verifier after the final review.

## Global Constraints

- No patient data leaves Ada or the demo laptop: no cloud OCR or LLM APIs, Kamineni files and the DB are git-ignored.
- The LLM never sets dates; all dates come from `normalize_time` / report-date code. Slash dates are day-first (`12/05/2026` = 12 May 2026).
- No invented dates: an event without a justified date gets `certainty="uncertain"` and is shown as "date uncertain".
- Upload time is never used as a report date.
- Q&A/summary sentences that fail verification are dropped; if none survive, the reply is exactly `Not found in this patient's reports.`
- No greetings, filler, emoji, or "As an AI" in any generated or UI text.
- A patient account may read and write only its linked patient; enforced in every route and lookup.
- Event IDs are stable: `sha1(f"{report_id}:{span_start}:{span_end}")[:12]`.
- Voice/audio, real accounts, EHR integration, event editing: out of scope.
- Local dev runs in conda env `amb`; on Ada, `~/evitime/.venv`.

## Review Focus

- A patient user opening `/reports/{id}` or `/patients/{id}` that belongs to another patient by typing the URL → 403, not data (Task 2, Task 11).
- Upload of a corrupt PDF, a 0-byte file, or a non-PDF/non-image file → report row status `failed` with a readable reason; the app keeps serving (Task 3, Task 10).
- LLM returns invalid JSON, extra prose, or evidence that is not verbatim in the report → those events are dropped, and the report still finishes as `done` (Task 6).
- Ambiguous or invalid dates (`05/06/2026`, `31/02/2026`, `12-05-26`) → day-first parse; invalid becomes uncertain rather than crashing (Task 5).
- A question about something not in the reports → exactly the not-found sentence, never an uncited answer (Task 9).

## Tasks

1. Database layer (`db.py`) — GitHub #2
2. Auth and role checks (`auth.py`) — #3
3. Reading documents: text layer + docTR OCR (`reading.py`, `ocr.py`) — #4
4. LLM client and report-type classifier (`llm.py`, `classify.py`) — #5
5. Report dates and day-first normalization (`report_date.py`, `extract.py`) — #6
6. Event extraction with code-resolved dates and verbatim evidence (`events.py`) — #7
7. Patient-level dedup in report-date order and episode linking (`linking.py`) — #8
8. Strict verifier behind a pluggable interface (`verify.py`) — #9
9. Verified Q&A and summary (`qa.py`) — #10
10. Processing pipeline (`jobs.py`) — #11
11. Web app, pages and timeline (`app.py`, templates, `style.css`) — #12
12. Seed data, model server and Ada deployment (`seed_portal.py`, `llm_server.py`, `portal.sbatch`, `start_portal.sh`, `dev_portal.py`) — #13
13. Evaluation against Kamineni gold annotations (`evaluate.py`, `eval_portal.py`, `annotation_guide.md`) — #14

Each task was built test-first (failing test, minimal code, green suite, commit). The full step-by-step version of this plan, with interfaces and test assertions per task, is in the local repo history (`docs/superpowers/plans/2026-11-30-report-portal.md`, commit 5cf061c).
