# EviTime Report Portal: design

Date: 2026-11-30. Status: draft for approval.

## Intent

A demo web portal for the course and for Kamineni Hospitals. Hospital staff and patients upload a
patient's medical reports (typed PDFs, scanned PDFs, phone photos). The portal reads each report,
extracts dated clinical events, and shows one timeline per patient. Users can ask questions about the
patient and get a short summary; every answer is built only from that patient's reports and cites the
report and line it came from.

Why: it shows the hospital what EviTime does on their own kind of documents, and it gives the course
project a working end-to-end system instead of offline scripts.

## Goals

- Upload PDFs or images for a patient; the portal stores them and processes them in the background.
- Read typed PDFs from the text layer; OCR scans and photos.
- Detect the report type: case sheet, discharge summary, radiology report, lab report, other.
- Extract events (problem, investigation, treatment, outcome) with a date, a certainty label and the
  exact source span.
- Per-patient timeline graph; clicking an event opens the source report with the span highlighted.
- Question answering and a one-click summary for a patient, each sentence citing events.
- Two roles: staff (all patients) and patient (only their own record).
- Runs on the Kamineni sample files plus a few synthetic patients, with test accounts.

## Non-goals

- Voice or audio reports.
- Real patients, real accounts, consent flows, or hospital-approved hosting.
- Integration with the hospital EHR or HL7/FHIR.
- Editing extracted events by hand (possible later, out of scope now).
- Mobile app.

## Anti-goals (failure even if it "works")

- Any statement in a summary or answer that does not cite a source event, or that cites an event that
  does not support it. Unsupported sentences are dropped, not shown.
- Invented dates. If a date cannot be justified, the event shows as "date uncertain" with the note
  date, never a made-up exact date.
- Chatbot styling: no greetings, no filler, no emoji, no "As an AI". If the reports do not contain
  the answer, the reply is "Not found in this patient's reports."
- A patient account seeing another patient's data.
- Patient data leaving Ada or the demo laptop (no cloud OCR or LLM APIs).

## Constraints

- Kamineni data is not de-identified. It stays on Ada (or the demo laptop) and never goes to GitHub.
- GPU: Ada compute nodes (GTX 1080 Ti class: no fast fp16 in CTranslate2; check bf16 support for the
  LLM, fall back to fp16 or 4-bit). Compute nodes are not reachable from outside the cluster.
- Two-person course project; the demo must be runnable by either of us from a laptop.
- Reuse the existing `evitime` package: `extract.normalize_time`, dedup, `retrieve.py`,
  `generate.verify_claims`, `llm_extract.py`.

## Approaches considered

| Approach | Trade-off | Decision |
| --- | --- | --- |
| A. Streamlit app | Fastest (about a day), but generic demo look, roles bolted on, limited layout | Rejected: looks like an AI demo, which the user does not want |
| B. FastAPI + server-rendered HTML (Jinja2 + htmx) + vis-timeline, SQLite, models on Ada | About 3-4x the work of A; real-tool look, simple role checks, grows into real use | **Chosen by the user** |
| C. React/Next.js frontend + Python API | Most polished; second codebase and build step | Rejected: too much for a course demo |

## Design (decided parts)

### Pages

```
/login                      test accounts (staff1, patient1, ...)
/patients                   staff: list + "New patient"; patient: redirected to own page
/patients/{id}              header (name, age/sex, ID) | upload box | report list with status
                            | timeline | Q&A box | "Summarize" button
/reports/{id}               rendered report text (or page image for OCR) with highlighted span
```

Plain, hospital-tool look: white background, one accent colour, system font, tables and lists.
Timeline: vis-timeline, one lane per event type (Problems, Investigations, Treatments, Outcomes),
events grouped into episodes; hover shows the evidence sentence, click opens `/reports/{id}#span`.

### Processing pipeline (per uploaded file, background job)

1. **Read.** PDF with a text layer (more than 200 chars per page) -> PyMuPDF text with character
   offsets. Otherwise (scanned PDF or image) -> render pages -> docTR OCR -> text with word boxes.
2. **Classify report type.** Keyword/section-header rules first (e.g. "IMPRESSION" + "Study" ->
   radiology; "Course in hospital" -> discharge summary); LLM fallback when rules are unsure.
3. **Segment and dedup.** Split into sections and sentences; drop copied-forward sentences already
   seen in this patient's earlier reports (existing `dedup_sentences`, keyed per patient).
4. **Extract events.** Qwen2.5-7B-Instruct with JSON output: concept (free text), type, change,
   value, raw time expression, evidence sentence. Dates are resolved by code
   (`normalize_time`, extended for Indian formats such as `12/05/2026` = day first), never by the LLM.
   Events whose evidence string is not found verbatim in the report are dropped.
5. **Link episodes.** Group mentions of the same concept (normalised string match, then embedding
   similarity with bge-base, which is already cached on Ada).
6. **Report date (builder-check answer; our call).** Each report needs its own date to resolve
   relative times. The parser looks for header fields ("Date of Admit", "Study Date", "Date:",
   first nurse-order date); the upload form shows the parsed date and the uploader confirms or
   types it. Upload time is never used. If no date is confirmed, the report is processed but all
   its events without their own explicit date show as "date uncertain".
7. **Out-of-order uploads (our call).** After each upload, the patient's reports are re-deduped in
   report-date order, so a copied sentence is credited to the earliest report. Event IDs are a hash
   of (report ID, evidence span), so they stay stable when this happens.
8. **Store.** SQLite tables: users, patients, reports, pages, events, episodes.

### Q&A and summary

- Retrieve the patient's events relevant to the question (existing hybrid retriever), give only
  those events with IDs to the LLM, require `[E12]` citations, run `verify_claims`, drop unsupported
  sentences. If nothing survives: "Not found in this patient's reports."
- **Verification rule (decided by the user: strict).** A sentence passes only if (a) it cites at
  least one event ID that belongs to this patient, (b) it names the cited event's concept
  (case-insensitive, after normalising whitespace and simple plurals), and (c) every date it
  states equals the cited event's date in the displayed format. Undated events can be cited by
  sentences that state no date. The LLM is prompted to write short sentences in this form,
  e.g. "Metformin stopped on 12/05/2026 [E14]." Failing sentences are dropped.
- **Pluggable verifier.** Verification sits behind one interface,
  `verify(sentence, cited_events) -> (ok, reason)`, with `StrictVerifier` as the default.
  An `LLMJudgeVerifier` (second model pass checking entailment against the evidence sentences,
  dates still matched exactly) can be added later and switched on by config, with no change to
  the Q&A or summary code. Each answer records which verifier passed it.
- Summary = the same path with a fixed prompt: problems, key investigations, treatments, outcomes,
  pending issues.

### Roles

- staff: create patients, upload for any patient, view everything.
- patient: account linked to exactly one patient record; upload to and view only that record.
- Checked on every route and every report/event lookup (not just hidden in the UI).
- Passwords hashed; seed script creates test accounts. No self-registration.

### Deployment for the demo (builder-check answer; our call)

- Everything runs in one Slurm GPU job on an Ada compute node: FastAPI app, SQLite database,
  uploaded files, OCR and the LLM server. Nothing long-running goes on the login node.
- The laptop is only a browser: `ssh -L 8000:<gnode>:8000 ada` from campus or VPN. Patient data
  never leaves Ada.
- A start script submits the job, waits for the node name and prints the tunnel command. The same
  app also runs locally with a small CPU model on synthetic data for development.

### Evaluation (so the demo has numbers; the final phase of this plan)

- Hand-annotate events and dates for the 4 multi-episode Kamineni patients (gold set).
- Report: report-type accuracy, event P/R/F1, date accuracy, share of answer sentences that survive
  verification, OCR character error rate on a few photographed pages.

## Left to the builder

- Exact prompts, JSON schema field names, and retry logic for malformed LLM output.
- Background job mechanism (FastAPI BackgroundTasks or a small worker loop; no Celery needed).
- Section-header rules per report type, tuned on the sample files.
- Whether OCR runs page-by-page or batched; image preprocessing (deskew, contrast).
- Visual details of the timeline within the plain style above.
