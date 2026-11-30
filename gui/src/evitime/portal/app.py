"""FastAPI web app: login, patients, uploads, timeline, verified Q&A."""
from __future__ import annotations
import html, re, uuid
from datetime import date
from pathlib import Path
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware
from evitime.extract import find_dates
from . import auth as A, db as D
from .jobs import confirm_report_date, process_report
from .qa import answer, summarize
from .verify import get_verifier

MAX_UPLOAD = 25 * 1024 * 1024
HERE = Path(__file__).parent
GROUPS = [("PROBLEM", "Problems"), ("INVESTIGATION", "Investigations"), ("TREATMENT", "Treatments"), ("OUTCOME", "Outcomes")]
TYPE_LABELS = {"case_sheet": "Case sheet", "discharge_summary": "Discharge summary", "radiology": "Radiology report",
               "lab": "Lab report", "other": "Other"}


class LoginRequired(Exception):
    pass


def _fmt(iso):
    return date.fromisoformat(iso).strftime("%d/%m/%Y") if iso else ""


def create_app(db_path: str, upload_dir: str, llm, ocr=None, embed=None, verifier: str = "strict",
               secret: str = "change-me") -> FastAPI:
    app = FastAPI(title="EviTime")
    app.add_middleware(SessionMiddleware, secret_key=secret, same_site="strict")
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    tpl = Jinja2Templates(directory=HERE / "templates")
    tpl.env.filters["d"] = _fmt
    tpl.env.filters["nocite"] = lambda t: re.sub(r"\s*\[E[0-9a-f]{12}(?:\s*,\s*E[0-9a-f]{12})*\]", "", t)
    tpl.env.globals["TYPE_LABELS"] = TYPE_LABELS
    con = D.connect(db_path)
    ver = get_verifier(verifier)
    Path(upload_dir).mkdir(parents=True, exist_ok=True)

    @app.exception_handler(LoginRequired)
    async def _login(request, exc):
        return RedirectResponse("/login", status_code=303)

    def user(request: Request):
        uid = request.session.get("uid")
        u = con.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone() if uid else None
        if u is None:
            raise LoginRequired()
        return u

    def guard(request, patient_id):
        u = user(request)
        if D.get_patient(con, patient_id) is None:
            raise HTTPException(404)
        if not A.can_access_patient(u, patient_id):
            raise HTTPException(403, "You do not have access to this patient.")
        return u

    def report_for(request, rid):
        r = D.get_report(con, rid)
        if r is None:
            raise HTTPException(404)
        guard(request, r["patient_id"])
        return r

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/patients", status_code=303)

    @app.get("/login", response_class=HTMLResponse)
    def login_page(request: Request):
        return tpl.TemplateResponse(request, "login.html", {"error": None})

    @app.post("/login")
    def login(request: Request, username: str = Form(...), password: str = Form(...)):
        u = A.authenticate(con, username, password)
        if u is None:
            return tpl.TemplateResponse(request, "login.html", {"error": "Wrong username or password."}, status_code=401)
        request.session.clear(); request.session["uid"] = u["id"]
        return RedirectResponse("/patients", status_code=303)

    @app.post("/logout")
    def logout(request: Request):
        request.session.clear()
        return RedirectResponse("/login", status_code=303)

    @app.get("/patients", response_class=HTMLResponse)
    def patients(request: Request):
        u = user(request)
        if u["role"] == "patient":
            return RedirectResponse(f"/patients/{u['patient_id']}", status_code=303)
        rows = con.execute("SELECT p.*, (SELECT COUNT(*) FROM reports r WHERE r.patient_id = p.id) AS n "
                           "FROM patients p ORDER BY p.id").fetchall()
        return tpl.TemplateResponse(request, "patients.html", {"user": u, "patients": rows})

    @app.post("/patients")
    def new_patient(request: Request, name: str = Form(...), age: int = Form(None), sex: str = Form(""),
                    hospital_id: str = Form("")):
        u = user(request)
        if u["role"] != "staff":
            raise HTTPException(403)
        pid = D.add_patient(con, name.strip(), age, sex.strip(), hospital_id.strip())
        return RedirectResponse(f"/patients/{pid}", status_code=303)

    @app.get("/patients/{pid}", response_class=HTMLResponse)
    def patient(request: Request, pid: int):
        u = guard(request, pid)
        return tpl.TemplateResponse(request, "patient.html", {
            "user": u, "p": D.get_patient(con, pid), "reports": D.patient_reports(con, pid)})

    @app.post("/patients/{pid}/reports")
    async def upload(request: Request, pid: int, bg: BackgroundTasks, file: UploadFile = File(...),
                     report_date: str = Form("")):
        u = guard(request, pid)
        data = await file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "File is larger than 25 MB.")
        d = _parse_form_date(report_date) if report_date.strip() else None
        safe = re.sub(r"[^\w.-]", "_", Path(file.filename or "report").name)[:80]
        folder = Path(upload_dir) / str(pid); folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{uuid.uuid4().hex[:8]}_{safe}"; path.write_bytes(data)
        rid = D.add_report(con, pid, safe, str(path), u["id"])
        if d:
            D.set_report(con, rid, report_date=d.isoformat(), date_confirmed=1)
        bg.add_task(process_report, db_path, rid, llm, ocr, embed)
        return RedirectResponse(f"/patients/{pid}", status_code=303)

    @app.post("/reports/{rid}/date")
    def set_date(request: Request, rid: int, bg: BackgroundTasks, report_date: str = Form(...)):
        r = report_for(request, rid)
        if r["status"] in ("queued", "processing"):
            raise HTTPException(409, "This report is still being read. Confirm the date when it is done.")
        d = _parse_form_date(report_date)
        confirm_report_date(db_path, rid, d, llm, embed)
        return RedirectResponse(f"/patients/{r['patient_id']}", status_code=303)

    @app.get("/patients/{pid}/events.json")
    def events_json(request: Request, pid: int):
        guard(request, pid)
        rdates = {r["id"]: r["report_date"] for r in D.patient_reports(con, pid)}
        items = []
        for e in D.patient_events(con, pid):
            exact = e["time"] is not None and e["certainty"] in ("exact", "relative")
            start = e["time"] or rdates.get(e["report_id"])
            if not start:
                continue
            label = e["concept"] + (f" ({e['value']})" if e["value"] else "")
            items.append({"id": e["id"], "group": e["type"], "start": start, "content": html.escape(label),
                          "title": html.escape(e["evidence"]) + ("" if exact else " (date uncertain)"),
                          "className": "" if exact else "uncertain", "report": e["report_id"]})
        undated = sum(1 for e in D.patient_events(con, pid) if not (e["time"] or rdates.get(e["report_id"])))
        return JSONResponse({"groups": [{"id": g, "content": c} for g, c in GROUPS], "items": items, "undated": undated})

    def _answer_page(request, pid, a):
        ev = {e["id"]: e for e in D.patient_events(con, pid)}
        return tpl.TemplateResponse(request, "_answer.html", {"a": a, "ev": ev})

    @app.post("/patients/{pid}/ask", response_class=HTMLResponse)
    def ask(request: Request, pid: int, question: str = Form(...)):
        guard(request, pid)
        evs = [dict(e) for e in D.patient_events(con, pid)]
        return _answer_page(request, pid, answer(question.strip()[:500], evs, llm, ver))

    @app.post("/patients/{pid}/summary", response_class=HTMLResponse)
    def summary(request: Request, pid: int):
        guard(request, pid)
        return _answer_page(request, pid, summarize([dict(e) for e in D.patient_events(con, pid)], llm, ver))

    @app.get("/reports/{rid}", response_class=HTMLResponse)
    def report(request: Request, rid: int):
        r = report_for(request, rid)
        evs = con.execute("SELECT * FROM events WHERE report_id = ? ORDER BY span_start", (rid,)).fetchall()
        return tpl.TemplateResponse(request, "report.html", {
            "user": user(request), "r": r, "p": D.get_patient(con, r["patient_id"]),
            "body": _highlight(r["text"] or "", evs)})

    return app


def _parse_form_date(s: str) -> date:
    ds = find_dates(s.strip())
    if not ds:
        raise HTTPException(400, "Enter a valid date as dd/mm/yyyy.")
    return ds[0][2]


def _highlight(text: str, events) -> str:
    """Escape the report text and wrap each event's evidence span in <mark id="E<id>">.
    Events sharing a span get extra anchors so every citation link lands on the sentence."""
    spans = {}
    for e in events:
        spans.setdefault((e["span_start"], e["span_end"]), []).append(e)
    out, pos = [], 0
    for (s, t), evs in sorted(spans.items()):
        if s < pos:
            continue
        out.append(html.escape(text[pos:s]))
        out.extend(f'<span id="E{e["id"]}"></span>' for e in evs[1:])
        title = html.escape(", ".join(e["concept"] for e in evs))
        out.append(f'<mark id="E{evs[0]["id"]}" title="{title}">{html.escape(text[s:t])}</mark>')
        pos = t
    out.append(html.escape(text[pos:]))
    return "".join(out)
