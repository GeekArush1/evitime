import pytest
from fastapi.testclient import TestClient
from evitime.portal import db as D, auth as A
from evitime.portal.app import create_app
from evitime.portal.llm import FakeLLM
from evitime.portal.qa import NOT_FOUND
from tests.portal.conftest import llm_reply

REPLY = llm_reply(("cellulitis", "PROBLEM", "diagnosed", "DIAGNOSIS: Cellulitis of left leg."))


@pytest.fixture
def env(tmp_path):
    dbp = str(tmp_path / "p.db"); con = D.connect(dbp)
    p1 = D.add_patient(con, "Patient 1", 60, "M", "H1"); p2 = D.add_patient(con, "Patient 2", 50, "F", "H2")
    A.add_user(con, "staff1", "pw", "staff"); A.add_user(con, "pat1", "pw", "patient", patient_id=p1)
    llm = FakeLLM([REPLY])
    app = create_app(dbp, str(tmp_path / "up"), llm, secret="test")
    return dict(app=app, con=con, p1=p1, p2=p2, llm=llm)


def login(app, user):
    c = TestClient(app)
    r = c.post("/login", data={"username": user, "password": "pw"}, follow_redirects=False)
    assert r.status_code == 303
    return c


def upload(c, pid, path, extra=None):
    with open(path, "rb") as f:
        return c.post(f"/patients/{pid}/reports", files={"file": ("r.pdf", f, "application/pdf")},
                      data=extra or {}, follow_redirects=False)


def test_login_required(env):
    r = TestClient(env["app"]).get("/patients", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login"


def test_bad_login_rejected(env):
    r = TestClient(env["app"]).post("/login", data={"username": "staff1", "password": "x"}, follow_redirects=False)
    assert r.status_code == 401


def test_patient_sees_only_own_record(env, report_pdf):
    staff = login(env["app"], "staff1")
    upload(staff, env["p2"], report_pdf())
    rid = D.patient_reports(env["con"], env["p2"])[0]["id"]
    pat = login(env["app"], "pat1")
    assert pat.get("/patients", follow_redirects=False).headers["location"] == f"/patients/{env['p1']}"
    for url in (f"/patients/{env['p2']}", f"/reports/{rid}", f"/patients/{env['p2']}/events.json"):
        assert pat.get(url).status_code == 403
    assert upload(pat, env["p2"], report_pdf()).status_code == 403
    assert pat.post(f"/patients/{env['p2']}/ask", data={"question": "x"}).status_code == 403
    assert pat.post(f"/reports/{rid}/date", data={"report_date": "01/01/2026"}).status_code == 403


def test_upload_and_timeline(env, report_pdf):
    staff = login(env["app"], "staff1")
    assert upload(staff, env["p1"], report_pdf()).status_code == 303
    items = staff.get(f"/patients/{env['p1']}/events.json").json()
    assert items["groups"][0]["id"] == "PROBLEM"
    [it] = items["items"]
    assert it["group"] == "PROBLEM" and it["content"] == "cellulitis" and it["start"] == "2026-03-02"
    assert it["className"] == "uncertain"  # date not confirmed yet: placed at the parsed report date, marked
    page = staff.get(f"/patients/{env['p1']}").text
    assert "discharge_summary" in page.replace(" ", "_") or "Discharge summary" in page


def test_report_page_highlights_and_escapes(env, tmp_path, report_pdf):
    staff = login(env["app"], "staff1")
    upload(staff, env["p1"], report_pdf(lines=["DIAGNOSIS: Cellulitis of left leg. <script>alert(1)</script>"] + ["COURSE IN HOSPITAL: improved with antibiotics, follow up in OPD after one week."] * 3))
    rid = D.patient_reports(env["con"], env["p1"])[0]["id"]
    html = staff.get(f"/reports/{rid}").text
    assert "<script>alert" not in html and "&lt;script&gt;" in html
    assert '<mark id="E' in html


def test_ask_not_found(env):
    env["llm"].replies = ["I think the patient is fine."]
    staff = login(env["app"], "staff1")
    D.replace_events(env["con"], D.add_report(env["con"], env["p1"], "a", "a", None), [dict(
        id="a1b2c3d4e5f6", patient_id=env["p1"], report_id=1, type="PROBLEM", concept="cellulitis", change="diagnosed",
        value=None, time="2026-03-02", certainty="exact", span_start=0, span_end=1, evidence="x", episode_id=None,
        duplicate_of=None)])
    r = staff.post(f"/patients/{env['p1']}/ask", data={"question": "Any allergies?"})
    assert r.status_code == 200 and NOT_FOUND.replace("'", "&#39;") in r.text


def test_upload_too_large(env, tmp_path):
    big = tmp_path / "big.pdf"; big.write_bytes(b"0" * (26 * 1024 * 1024))
    assert upload(login(env["app"], "staff1"), env["p1"], str(big)).status_code == 413


def test_confirm_date(env, report_pdf):
    staff = login(env["app"], "staff1")
    upload(staff, env["p1"], report_pdf())
    rid = D.patient_reports(env["con"], env["p1"])[0]["id"]
    assert staff.post(f"/reports/{rid}/date", data={"report_date": "05/03/2026"}, follow_redirects=False).status_code == 303
    assert D.get_report(env["con"], rid)["report_date"] == "2026-03-05"
    [it] = staff.get(f"/patients/{env['p1']}/events.json").json()["items"]
    assert it["start"] == "2026-03-05" and it["className"] == "uncertain"  # dated only by the report
    assert staff.post(f"/reports/{rid}/date", data={"report_date": "31/02/2026"}).status_code == 400


def test_answer_hides_raw_citation_ids(env):
    env["llm"].replies = ["Cellulitis diagnosed on 02/03/2026 [Ea1b2c3d4e5f6]."]
    staff = login(env["app"], "staff1")
    rid = D.add_report(env["con"], env["p1"], "a", "a", None)
    D.replace_events(env["con"], rid, [dict(
        id="a1b2c3d4e5f6", patient_id=env["p1"], report_id=rid, type="PROBLEM", concept="cellulitis", change="diagnosed",
        value=None, time="2026-03-02", certainty="exact", span_start=0, span_end=1, evidence="x", episode_id=None,
        duplicate_of=None)])
    html = staff.post(f"/patients/{env['p1']}/ask", data={"question": "cellulitis?"}).text
    assert "Cellulitis diagnosed on 02/03/2026." in html and "[Ea1b2c3d4e5f6]" not in html
    assert f'href="/reports/{rid}#Ea1b2c3d4e5f6"' in html


def test_confirm_blocked_while_processing(env, report_pdf):
    staff = login(env["app"], "staff1")
    rid = D.add_report(env["con"], env["p1"], "r.pdf", report_pdf(), None)
    D.set_report(env["con"], rid, status="processing")
    assert staff.post(f"/reports/{rid}/date", data={"report_date": "05/03/2026"}).status_code == 409


def test_doc_time_events_hatched(env, report_pdf):
    staff = login(env["app"], "staff1")
    upload(staff, env["p1"], report_pdf(), {"report_date": "02/03/2026"})
    [it] = staff.get(f"/patients/{env['p1']}/events.json").json()["items"]
    assert it["start"] == "2026-03-02" and it["className"] == "uncertain"
