"""Create demo accounts and patients. Passwords come from EVITIME_DEMO_PW and are never printed.

    EVITIME_DEMO_PW=... python scripts/seed_portal.py --db portal_data/portal.db [--kamineni data/kamineni]
With --kamineni the 8 multi-episode case sheets are registered for Patient 1-4 and processed
(needs EVITIME_LLM_URL pointing at the model server; run inside the GPU job)."""
import argparse, os, shutil, sys
from datetime import date, timedelta
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evitime.portal import auth as A, db as D
from evitime.synth import make_case

KAMINENI = {1: "PAT1", 2: "PAT2", 3: "Pat3", 4: "PAT4"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--kamineni")
    ap.add_argument("--uploads", help="default: <db folder>/uploads")
    ap.add_argument("--process", action="store_true", help="process queued reports with EVITIME_LLM_URL")
    a = ap.parse_args(argv)
    pw = os.environ.get("EVITIME_DEMO_PW")
    if not pw:
        sys.exit("Set EVITIME_DEMO_PW to the demo password (it is not stored in the repo).")
    Path(a.db).parent.mkdir(parents=True, exist_ok=True)
    a.uploads = a.uploads or str(Path(a.db).parent / "uploads")
    con = D.connect(a.db)
    for s in ("staff1", "staff2"):
        A.add_user(con, s, pw, "staff")
    pids = []
    for i in range(1, 5):
        pids.append(D.add_patient(con, f"Patient {i}", None, None, f"KH-DEMO-{i}"))
    for i in range(2):
        pids.append(D.add_patient(con, f"Synthetic {i + 1}", 50 + 10 * i, "F" if i else "M", f"SYN-{i + 1}"))
    for n, pid in enumerate(pids, 1):
        A.add_user(con, f"patient{n}", pw, "patient", patient_id=pid)
    synth_reports = _synthetic_reports(con, pids[4:], Path(a.uploads))
    print(f"Created 2 staff users, {len(pids)} patients and their patient users; {synth_reports} synthetic reports.")
    if a.kamineni:
        _load_kamineni(con, a.db, pids[:4], Path(a.kamineni), Path(a.uploads))
    if a.process:
        _process_queued(con, a.db)


def _llm():
    from evitime.portal.llm import VLLMClient
    url = os.environ.get("EVITIME_LLM_URL")
    if not url:
        sys.exit("Set EVITIME_LLM_URL (model server) to process reports.")
    return VLLMClient(url, os.environ.get("EVITIME_LLM_MODEL", "qwen"))


def _process_queued(con, db_path):
    from evitime.portal.jobs import process_report
    llm = _llm()
    for r in con.execute("SELECT id FROM reports WHERE status = 'queued'").fetchall():
        process_report(db_path, r["id"], llm)


def _synthetic_reports(con, pids, uploads) -> int:
    """Write each synthetic note as a one-page PDF so it goes through the normal pipeline later."""
    import pymupdf
    n = 0
    for k, pid in enumerate(pids):
        case = make_case(100 + k)
        folder = uploads / str(pid); folder.mkdir(parents=True, exist_ok=True)
        for note in case.notes:
            doc = pymupdf.open(); page = doc.new_page()
            page.insert_textbox(page.rect + (40, 40, -40, -40), note.text, fontsize=10)
            path = folder / f"{note.note_id}.pdf"; doc.save(path)
            rid = D.add_report(con, pid, path.name, str(path), None)
            D.set_report(con, rid, report_date=note.charttime.isoformat(), date_confirmed=1)
            n += 1
    return n


def _load_kamineni(con, db_path, pids, root, uploads):
    from evitime.portal.jobs import process_report
    llm = _llm()
    for i, pid in enumerate(pids, 1):
        for f in sorted((root / "Casesheet_Multiple_Episodes").glob(f"MultipleEpisode-{KAMINENI[i]}-*.pdf")):
            folder = uploads / str(pid); folder.mkdir(parents=True, exist_ok=True)
            dest = folder / f.name; shutil.copy(f, dest)
            rid = D.add_report(con, pid, f.name, str(dest), None)
            process_report(db_path, rid, llm)
            print(f"Patient {i}: {f.name} -> {D.get_report(con, rid)['status']}")


if __name__ == "__main__":
    main()
