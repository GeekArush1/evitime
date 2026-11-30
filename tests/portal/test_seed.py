import os, subprocess, sys
from pathlib import Path
from evitime.portal import db as D, auth as A

ROOT = Path(__file__).resolve().parents[2]


def run(db, env_pw):
    env = {k: v for k, v in os.environ.items() if k != "EVITIME_DEMO_PW"}
    if env_pw:
        env["EVITIME_DEMO_PW"] = env_pw
    return subprocess.run([sys.executable, str(ROOT / "scripts/seed_portal.py"), "--db", db],
                          env=env, capture_output=True, text=True)


def test_seed_creates_roles(tmp_path):
    db = str(tmp_path / "p.db")
    r = run(db, "test-pw-123")
    assert r.returncode == 0, r.stderr
    assert "test-pw-123" not in r.stdout + r.stderr
    con = D.connect(db)
    users = con.execute("SELECT * FROM users").fetchall()
    assert sum(u["role"] == "staff" for u in users) == 2
    pats = [u for u in users if u["role"] == "patient"]
    assert len(pats) == 6 and len({u["patient_id"] for u in pats}) == 6
    assert A.authenticate(con, "patient1", "test-pw-123")["patient_id"] is not None
    names = [p["name"] for p in con.execute("SELECT name FROM patients")]
    assert names[:4] == ["Patient 1", "Patient 2", "Patient 3", "Patient 4"]


def test_seed_needs_password(tmp_path):
    r = run(str(tmp_path / "p.db"), None)
    assert r.returncode != 0 and "EVITIME_DEMO_PW" in r.stderr


def test_seed_writes_uploads_next_to_db(tmp_path):
    db = str(tmp_path / "x" / "p.db")
    assert run(db, "pw-1").returncode == 0
    assert list((tmp_path / "x" / "uploads").rglob("*.pdf"))
