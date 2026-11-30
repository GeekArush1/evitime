import numpy as np
from evitime.portal import db as D
from evitime.portal.linking import relink_patient


def setup(tmp_path):
    con = D.connect(str(tmp_path / "p.db")); pid = D.add_patient(con, "P", 60, "M", "H")
    return con, pid


def add(con, pid, rdate, events):
    rid = D.add_report(con, pid, "r.pdf", "/r.pdf", None)
    D.set_report(con, rid, status="done", report_date=rdate)
    D.replace_events(con, rid, [dict(id=f"{rid}{i:011d}", patient_id=pid, report_id=rid, type="PROBLEM", concept=c,
                                     change="diagnosed", value=None, time=rdate, certainty="doc-time", span_start=i,
                                     span_end=i + 1, evidence=ev, episode_id=None, duplicate_of=None)
                                for i, (c, ev) in enumerate(events)])
    return rid


def by_report(con, pid):
    return {r["report_id"]: r for r in D.patient_events(con, pid, include_duplicates=True)}


def test_copy_credited_to_earliest_report_even_if_uploaded_later(tmp_path):
    con, pid = setup(tmp_path)
    late = add(con, pid, "2026-03-01", [("atrial fibrillation", "Known case of atrial fibrillation.")])
    early = add(con, pid, "2026-01-05", [("atrial fibrillation", "History: known case of atrial  fibrillation.")])
    relink_patient(con, pid)
    ev = by_report(con, pid)
    assert ev[early]["duplicate_of"] is None and ev[late]["duplicate_of"] == ev[early]["id"]
    assert [r["report_id"] for r in D.patient_events(con, pid)] == [early]


def test_episode_by_concept(tmp_path):
    con, pid = setup(tmp_path)
    a = add(con, pid, "2026-01-05", [("atrial fibrillation", "AF noted on ECG.")])
    b = add(con, pid, "2026-03-01", [("atrial fibrillation", "AF rate controlled."), ("cellulitis", "Cellulitis left leg.")])
    relink_patient(con, pid)
    rows = D.patient_events(con, pid)
    eps = {r["concept"] + str(r["report_id"]): r["episode_id"] for r in rows}
    assert eps[f"atrial fibrillation{a}"] == eps[f"atrial fibrillation{b}"] != eps[f"cellulitis{b}"]
    assert all(e.startswith("EP") for e in eps.values())


def test_embedding_merge(tmp_path):
    con, pid = setup(tmp_path)
    add(con, pid, "2026-01-05", [("afib", "Afib.")]); add(con, pid, "2026-02-05", [("atrial fibrillation", "AF.")])
    def embed(texts):
        return np.array([[1.0, 0.0] if t in ("afib", "atrial fibrillation") else [0.0, 1.0] for t in texts])
    relink_patient(con, pid, embed=embed)
    assert len({r["episode_id"] for r in D.patient_events(con, pid)}) == 1


def test_undated_reports_go_last(tmp_path):
    con, pid = setup(tmp_path)
    undated = add(con, pid, None, [("cellulitis", "Cellulitis of leg.")])
    dated = add(con, pid, "2026-01-05", [("cellulitis", "Cellulitis of leg.")])
    relink_patient(con, pid)
    assert by_report(con, pid)[undated]["duplicate_of"] is not None
