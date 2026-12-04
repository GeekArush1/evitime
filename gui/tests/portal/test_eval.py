import json
from evitime.portal import db as D
from evitime.portal.evaluate import score_events, cer


def test_event_scores(tmp_path):
    con = D.connect(str(tmp_path / "p.db")); pid = D.add_patient(con, "Patient 1", 1, "M", "H")
    rid = D.add_report(con, pid, "MultipleEpisode-PAT1-File1.pdf", "/x", None)
    D.set_report(con, rid, status="done", report_type="case_sheet")
    def ev(i, c, t):
        return dict(id=f"{i:012x}", patient_id=pid, report_id=rid, type="PROBLEM", concept=c, change="diagnosed",
                    value=None, time=t, certainty="exact", span_start=i, span_end=i + 1, evidence="e",
                    episode_id=None, duplicate_of=None)
    D.replace_events(con, rid, [ev(1, "cellulitis", "2026-05-13"), ev(2, "anemia", None)])
    gold = tmp_path / "gold"; gold.mkdir()
    (gold / "Patient 1.jsonl").write_text("\n".join(json.dumps(g) for g in [
        dict(report_file="MultipleEpisode-PAT1-File1.pdf", concept="Cellulitis", type="PROBLEM", date="2026-05-13", evidence="e"),
        dict(report_file="MultipleEpisode-PAT1-File1.pdf", concept="hypertension", type="PROBLEM", date=None, evidence="e")]))
    (gold / "report_types.json").write_text(json.dumps({"MultipleEpisode-PAT1-File1.pdf": "case_sheet"}))
    s = score_events(con, str(gold))
    assert (s["precision"], s["recall"], s["f1"], s["date_accuracy"]) == (0.5, 0.5, 0.5, 1.0)
    assert s["report_type_accuracy"] == 1.0 and s["n_gold"] == 2


def test_cer():
    assert cer("abcd", "abcd") == 0.0 and cer("abcd", "abxd") == 0.25 and cer("", "") == 0.0
