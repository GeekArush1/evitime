"""Score the portal's extraction against hand-annotated gold timelines (kept on Ada, git-ignored).

Gold layout: <gold>/<patient name>.jsonl, one event per line:
  {"report_file", "concept", "type", "date": "YYYY-MM-DD" | null, "evidence"}
plus optional <gold>/report_types.json {filename: type} and <gold>/ocr_pages.json [{"image", "text"}]."""
from __future__ import annotations
import json
from pathlib import Path


def _norm(s: str) -> str:
    return " ".join(str(s).lower().split())


def cer(ref: str, hyp: str) -> float:
    """Character error rate: Levenshtein distance / reference length."""
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        cur = [i]
        for j, b in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1] / len(ref)


def score_events(con, gold_dir: str) -> dict:
    gold_dir = Path(gold_dir)
    gold, pred = {}, {}
    for f in sorted(gold_dir.glob("*.jsonl")):
        p = con.execute("SELECT id FROM patients WHERE name = ?", (f.stem,)).fetchone()
        if p is None:
            continue
        for line in f.read_text().splitlines():
            if line.strip():
                g = json.loads(line)
                gold[(g["report_file"], _norm(g["concept"]), g["type"].upper())] = g.get("date")
        for e in con.execute("SELECT e.*, r.filename FROM events e JOIN reports r ON r.id = e.report_id "
                             "WHERE e.patient_id = ? AND e.duplicate_of IS NULL", (p["id"],)):
            pred[(e["filename"], _norm(e["concept"]), e["type"])] = e["time"]
    matched = set(gold) & set(pred)
    p = len(matched) / len(pred) if pred else 0.0
    r = len(matched) / len(gold) if gold else 0.0
    out = {"n_gold": len(gold), "n_pred": len(pred), "precision": round(p, 3), "recall": round(r, 3),
           "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
           "date_accuracy": round(sum(gold[k] == pred[k] for k in matched) / len(matched), 3) if matched else 0.0}
    types_file = gold_dir / "report_types.json"
    if types_file.exists():
        want = json.loads(types_file.read_text())
        got = {r["filename"]: r["report_type"] for r in con.execute("SELECT filename, report_type FROM reports")}
        hits = [got.get(f) == t for f, t in want.items() if f in got]
        out["report_type_accuracy"] = round(sum(hits) / len(hits), 3) if hits else None
    return out
