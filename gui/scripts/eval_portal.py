"""Evaluate the portal on the Kamineni gold set (run on Ada).

    python scripts/eval_portal.py --db portal_data/portal.db --gold data/kamineni_gold [--questions 10]
Writes results/portal_eval.json. With EVITIME_LLM_URL set, also reports the share of Q&A sentences
that pass the strict verifier over fixed questions."""
import argparse, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evitime.portal import db as D
from evitime.portal.evaluate import cer, score_events

QUESTIONS = ["What are the diagnoses?", "Which medicines were started?", "Which medicines were stopped?",
             "What investigations were done?", "What were the lab results?", "What procedures were done?",
             "What was the outcome of the admission?", "Were there any complications?",
             "What was the blood pressure treatment?", "What follow up was advised?"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--db", required=True); ap.add_argument("--gold", required=True)
    ap.add_argument("--questions", type=int, default=10)
    a = ap.parse_args()
    con = D.connect(a.db)
    res = {"extraction": score_events(con, a.gold)}
    pages = Path(a.gold) / "ocr_pages.json"
    if pages.exists():
        from evitime.portal.ocr import doctr_ocr
        items = json.loads(pages.read_text())
        hyps = doctr_ocr([Path(i["image"]).read_bytes() for i in items])
        res["ocr_cer"] = round(sum(cer(i["text"], h) for i, h in zip(items, hyps)) / len(items), 3)
    if os.environ.get("EVITIME_LLM_URL"):
        from evitime.portal.llm import VLLMClient
        from evitime.portal.qa import NOT_FOUND, answer
        from evitime.portal.verify import get_verifier
        llm, ver = VLLMClient(os.environ["EVITIME_LLM_URL"], os.environ.get("EVITIME_LLM_MODEL", "qwen")), get_verifier("strict")
        kept = dropped = 0
        for p in con.execute("SELECT id FROM patients WHERE name LIKE 'Patient %'"):
            evs = [dict(e) for e in D.patient_events(con, p["id"])]
            for q in QUESTIONS[:a.questions]:
                ans = answer(q, evs, llm, ver)
                kept += sum(1 for t, _ in ans.sentences if t != NOT_FOUND); dropped += ans.dropped
        res["qa_verified_rate"] = round(kept / (kept + dropped), 3) if kept + dropped else None
    Path("results").mkdir(exist_ok=True)
    Path("results/portal_eval.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
