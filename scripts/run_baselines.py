"""Run B0, B1, B2, EviTime (+ ablations) on the synthetic cohort and write results/baselines.{csv,md}."""
import argparse, json, random, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from evitime.synth import make_cohort
from evitime.pipeline import b0_truncate, b1_retrieve_chunks, b2_events_no_verify, evitime_full, _gold_reference
from evitime.metrics import event_metrics, retrieval_metrics, rouge_l
from evitime.generate import verify_claims
from evitime.extract import extract_events, link_episodes

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--backend", default="tfidf", choices=["tfidf", "st"])
a = ap.parse_args()

cohort = make_cohort(a.n, a.seed)
systems = {
    "B0 chrono-truncation": lambda c: b0_truncate(c),
    "B1 retrieved raw chunks": lambda c: b1_retrieve_chunks(c, a.k),
    "B2 events, no verification": lambda c: b2_events_no_verify(c, a.k),
    "EviTime full": lambda c: evitime_full(c, a.k, backend=a.backend),
    "  - no dedup": None,
    "  - chrono retrieval": lambda c: evitime_full(c, a.k, mode="chrono"),
    "  - dense only": lambda c: evitime_full(c, a.k, mode="dense", backend=a.backend),
    "  - anchors 25%": lambda c: evitime_full(c, a.k, anchor_frac=0.25),
}

def no_dedup(c):
    evs = link_episodes(extract_events(c.notes, dedup=False))
    from evitime.retrieve import retrieve
    from evitime.generate import template_summary
    from evitime.pipeline import _summ_text
    top = retrieve(evs, c.query, k=a.k)
    return {"summary": _summ_text(template_summary(top)), "events": evs, "retrieved": top, "ctx": len(top)}
systems["  - no dedup"] = no_dedup

rows = []
for name, fn in systems.items():
    ms = []
    for c in cohort:
        o = fn(c)
        m = {}
        m.update(event_metrics(o["events"], c.gold_events))
        if "retrieved" in o:
            m.update(retrieval_metrics(o["retrieved"], c.gold_relevant))
        else:  # raw baselines: score what their extracted events cover
            m.update(retrieval_metrics(o["events"][: a.k * 3], c.gold_relevant))
        m["rougeL"] = rouge_l(o["summary"], _gold_reference(c))
        ms.append(m)
    row = {"system": name}
    for key in ms[0]:
        row[key] = round(st.mean(x[key] for x in ms), 3)
    rows.append(row)

df = pd.DataFrame(rows)

# Verifier sanity: corrupt half the cited lines (wrong date) and check detection
rng = random.Random(1); det = tot = 0
for c in cohort[:50]:
    o = evitime_full(c, a.k, verify=False)
    evs = o["events"]
    for line in o["lines"]:
        corrupted = line.replace("on 2", "on 9", 1)  # change the year digit
        if corrupted != line:
            tot += 1
            det += not verify_claims([corrupted], evs)[0][1]
ver = {"verifier_detects_corrupted_claims": round(det / tot, 3), "n": tot}

Path("results").mkdir(exist_ok=True)
df.to_csv("results/baselines.csv", index=False)
Path("results/verifier.json").write_text(json.dumps(ver))
Path("results/baselines.md").write_text(df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False))
print(df.to_string(index=False)); print(ver)
