"""Compare rule-based vs LLM extraction on the synthetic cohort. Run on a GPU node."""
from tqdm import tqdm
import argparse, json, statistics as st, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evitime.synth import make_cohort
from evitime.extract import extract_events
from evitime.llm_extract import HFExtractor, llm_extract_events
from evitime.metrics import event_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--out", default="results/llm_extract.json")
a = ap.parse_args()

ex = HFExtractor(a.model)
cohort = make_cohort(a.n, 0)
rows = {"rule": [], "llm": []}
span_found = total = 0
t0 = time.time()
for c in tqdm(cohort, desc="patients", file=sys.stderr, mininterval=5):
    rows["rule"].append(event_metrics(extract_events(c.notes), c.gold_events))
    evs = llm_extract_events(c.notes, ex.generate)
    rows["llm"].append(event_metrics(evs, c.gold_events))
    total += len(evs); span_found += sum(e.evidence_span[0] >= 0 for e in evs)
res = {k: {m: round(st.mean(r[m] for r in v), 3) for m in v[0]} for k, v in rows.items()}
res["llm"]["evidence_span_found"] = round(span_found / max(total, 1), 3)
res["meta"] = {"model": a.model, "n_patients": a.n, "seconds": round(time.time() - t0)}
Path(a.out).parent.mkdir(exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
