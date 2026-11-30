from __future__ import annotations
from rouge_score import rouge_scorer

_R = rouge_scorer.RougeScorer(["rougeL"])


def prf(pred: set, gold: set):
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def event_metrics(events, gold):
    """Event extraction P/R/F1 on (concept,type); temporal exact-date accuracy on matched events."""
    pred = {(e.concept, e.type) for e in events}
    g = {(x["concept"], x["type"]) for x in gold}
    p, r, f = prf(pred, g)
    pred_d = {(e.concept, e.type, e.time) for e in events}
    gold_d = {(x["concept"], x["type"], x["date"]) for x in gold}
    matched = {(c, t) for c, t, _ in pred_d} & g
    ok = len(pred_d & gold_d)
    tot = sum(1 for k in pred_d if (k[0], k[1]) in matched)
    return {"ev_p": p, "ev_r": r, "ev_f1": f, "date_acc": ok / tot if tot else 0.0}


def retrieval_metrics(retrieved, gold_relevant):
    rel = {(x["concept"], x["type"]) for x in gold_relevant}
    got = {(e.concept, e.type) for e in retrieved}
    hits = len(rel & got)
    return {"recall_at_k": hits / len(rel) if rel else 0.0,
            "precision_at_k": hits / len(got) if got else 0.0,
            "n_ctx": len(retrieved)}


def rouge_l(pred: str, ref: str):
    return _R.score(ref, pred)["rougeL"].fmeasure
