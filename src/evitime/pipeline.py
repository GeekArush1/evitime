"""Baselines B0-B2 and full EviTime, all sharing the same interface: case -> dict."""
from __future__ import annotations
import re
from .extract import extract_events, link_episodes, split_sentences
from .generate import template_summary, verify_claims
from .retrieve import BM25, retrieve


def _gold_reference(case):
    g = sorted(case.gold_relevant, key=lambda x: x["date"])
    return " ".join(f"{x['concept']} {x['change']} on {x['date'].isoformat()}." for x in g)


def _summ_text(lines):
    return " ".join(re.sub(r"\s*\[E[\d, E]+\]", "", l) for l in lines)


def b0_truncate(case, budget_chars=600):
    """B0: chronological truncation (keep the most recent text) then lead extractive summary."""
    text = "\n".join(n.text for n in sorted(case.notes, key=lambda n: n.charttime))[-budget_chars:]
    sents = [s for _, _, s in split_sentences(text)]
    return {"summary": " ".join(sents), "events": extract_events([_note(case, text)], dedup=False), "ctx": len(text)}


def _note(case, text):
    from .schema import Note
    return Note("trunc", case.subject_id, case.notes[-1].charttime, text)


def b1_retrieve_chunks(case, k=8):
    """B1: BM25 over raw sentences, then summarise (here: concatenate top-k)."""
    sents = [(n, s) for n in case.notes for _, _, s in split_sentences(n.text)]
    sc = BM25([s for _, s in sents]).scores(case.query.text)
    top = [sents[i][1] for i in sc.argsort()[::-1][:k]]
    from .schema import Note
    evs = extract_events([Note("b1", case.subject_id, case.notes[-1].charttime, "\n".join(top))], dedup=False)
    return {"summary": " ".join(top), "events": evs, "ctx": len(top)}


def b2_events_no_verify(case, k=8):
    evs = link_episodes(extract_events(case.notes))
    top = retrieve(evs, case.query, k=k, mode="bm25")
    lines = template_summary(top)
    return {"summary": _summ_text(lines), "events": evs, "retrieved": top, "lines": lines, "ctx": len(top)}


def evitime_full(case, k=8, mode="hybrid", anchor_frac=0.0, verify=True, backend="tfidf"):
    evs = link_episodes(extract_events(case.notes))
    top = retrieve(evs, case.query, k=k, mode=mode, anchor_frac=anchor_frac, backend=backend)
    lines = template_summary(top)
    if verify:
        ver = verify_claims(lines, evs)
        lines = [c for c, ok, _ in ver if ok]
    return {"summary": _summ_text(lines), "events": evs, "retrieved": top, "lines": lines, "ctx": len(top)}
