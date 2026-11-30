"""Synthetic longitudinal records with known gold events.

MIMIC-IV / MIMIC-IV-Note are credentialed (PhysioNet), so initial pipeline runs use this generator.
It reproduces the difficulties in the proposal: copy-forward text, relative time expressions,
out-of-order mentions, and a query that makes only some history relevant."""
from __future__ import annotations
import random
from datetime import date, timedelta
from .lexicon import LEXICON
from .schema import Note, PatientCase, Query

QUERIES = {
    "dyspnea": "Chief complaint: shortness of breath and dyspnea on exertion.",
    "anticoag": "Chief complaint: bleeding while on anticoagulation, review anticoagulant plan.",
    "renal": "Chief complaint: rising creatinine, review renal function and nephrotoxic drugs.",
}
FILLER = ["Patient denies fever or chills.", "Vital signs were stable on arrival.",
          "Family history is noncontributory.", "Patient lives with spouse and is independent.",
          "Review of systems otherwise negative."]


def _phrase(concept, etype, change):
    if etype == "PROBLEM" and change == "diagnosed":
        return f"patient was diagnosed with {concept}"
    if etype == "TREATMENT":
        return f"{change} {concept}"
    if etype == "INVESTIGATION":
        return f"{concept} was obtained"
    return f"{concept} {change}"


def _random_event(rng):
    concept = rng.choice(list(LEXICON))
    etype, _ = LEXICON[concept]
    if etype == "PROBLEM":
        if rng.random() < 0.3:
            return concept, "OUTCOME", rng.choice(["improved", "worsened"])
        return concept, "PROBLEM", "diagnosed"
    if etype == "TREATMENT":
        return concept, "TREATMENT", rng.choice(["started", "stopped"])
    return concept, "INVESTIGATION", "obtained"


def make_case(seed: int, n_notes: int = 5) -> PatientCase:
    rng = random.Random(seed)
    sid = f"S{seed:05d}"
    d = date(2120 + rng.randint(0, 40), rng.randint(1, 12), rng.randint(1, 25))  # shifted-year style
    sentences_so_far, notes, gold = [], [], []
    for k in range(n_notes):
        d = d + timedelta(days=rng.randint(40, 200))
        parts = [f"Admission Date: {d.isoformat()}"]
        hist = rng.sample(sentences_so_far, min(len(sentences_so_far), rng.randint(0, 3)))
        if hist:
            parts.append("History: " + " ".join(hist))        # copy-forward, verbatim
        new = []
        for _ in range(rng.randint(2, 3)):
            concept, etype, change = _random_event(rng)
            if rng.random() < 0.6:
                ev_date = d - timedelta(days=rng.randint(0, 20))
                texpr = f"On {ev_date.isoformat()}"
            elif rng.random() < 0.5:
                n = rng.randint(1, 8); ev_date = d - timedelta(weeks=n)
                texpr = f"{n} weeks ago" if n > 1 else "1 week ago"
            else:
                n = rng.randint(1, 6); ev_date = d - timedelta(days=n)
                texpr = f"{n} days ago" if n > 1 else "1 day ago"
            s = f"{texpr}, {_phrase(concept, etype, change)}."
            s = s[0].upper() + s[1:]
            new.append(s)
            gold.append({"concept": concept, "type": etype, "date": ev_date, "change": change,
                         "note_index": k, "sentence": s})
        sentences_so_far.extend(new)
        body = parts + new + rng.sample(FILLER, 2)
        rng.shuffle(body[1:])                                   # not strictly chronological
        notes.append(Note(f"{sid}-N{k}", sid, d, "\n".join(body)))
    tag = rng.choice(list(QUERIES))
    q = Query(QUERIES[tag], d + timedelta(days=rng.randint(30, 120)))
    # gold = events of ALL notes; query note is a new encounter after the history
    relevant = [g for g in gold if tag in LEXICON[g["concept"]][1]]
    return PatientCase(sid, notes, q, gold, relevant)


def make_cohort(n: int, seed0: int = 0):
    return [make_case(seed0 + i) for i in range(n)]
