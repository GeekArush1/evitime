"""Patient-level copy-forward dedup (in report-date order) and episode linking."""
from __future__ import annotations
import hashlib, re
from typing import Callable
import numpy as np

MERGE_COSINE = 0.85


def _norm_sentence(s: str) -> str:
    s = re.sub(r"\W+", " ", s.lower()).strip()
    return re.sub(r"^history\s+", "", s)


def _episode_id(concept: str) -> str:
    return "EP" + hashlib.sha1(concept.encode()).hexdigest()[:8]


def relink_patient(con, patient_id: int, embed: Callable[[list[str]], np.ndarray] | None = None) -> None:
    reports = con.execute("SELECT id, report_date FROM reports WHERE patient_id = ? AND status = 'done'",
                          (patient_id,)).fetchall()
    order = {r["id"]: i for i, r in enumerate(sorted(reports, key=lambda r: (r["report_date"] or "9999-12-31", r["id"])))}
    events = con.execute("SELECT id, report_id, concept, evidence, span_start FROM events WHERE patient_id = ?",
                         (patient_id,)).fetchall()
    events = sorted((e for e in events if e["report_id"] in order), key=lambda e: (order[e["report_id"]], e["span_start"]))

    first, dup = {}, {}
    for e in events:
        key = (_norm_sentence(e["evidence"]), e["concept"])
        dup[e["id"]] = first.get(key)
        first.setdefault(key, e["id"])

    concepts = list(dict.fromkeys(e["concept"] for e in events if dup[e["id"]] is None))
    rep = {c: c for c in concepts}
    if embed is not None and len(concepts) > 1:
        v = np.asarray(embed(concepts), dtype=float)
        v = v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)
        sim = v @ v.T
        for i, c in enumerate(concepts):
            for j in range(i):
                if sim[i, j] >= MERGE_COSINE:
                    rep[c] = rep[concepts[j]]
                    break
    with con:
        for e in events:
            ep = None if dup[e["id"]] else _episode_id(rep[e["concept"]])
            con.execute("UPDATE events SET duplicate_of = ?, episode_id = ? WHERE id = ?", (dup[e["id"]], ep, e["id"]))
