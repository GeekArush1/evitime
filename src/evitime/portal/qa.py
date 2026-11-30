"""Question answering and summaries that state only verified, cited facts."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date
from evitime.extract import split_sentences
from evitime.retrieve import retrieve
from evitime.schema import Event, Query
from .verify import cited_ids

NOT_FOUND = "Not found in this patient's reports."
TYPE_ORDER = {"PROBLEM": 0, "INVESTIGATION": 1, "TREATMENT": 2, "OUTCOME": 3}
SUMMARY_MAX_EVENTS = 60
RULES = """Use only the events listed. Write one short sentence per fact in exactly this form:
<Concept> <change> on <dd/mm/yyyy> [E<id>].
For an event whose date starts with "date uncertain", leave out the date: <Concept> <change> [E<id>].
No other text, no greetings, no advice. If the events do not answer the question, reply exactly: NONE"""


@dataclass
class Answer:
    sentences: list = field(default_factory=list)   # [(text, [event ids])]
    dropped: int = 0
    verifier: str = "strict"


def _fmt_date(e):
    if not e["time"]:
        return "date uncertain"
    d = date.fromisoformat(e["time"]).strftime("%d/%m/%Y")
    return d if e.get("certainty") in ("exact", "relative") else f"date uncertain (noted {d})"


def _event_lines(events):
    return "\n".join(f"[E{e['id']}] {_fmt_date(e)}: {e['concept']} {e['change']} ({e['type']})" for e in events)


def _verified(reply: str, events, verifier) -> Answer:
    by_id = {e["id"]: e for e in events}
    kept, dropped = [], 0
    for _, _, s in split_sentences(reply.strip()):
        if s.strip().rstrip(".").upper() == "NONE":
            continue
        ids = cited_ids(s)
        ok, _ = verifier.verify(s, [by_id[i] for i in ids if i in by_id])
        if ok:
            kept.append((s, ids))
        else:
            dropped += 1
    return Answer(kept or [(NOT_FOUND, [])], dropped, verifier.name)


def _as_event(e) -> Event:
    t = date.fromisoformat(e["time"]) if e["time"] else None
    return Event(e["id"], t, e["certainty"], e["type"], e["concept"], e["change"], e.get("value"),
                 str(e.get("report_id")), (0, 0), e["evidence"], e.get("episode_id"))


def answer(question: str, events: list[dict], llm, verifier, k: int = 12) -> Answer:
    if not events:
        return Answer([(NOT_FOUND, [])], 0, verifier.name)
    latest = max((date.fromisoformat(e["time"]) for e in events if e["time"]), default=date.today())
    by_id = {e["id"]: e for e in events}
    top = [by_id[x.event_id] for x in retrieve([_as_event(e) for e in events], Query(question, latest), k=k)]
    reply = llm.complete(f"{RULES}\n\nEvents:\n{_event_lines(top)}\n\nQuestion: {question}")
    return _verified(reply, top, verifier)


def summarize(events: list[dict], llm, verifier) -> Answer:
    if not events:
        return Answer([(NOT_FOUND, [])], 0, verifier.name)
    evs = sorted(events, key=lambda e: e["time"] or "")[-SUMMARY_MAX_EVENTS:]
    reply = llm.complete(f"{RULES}\n\nSummarize this patient: problems, investigations, treatments, outcomes."
                         f"\n\nEvents:\n{_event_lines(evs)}")
    a = _verified(reply, evs, verifier)
    by_id = {e["id"]: e for e in evs}
    a.sentences.sort(key=lambda s: min((TYPE_ORDER.get(by_id[i]["type"], 9) for i in s[1] if i in by_id), default=9))
    return a
