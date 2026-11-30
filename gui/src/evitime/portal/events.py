"""LLM event extraction for uploaded reports. The LLM finds events; code finds spans and dates."""
from __future__ import annotations
import hashlib, re
from evitime.extract import normalize_time, split_sentences
from evitime.llm_extract import parse_events_json

TYPES = ("PROBLEM", "INVESTIGATION", "TREATMENT", "OUTCOME")
CHUNK_SENTENCES = 40
PROMPT = """Extract clinical events from this part of a hospital report.
Types: PROBLEM (diagnosis, symptom, condition), INVESTIGATION (test, scan, lab result), TREATMENT (drug, procedure), OUTCOME (improved, worsened, resolved, discharged).
Return ONLY a JSON list. Each item: {{"concept": short clinical name, "type": one of the types, "change": started/stopped/diagnosed/done/improved/worsened/continued/other, "value": result or dose or null, "evidence": the exact sentence copied character for character from the text}}.
Do not add dates. Do not include events that are negated (for example "denies fever"). If there are none, return [].

Text:
{text}
"""


NEGATION = re.compile(r"\b(denies|denied|no|not|without|negative for|absent)\b", re.I)


def _locate(chunk: str, ev: str):
    """Span of the first non-negated sentence of `chunk` that contains `ev`, or None."""
    for s, e, sent in split_sentences(chunk):
        i = sent.find(ev)
        if i >= 0 and not NEGATION.search(sent[:i]):
            return s, e, sent
    return None


def event_id(report_id: int, start: int, end: int, concept: str = "") -> str:
    return hashlib.sha1(f"{report_id}:{start}:{end}:{concept}".encode()).hexdigest()[:12]


def _chunks(text: str):
    sents = list(split_sentences(text))
    for i in range(0, len(sents), CHUNK_SENTENCES):
        part = sents[i:i + CHUNK_SENTENCES]
        yield part[0][0], text[part[0][0]:part[-1][1]]


def extract_report_events(report_id: int, patient_id: int, text: str, report_date, llm) -> list[dict]:
    out, seen = [], set()
    for offset, chunk in _chunks(text):
        for d in parse_events_json(llm.complete(PROMPT.format(text=chunk))):
            ev, etype = str(d.get("evidence") or "").strip(), str(d.get("type") or "").upper().strip()
            concept = " ".join(str(d.get("concept") or "").lower().split())
            loc = _locate(chunk, ev) if ev else None
            if loc is None or etype not in TYPES or not concept:
                continue
            start, end, ev = offset + loc[0], offset + loc[1], loc[2]
            eid = event_id(report_id, start, end, concept)
            if eid in seen:
                continue
            seen.add(eid)
            t, cert = normalize_time(ev, report_date)
            value = d.get("value")
            out.append(dict(id=eid, patient_id=patient_id, report_id=report_id, type=etype, concept=concept,
                            change=str(d.get("change") or "other").lower(), value=None if value is None else str(value),
                            time=t.isoformat() if t else None, certainty=cert, span_start=start, span_end=end,
                            evidence=ev, episode_id=None, duplicate_of=None))
    return out
