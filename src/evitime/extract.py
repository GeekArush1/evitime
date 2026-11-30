"""Rule-based stage 1-3: segmentation, dedup, atomic event extraction, temporal normalization.
Swap `extract_events` for an LLM extractor later; the Event schema stays the same."""
from __future__ import annotations
import re
from datetime import date, timedelta
from .lexicon import CONCEPTS_BY_LEN, LEXICON, CHANGE_CUES
from .schema import Event, Note

MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
DATE_PATTERNS = [
    ("iso", re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")),
    ("dmy", re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})\b")),
    ("d_mon_y", re.compile(r"\b(\d{1,2})\s+" + _MON + r",?\s+(\d{4})\b", re.I)),
    ("mon_d_y", re.compile(r"\b" + _MON + r"\s+(\d{1,2}),?\s+(\d{4})\b", re.I)),
]
REL = re.compile(r"\b(\d+)\s+(day|week|month)s?\s+ago\b", re.I)
UNIT = {"day": 1, "week": 7, "month": 30}


def split_sentences(text: str):
    """Yield (start, end, sentence) with char offsets. Splits on newlines and on a period followed by
    whitespace or end of line, so dates (12.05.2026) and decimals (11.2) stay intact."""
    pos = 0
    for line in text.split("\n"):
        for m in re.finditer(r".+?(?:\.(?=\s|$)|$)", line):
            s = m.group().strip()
            if s:
                start = pos + m.start() + (len(m.group()) - len(m.group().lstrip()))
                yield start, start + len(s), s
        pos += len(line) + 1


def _to_date(kind, m):
    g = m.groups()
    if kind == "iso":
        y, mo, d = int(g[0]), int(g[1]), int(g[2])
    elif kind == "dmy":  # day first, Indian convention
        d, mo, y = int(g[0]), int(g[1]), int(g[2])
        if y < 100:  # pivot: never produce a year more than one year in the future
            y = 2000 + y if 2000 + y <= date.today().year + 1 else 1900 + y
    elif kind == "d_mon_y":
        d, mo, y = int(g[0]), MONTHS[g[1][:3].lower()], int(g[2])
    else:
        mo, d, y = MONTHS[g[0][:3].lower()], int(g[1]), int(g[2])
    return date(y, mo, d)


def find_dates(text: str):
    """All explicit dates in text as (start, end, date), in order; invalid dates are skipped."""
    found, taken = [], []
    for kind, pat in DATE_PATTERNS:
        for m in pat.finditer(text):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            try:
                found.append((m.start(), m.end(), _to_date(kind, m)))
                taken.append((m.start(), m.end()))
            except ValueError:
                taken.append((m.start(), m.end()))
    return sorted(found)


def _has_invalid_date(text: str) -> bool:
    return any(pat.search(text) for _, pat in DATE_PATTERNS) and not find_dates(text)


def normalize_time(sentence: str, doc_time):
    """-> (date|None, certainty). Never fabricates: no justified date -> (None, "uncertain")."""
    ds = find_dates(sentence)
    if ds:
        return ds[0][2], "exact"
    if _has_invalid_date(sentence):
        return None, "uncertain"
    m = REL.search(sentence)
    if m:
        if doc_time is None:
            return None, "uncertain"
        n, unit = int(m.group(1)), m.group(2).lower()
        return doc_time - timedelta(days=n * UNIT[unit]), "relative"
    if doc_time is None:
        return None, "uncertain"
    return doc_time, "doc-time"


def dedup_sentences(notes):
    """Drop copied-forward sentences: keep first occurrence by normalized text (notes sorted by time)."""
    seen, out = set(), []
    for n in sorted(notes, key=lambda x: x.charttime):
        for st, en, s in split_sentences(n.text):
            key = re.sub(r"\W+", " ", re.sub(r"^history:\s*", "", s.lower())).strip()  # drop section label
            if key in seen:
                continue
            seen.add(key)
            out.append((n, st, en, s))
    return out


def extract_events(notes, dedup: bool = True):
    units = (dedup_sentences(notes) if dedup else
             [(n, st, en, s) for n in sorted(notes, key=lambda x: x.charttime)
              for st, en, s in split_sentences(n.text)])
    events, i = [], 0
    for n, st, en, s in units:
        low = s.lower()
        concept = next((c for c in CONCEPTS_BY_LEN if c in low), None)
        if concept is None:
            continue
        etype, _ = LEXICON[concept]
        change = next((v for cue, v in CHANGE_CUES if cue in low), "mentioned")
        if change in ("improved", "worsened"):
            etype = "OUTCOME"
        t, cert = normalize_time(s, n.charttime)
        i += 1
        events.append(Event(f"E{i}", t, cert, etype, concept, change, None, n.note_id, (st, en), s))
    return events


def link_episodes(events):
    """Group repeated mentions of the same concept into one episode (concept-string linking)."""
    ids = {}
    for e in events:
        e.episode_id = ids.setdefault(e.concept, f"EP{len(ids) + 1}")
    return events
