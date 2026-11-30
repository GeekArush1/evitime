"""Claim verification. StrictVerifier is the default; an LLM judge can be added behind get_verifier()."""
from __future__ import annotations
import re
from typing import Protocol
from evitime.extract import find_dates

CITE = re.compile(r"\[(E[0-9a-f]{12}(?:\s*,\s*E[0-9a-f]{12})*)\]")


def cited_ids(sentence: str) -> list[str]:
    return [x.strip()[1:] for m in CITE.finditer(sentence) for x in m.group(1).split(",")]


class Verifier(Protocol):
    name: str

    def verify(self, sentence: str, cited: list[dict]) -> tuple[bool, str]: ...


def _words(s: str) -> str:
    return " " + " ".join(w[:-1] if len(w) > 3 and w.endswith("s") else w
                          for w in re.sub(r"[^\w]+", " ", s.lower()).split()) + " "


DATED = ("exact", "relative")
FORM = re.compile(r"^(?P<body>.+?)\s*\[E(?P<id>[0-9a-f]{12})\]\s*\.?$")
ON_DATE = re.compile(r"^(?P<rest>.+?)\s+on\s+(?P<date>\d{2}/\d{2}/\d{4})\.?$")


class StrictVerifier:
    """A sentence passes only in the exact form '<concept> <change>[ on dd/mm/yyyy] [E<id>].' where the
    concept, change and date are the cited event's own. Anything else (negation, other wording,
    partial or relative dates, several citations) is rejected."""
    name = "strict"

    def verify(self, sentence: str, cited: list[dict]) -> tuple[bool, str]:
        ids = cited_ids(sentence)
        if not ids:
            return False, "no citation"
        m = FORM.match(sentence.strip())
        if not m or len(ids) != 1:
            return False, "not in the required sentence form"
        e = {x["id"]: x for x in cited}.get(m.group("id"))
        if e is None:
            return False, "unknown event"
        body = m.group("body").strip().rstrip(".")
        dm = ON_DATE.match(body)
        if dm:
            stated = find_dates(dm.group("date"))
            if not stated or e.get("certainty") not in DATED or stated[0][2].isoformat() != e.get("time"):
                return False, "stated date does not match the cited event"
            body = dm.group("rest")
        if _words(body) != _words(f"{e['concept']} {e.get('change') or ''}"):
            return False, "sentence does not state the cited event"
        return True, "ok"


VERIFIERS = {"strict": StrictVerifier}


def get_verifier(name: str) -> Verifier:
    if name not in VERIFIERS:
        raise ValueError(f"unknown verifier '{name}'; available: {sorted(VERIFIERS)}")
    return VERIFIERS[name]()
