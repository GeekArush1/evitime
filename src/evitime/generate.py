"""Stage 5-6: evidence-constrained generation and claim-evidence verification.
Default generator is deterministic/template-based (no LLM). `LLMGenerator` is the plug-in point for
an open-weight instruction model that must emit '[E#]' citations."""
from __future__ import annotations
import re


def timeline_lines(events):
    ev = sorted(events, key=lambda e: (e.time, e.event_id))
    return [f"{e.time.isoformat()}: {e.concept} {e.change} [{e.event_id}]" for e in ev]


def template_summary(events):
    """Problem-oriented synopsis. Every sentence cites event ids."""
    by_type = {}
    for e in sorted(events, key=lambda e: e.time):
        by_type.setdefault(e.type, []).append(e)
    names = {"PROBLEM": "Problems", "INVESTIGATION": "Investigations",
             "TREATMENT": "Treatments", "OUTCOME": "Outcomes"}
    out = []
    for t in ("PROBLEM", "INVESTIGATION", "TREATMENT", "OUTCOME"):
        for e in by_type.get(t, []):
            out.append(f"{names[t][:-1]}: {e.concept} {e.change} on {e.time.isoformat()} [{e.event_id}].")
    return out


class LLMGenerator:  # pragma: no cover - interface only for now
    def __init__(self, model_name="Qwen/Qwen2.5-1.5B-Instruct"):
        self.model_name = model_name

    def __call__(self, events):
        raise NotImplementedError("wire up transformers pipeline; prompt must forbid uncited claims")


CITE = re.compile(r"\[(E\d+(?:\s*,\s*E\d+)*)\]")


def verify_claims(claims, events):
    """Split claims -> check each cited event supports it (concept AND change AND date mentioned).
    Returns list of (claim, supported:bool, reason)."""
    by_id = {e.event_id: e for e in events}
    out = []
    for c in claims:
        m = CITE.search(c)
        if not m:
            out.append((c, False, "no citation")); continue
        ids = [x.strip() for x in m.group(1).split(",")]
        low = c.lower()
        ok = False
        for i in ids:
            e = by_id.get(i)
            if e and e.concept in low and e.change in low and e.time.isoformat() in low:
                ok = True
        out.append((c, ok, "supported" if ok else "cited event does not support claim"))
    return out
