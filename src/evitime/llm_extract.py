"""LLM event extractor (drop-in replacement for rule-based `extract_events`).

Prompts an instruction-tuned open-weight model once per note. The model returns JSON events; dates are
resolved by the model from the note date (tests relative-time reasoning). Concepts are chosen from a
fixed vocabulary for now so outputs score against the synthetic gold; free-text concepts need a
normalisation step before real MIMIC runs."""
from __future__ import annotations
import json, re
from datetime import date
from .extract import dedup_sentences
from .lexicon import LEXICON
from .schema import Event

CONCEPTS = sorted(LEXICON)
PROMPT = """You extract clinical events from one hospital note.
Note date: {note_date}
Allowed concepts: {concepts}
Allowed types: PROBLEM, INVESTIGATION, TREATMENT, OUTCOME
Allowed change values: diagnosed, started, stopped, improved, worsened, obtained
Rules:
- One event per sentence that mentions an allowed concept; skip all other sentences.
- "date" is when the event happened, as YYYY-MM-DD. Resolve relative expressions such as "2 weeks ago" from the note date. If no time is given use the note date.
- "improved"/"worsened" about a problem is type OUTCOME.
- "evidence" is the exact sentence copied from the note.
Return ONLY a JSON list of objects with keys concept, type, change, date, evidence.

Note:
{text}
"""


class HFExtractor:
    def __init__(self, model_path, max_new_tokens=700):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto")
        self.max_new = max_new_tokens

    def generate(self, prompt: str) -> str:
        msgs = [{"role": "user", "content": prompt}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self.model.device)
        out = self.model.generate(ids, max_new_tokens=self.max_new, do_sample=False)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def parse_events_json(raw: str):
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group())
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict)]


def llm_extract_events(notes, generate, dedup: bool = True):
    """`generate` is any callable str->str (HFExtractor.generate, or a stub in tests)."""
    units = dedup_sentences(notes) if dedup else None
    by_note = {}
    for n, st, en, s in units:
        by_note.setdefault(n.note_id, (n, []))[1].append((st, en, s))
    events, i = [], 0
    for n, sents in by_note.values():
        text = "\n".join(s for _, _, s in sents)
        raw = generate(PROMPT.format(note_date=n.charttime.isoformat(), concepts=", ".join(CONCEPTS), text=text))
        for d in parse_events_json(raw):
            concept = str(d.get("concept", "")).lower().strip()
            etype = str(d.get("type", "")).upper().strip()
            if concept not in LEXICON or etype not in ("PROBLEM", "INVESTIGATION", "TREATMENT", "OUTCOME"):
                continue  # drop out-of-vocabulary / malformed events
            try:
                t = date.fromisoformat(str(d.get("date")))
                cert = "llm"
            except ValueError:
                t, cert = n.charttime, "doc-time"
            ev_text = str(d.get("evidence", ""))
            pos = n.text.find(ev_text) if ev_text else -1
            span = (pos, pos + len(ev_text)) if pos >= 0 else (-1, -1)  # -1: evidence not found verbatim
            i += 1
            events.append(Event(f"E{i}", t, cert, etype, concept, str(d.get("change", "mentioned")).lower(),
                                None, n.note_id, span, ev_text))
    return events
