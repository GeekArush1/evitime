"""Core data structures. An event is e = (t, gamma, y, x, delta, v, s, p) as in the proposal."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

EVENT_TYPES = ("PROBLEM", "INVESTIGATION", "TREATMENT", "OUTCOME")


@dataclass
class Note:
    note_id: str
    subject_id: str
    charttime: date            # document timestamp (MIMIC date-shifted)
    text: str


@dataclass
class Event:
    event_id: str
    time: Optional[date]       # t: normalized time (None if not justified)
    certainty: str             # gamma: "exact" | "relative" | "doc-time" | "unknown"
    type: str                  # y
    concept: str               # x
    change: str                # delta: started/stopped/improved/worsened/diagnosed/obtained
    value: Optional[str]       # v
    source_note: str           # s
    evidence_span: tuple       # p: (char_start, char_end) in the source note
    evidence_text: str = ""
    episode_id: Optional[str] = None


@dataclass
class Query:
    text: str                  # current-encounter context q
    time: date                 # encounter time (for recency)


@dataclass
class PatientCase:
    subject_id: str
    notes: list                # history notes (excludes the current encounter)
    query: Query
    gold_events: list = field(default_factory=list)      # list[dict] concept,type,date
    gold_relevant: list = field(default_factory=list)    # subset relevant to query
