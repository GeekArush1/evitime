"""Find a report's own date in its header. The uploader confirms it; upload time is never used."""
from __future__ import annotations
import re
from evitime.extract import find_dates

LABELS = [r"date\s+of\s+admit", r"date\s+of\s+admission", r"study\s+date", r"(?<![a-z])date\s*:", r"nurse\s+order\s+for"]


def parse_report_date(text: str):
    head = text[:3000]
    for label in LABELS:
        for m in re.finditer(label, head, re.I):
            ds = find_dates(head[m.end():m.end() + 40])
            if ds:
                return ds[0][2]
    return None
