"""§14: temporal normalisation (grounded time phrase + deterministic rules; uncertainty is kept, never filled in).

Stage file (run by every pipeline through common/runner.py, in one shared namespace with the other stages).
Uses: FACTS, NOTES, NOTE_AVAIL, NOTE_CHART, ENCOUNTERS
Defines: parse_any_date, parse_time_expression, normalize_fact_time, TIMES, TEMPORAL_STATS, MONTHS, DATE_ANY_RE
"""

# ## 14. Temporal normalisation (LLM-quoted phrase + deterministic rules; uncertainty is kept, never filled in)
#
# The model only *quotes* the time phrase; deterministic rules turn it into a time interval `[time_lb, time_ub]` (either end may be unknown), a precision and a **basis** that says how the time was obtained. MIMIC-IV-Note has no admission dates and redacts most dates in the text, so most times can only be bounded.
#
# **Anchors used, and the assumptions behind them.**
# * Note timestamps: radiology `charttime` = exam time; discharge-summary `charttime` = the discharge date. Assumption: a discharge summary is not charted before its admission began.
# * Admission start is unknown. It is **not** taken from the encounter's earliest note: an ED radiograph can carry the `hadm_id` yet precede the formal admission, so that anchor would not give a valid bound. The only bounds used are: the admission began after the patient's previous discharge (non-overlapping admissions) and no later than this discharge.
# * Relative phrases in weeks/months/years are approximate ("2 months" ≈ 60 days); half a unit of slack is added so bounds stay valid.
#
# | Phrase or situation | Precision | Basis | Interval |
# |---|---|---|---|
# | explicit date / month-year / "in 2150" | DAY / MONTH / YEAR | EXPLICIT_DATE | the stated date or period |
# | radiology finding/impression without a phrase | DAY | NOTE_TIMESTAMP | exam date (observed on this exam) |
# | discharge medication list, "on/at discharge" | DAY | NOTE_TIMESTAMP | discharge date |
# | "N days ago" in a radiology report | DAY | COMPUTED_FROM_TIMESTAMP | exam − N |
# | "N weeks/months/years ago" in a radiology report | APPROXIMATE | COMPUTED_FROM_TIMESTAMP | exam − N ± half a unit |
# | "N days prior to admission", "N days of …", HPI/CC "… ago" | BOUNDED | CONSERVATIVE_BOUND | [previous discharge − N, this discharge − N] (slack for weeks+) |
# | "hospital day N", "POD N", "on admission"; hospital course, exam, labs, procedures without a phrase | ENCOUNTER | ENCOUNTER_INTERVAL | [previous discharge, this discharge] |
# | discharge diagnoses, medications on admission, allergies, chief complaint, condition; radiology indication | BOUNDED | DOCUMENTED_AS_PRESENT | [unknown, note date]: present by then, onset unknown |
# | past/family/social history, HPI without a phrase, redacted phrases ("in ___"), anything else | UNKNOWN | UNKNOWN | no dates (abstain) |
#
# History mentioned inside a radiology report or a hospital course gets no date from the note: HISTORICAL and FAMILY_HISTORY facts are UNKNOWN unless their own phrase gives a date.
#
# **Only grounded, attached phrases are normalised.** The model's phrase reaches this step only if §13 found it in the evidence sentence within the fact's attachment window; an invented phrase ("2 months ago" when the note says nothing of the kind) or a phrase belonging to another event in the sentence was already removed. When the model quoted no phrase, a phrase is taken from the note only from the same attachment window, never from elsewhere in the sentence.

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "a": 1, "an": 1}
UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}
UNIT_SLACK = {"day": 0, "week": 4, "month": 15, "year": 183}
DATE_ANY_RE = re.compile(r"(\d{4}-\d{2}-\d{2})|(\d{1,2}/\d{1,2}/\d{4})|((?:%s)\s+\d{1,2},\s*\d{4})" % "|".join(MONTHS))
IN_HOSPITAL_SECTIONS = {"COURSE", "EXAM", "LABS", "PROCEDURES"}
PRESENT_BY_SECTIONS = {"DIAGNOSES", "MEDS_ADMISSION", "ALLERGIES", "CC", "CONDITION", "INDICATION"}
RR_OBSERVED_SECTIONS = {"FINDINGS", "IMPRESSION", "RAD_EXAM", "BODY", "HEADER"}

def _d(s):
    try:
        return date.fromisoformat(str(s)[:10]) if s else None
    except Exception:
        return None

def parse_any_date(s):
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%B %d, %Y", "%B %d %Y"):
        try:
            return datetime.strptime(s.strip(), fmt).date()
        except Exception:
            pass
    return None

PREV_DISCHARGE = {}
for pid, g in ENCOUNTERS[ENCOUNTERS.n_discharge > 0].sort_values("discharge_time").groupby("patient_id"):
    prev = None
    for r in g.itertuples():
        PREV_DISCHARGE[r.encounter_id] = prev; prev = str(r.discharge_time)[:10]

def _t(lb, ub, precision, basis, anchor):
    return {"lb": lb, "ub": ub, "precision": precision, "basis": basis, "anchor": anchor}

UNKNOWN_TIME = _t(None, None, "UNKNOWN", "UNKNOWN", None)

def parse_time_expression(expr, section, note_type, doc, prev_discharge):
    """expr: quoted phrase; doc: the note's date (exam date / discharge date); prev_discharge: the patient's previous discharge
    date or None. Returns a time dict, or None when the phrase is not understood."""
    if not expr:
        return None
    e = expr.strip()
    if "___" in e:
        return _t(None, None, "UNKNOWN", "UNKNOWN", "redacted")
    m = DATE_ANY_RE.search(e)
    if m and parse_any_date(m.group(0)):
        d = parse_any_date(m.group(0)); return _t(d, d, "DAY", "EXPLICIT_DATE", "stated date")
    m = re.search(r"\b(%s)\s+(\d{4})\b" % "|".join(MONTHS), e)
    if m:
        y, mo = int(m.group(2)), MONTHS.index(m.group(1)) + 1
        return _t(date(y, mo, 1), date(y + (mo == 12), mo % 12 + 1, 1) - timedelta(days=1), "MONTH", "EXPLICIT_DATE", "stated month")
    m = re.search(r"\bin\s+(\d{4})\b", e)
    if m:
        y = int(m.group(1)); return _t(date(y, 1, 1), date(y, 12, 31), "YEAR", "EXPLICIT_DATE", "stated year")
    if note_type == "DS" and re.search(r"hospital day|HD\s?#?\s?\d|POD\s?#?\s?\d|postoperative day|on admission|at admission|upon admission", e, re.I):
        return _t(prev_discharge, doc, "ENCOUNTER", "ENCOUNTER_INTERVAL", "during this admission (start date unavailable)")
    if re.search(r"\b(on|at) discharge\b", e, re.I) and note_type == "DS":
        return _t(doc, doc, "DAY", "NOTE_TIMESTAMP", "discharge date")
    m = re.search(r"\b(\d+|%s)\s+(day|week|month|year)s?\s*(prior to admission|before admission|before presentation|ago|of)?" % "|".join(WORDNUM), e, re.I)
    rel_word = re.search(r"\b(yesterday|today|this morning|overnight)\b", e, re.I)
    if not (m or rel_word) or doc is None:
        return None
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else WORDNUM[m.group(1).lower()]
        unit = m.group(2).lower(); days = n * UNIT_DAYS[unit]; slack = UNIT_SLACK[unit]; kind = (m.group(3) or "").lower()
    else:
        days = 1 if rel_word.group(1).lower() == "yesterday" else 0; slack = 0; kind = "ago"
    if note_type == "RR":
        c = doc - timedelta(days=days)
        if slack == 0:
            return _t(c, c, "DAY", "COMPUTED_FROM_TIMESTAMP", "relative to exam time")
        return _t(c - timedelta(days=slack), c + timedelta(days=slack), "APPROXIMATE", "COMPUTED_FROM_TIMESTAMP", "relative to exam time (approximate)")
    if "admission" in kind or "presentation" in kind or (section in ("HPI", "CC") and kind in ("ago", "of", "")):
        lb = _d(prev_discharge) - timedelta(days=days + slack) if prev_discharge else None
        return _t(lb, doc - timedelta(days=max(0, days - slack)), "BOUNDED", "CONSERVATIVE_BOUND",
                  "admission start unknown: between previous discharge and this discharge")
    if kind == "ago":
        return _t(None, doc - timedelta(days=max(0, days - slack)), "BOUNDED", "CONSERVATIVE_BOUND", "relative to note date (writing time uncertain)")
    return None

def normalize_fact_time(f):
    doc = _d(f["document_time"]); enc = f["encounter_id"]
    prev = _d(PREV_DISCHARGE.get(enc)) if f["note_type"] == "DS" else None
    historical = f["assertion"] in ("HISTORICAL", "FAMILY_HISTORY")
    expr = f.get("time_expression")
    if (not expr and f.get("span_start") is not None and f["extraction_method"] != "regex_lab" and not historical):
        # fallback: a time phrase the model did not quote, taken ONLY from the fact's own attachment window (never the whole sentence)
        sent = sentence_around(NOTE_TEXT[f["note_id"]], f["span_start"], f["span_end"])
        cpos, cend = find_concept(sent, f["concept"], f["normalized_concept"])
        m = None
        if cpos >= 0:
            wa, wb = time_window(sent, cpos, cend, canonical=f["normalized_concept"])
            m = TIME_RE.search(sent[wa:wb])
        expr = m.group(0) if m else None
    r = parse_time_expression(expr, f["section"], f["note_type"], doc, prev.isoformat() if prev else None) if expr else None
    if r is not None and historical and r["basis"] not in ("EXPLICIT_DATE",) and r["precision"] != "BOUNDED":
        r = None                                   # history only takes a stated date or a bound, never an encounter/note date
    if r is None:
        sec, nt = f["section"], f["note_type"]
        if historical:
            r = UNKNOWN_TIME
        elif nt == "RR" and sec in RR_OBSERVED_SECTIONS:
            r = _t(doc, doc, "DAY", "NOTE_TIMESTAMP", "observed on this exam")
        elif nt == "RR":
            r = _t(None, doc, "BOUNDED", "DOCUMENTED_AS_PRESENT", "documented at exam time; onset unknown")
        elif sec in ("MEDS_DISCHARGE", "INSTRUCTIONS"):
            r = _t(doc, doc, "DAY", "NOTE_TIMESTAMP", "discharge date")
        elif sec in IN_HOSPITAL_SECTIONS:
            r = _t(prev, doc, "ENCOUNTER", "ENCOUNTER_INTERVAL", "during this admission (start date unavailable)")
        elif sec in PRESENT_BY_SECTIONS:
            r = _t(None, doc, "BOUNDED", "DOCUMENTED_AS_PRESENT", "present by this admission; onset unknown")
        else:
            r = UNKNOWN_TIME
    lb, ub = _d(r["lb"]) if isinstance(r["lb"], str) else r["lb"], _d(r["ub"]) if isinstance(r["ub"], str) else r["ub"]
    iso = lambda x: x.isoformat() if x else None
    exact = r["precision"] == "DAY"
    return {"event_start": iso(lb) if exact or r["precision"] in ("MONTH", "YEAR", "APPROXIMATE") else None,
            "event_end": iso(ub) if r["precision"] != "UNKNOWN" else None,
            "time_precision": r["precision"], "time_basis": r["basis"], "time_anchor": r["anchor"],
            "time_lb": iso(lb), "time_ub": iso(ub), "time_expression_used": expr}

def _nn(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x

TIME_COLS = ["fact_id", "event_start", "event_end", "time_precision", "time_basis", "time_anchor", "time_lb", "time_ub", "time_expression_used"]
def _temporal_step():
    rows = [{"fact_id": f["fact_id"], **normalize_fact_time(f)} for f in FACTS]
    return {"times": pd.DataFrame(rows, columns=TIME_COLS)}

TIMES = run_step("14_temporal", {"rules": "mimic-v3"}, ["13_extraction"], _temporal_step)["times"]
for r in TIMES.to_dict("records"):
    FACT_BY_ID[r["fact_id"]].update({k: _nn(v) for k, v in r.items() if k != "fact_id"})
_bad = [f for f in FACTS if f.get("time_precision") == "UNKNOWN" and (f.get("time_lb") or f.get("time_ub"))]
assert not _bad, "an UNKNOWN time was given a date"
assert not [f for f in FACTS if f["assertion"] in ("HISTORICAL", "FAMILY_HISTORY") and f.get("time_basis") in ("NOTE_TIMESTAMP", "ENCOUNTER_INTERVAL")], \
    "history dated from the note"
assert not [f for f in FACTS if f.get("time_lb") and f.get("time_ub") and f["time_lb"] > f["time_ub"]], "inverted time bounds"
_after = sum(1 for f in FACTS if f.get("time_lb") and f["time_lb"] > str(f["available_at"])[:10])
TEMPORAL_STATS = {"precision": TIMES.time_precision.value_counts().to_dict(), "basis": TIMES.time_basis.value_counts().to_dict(),
                  "facts_dated_after_their_note_was_available": _after}
_ = (RESULTS_DIR / "temporal_stats.json").write_text(json.dumps(TEMPORAL_STATS, indent=1))
print(json.dumps(TEMPORAL_STATS, indent=1))
