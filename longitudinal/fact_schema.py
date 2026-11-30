"""§8-§9: atomic fact schema, missingness semantics, clinical lexicon and the source checks used to validate every fact.

Stage file (run by every pipeline through common/runner.py, in one shared namespace with the other stages; the summarization
and evaluation pipelines reload the extraction results from checkpoints).
Uses: CONFIG, NOTE_TEXT, SENTS, section_at
Defines: EVENT_TYPES, ASSERTIONS, ACTIONS, STATUS, CLINICAL_LEXICON, SYN_PATTERNS, normalize_concept, norm_value,
         ACTION_CUE_RE, concept_mentions, attribute_segment, time_window, find_phrase, check_semantics, validate_fact
"""

# ## 8. Atomic fact schema and missingness semantics
#
# A **mention** is one extracted fact with an exact evidence span. An **event** (§15) groups mentions of the same clinical occurrence, e.g. a copied-forward history line, and keeps every source pointer.
#
# | Field | Values |
# |---|---|
# | `event_type` | PROBLEM, SYMPTOM, FINDING, MEDICATION, INVESTIGATION, PROCEDURE, TREATMENT, OUTCOME, ALLERGY |
# | `assertion` | AFFIRMED, NEGATED, POSSIBLE, HISTORICAL, FAMILY_HISTORY, CONDITIONAL |
# | `experiencer` | PATIENT, FAMILY, OTHER |
# | `action` | DIAGNOSED, OBSERVED, ORDERED, RESULTED, PRESCRIBED, STARTED, CONTINUED, CHANGED, STOPPED, HELD, RESTARTED, RESOLVED, IMPROVED, WORSENED, PERFORMED, OTHER |
# | medication attributes | `strength`, `dose`, `frequency`, `route`, `duration`, `indication` |
# | investigation attributes | `value`, `unit` (+ `flags`, e.g. abnormal) |
# | attribute status | **DOCUMENTED** · **NOT_DOCUMENTED** (absent from the source) · **EXPLICIT_UNKNOWN** (source says unknown) · **AMBIGUOUS** · **CONFLICTING** (mentions disagree) · **REDACTED** (de-identification placeholder `___`) · **NOT_APPLICABLE** · EXTRACTION_FAILURE (the model gave a value that is not in the source; the value is discarded and kept only as `raw_value` for audit) |
# | time | `time_expression` (quoted), `event_start`, `event_end`, `time_lb`, `time_ub`, `time_precision` ∈ DAY, APPROXIMATE, MONTH, YEAR, ENCOUNTER, BOUNDED, UNKNOWN; `time_basis` ∈ EXPLICIT_DATE, NOTE_TIMESTAMP, COMPUTED_FROM_TIMESTAMP, ENCOUNTER_INTERVAL, CONSERVATIVE_BOUND, DOCUMENTED_AS_PRESENT, UNKNOWN (§14); `time_anchor`, `document_time`, `available_at` |
# | provenance | `patient_id`, `note_id`, `encounter_id`, `fact_id`, `span_start`, `span_end`, `span_status`, `section`, `extraction_method`, `review_flags`, `quarantine` (reasons a fact failed a hard source check; such facts are held out of the pipeline) |
#
# **Strength vs dose convention.** The amount written with the drug name is recorded as **strength** ("Paracetamol 750 mg was prescribed" → strength 750 mg, dose NOT_DOCUMENTED). Dose is recorded only when a per-administration amount is stated ("take 2 tablets", "20 units"). MIMIC medication lists such as "Furosemide 40 mg PO DAILY" are therefore stored as strength 40 mg with dose not separately stated. This is a deliberate conservative convention: it never claims more than the text says.

EVENT_TYPES = ["PROBLEM", "SYMPTOM", "FINDING", "MEDICATION", "INVESTIGATION", "PROCEDURE", "TREATMENT", "OUTCOME", "ALLERGY"]
ASSERTIONS = ["AFFIRMED", "NEGATED", "POSSIBLE", "HISTORICAL", "FAMILY_HISTORY", "CONDITIONAL"]
EXPERIENCERS = ["PATIENT", "FAMILY", "OTHER"]
ACTIONS = ["DIAGNOSED", "OBSERVED", "ORDERED", "RESULTED", "PRESCRIBED", "STARTED", "CONTINUED", "CHANGED", "STOPPED", "HELD",
           "RESTARTED", "RESOLVED", "IMPROVED", "WORSENED", "PERFORMED", "OTHER"]
STATUS = ["DOCUMENTED", "NOT_DOCUMENTED", "EXPLICIT_UNKNOWN", "AMBIGUOUS", "CONFLICTING", "REDACTED", "NOT_APPLICABLE", "EXTRACTION_FAILURE"]
MISSING_LIKE = {"NOT_DOCUMENTED", "EXPLICIT_UNKNOWN", "EXTRACTION_FAILURE", "REDACTED"}
ATTR_SLOTS_MED = ["strength", "dose", "frequency", "route", "duration", "indication"]
ATTR_SLOTS_LAB = ["value", "unit"]
TYPE_ALIASES = {"DIAGNOSIS": "PROBLEM", "CONDITION": "PROBLEM", "DISEASE": "PROBLEM", "DRUG": "MEDICATION", "MED": "MEDICATION",
                "LAB": "INVESTIGATION", "TEST": "INVESTIGATION", "IMAGING": "INVESTIGATION", "SIGN": "FINDING", "SURGERY": "PROCEDURE",
                "THERAPY": "TREATMENT", "INTERVENTION": "TREATMENT"}
ASSERT_ALIASES = {"PRESENT": "AFFIRMED", "POSITIVE": "AFFIRMED", "ABSENT": "NEGATED", "NEGATIVE": "NEGATED", "UNCERTAIN": "POSSIBLE",
                  "SUSPECTED": "POSSIBLE", "HYPOTHETICAL": "CONDITIONAL", "FAMILY": "FAMILY_HISTORY", "HISTORY": "HISTORICAL", "PAST": "HISTORICAL"}
STATUS_ALIASES = {"PRESENT": "DOCUMENTED", "MISSING": "NOT_DOCUMENTED", "ABSENT": "NOT_DOCUMENTED", "NOT_STATED": "NOT_DOCUMENTED",
                  "NULL": "NOT_DOCUMENTED", "NONE": "NOT_DOCUMENTED", "UNKNOWN": "EXPLICIT_UNKNOWN", "CONFLICT": "CONFLICTING", "NA": "NOT_APPLICABLE"}
ACTION_ALIASES = {"INITIATED": "STARTED", "DISCONTINUED": "STOPPED", "RESUMED": "RESTARTED", "INCREASED": "CHANGED",
                  "DECREASED": "CHANGED", "TITRATED": "CHANGED", "MEASURED": "RESULTED", "GIVEN": "STARTED", "ADMINISTERED": "STARTED"}

FACT_JSON_SCHEMA = {
    "type": "object", "required": ["evidence", "event_type", "concept", "assertion", "action"],
    "properties": {"evidence": {"type": "string"}, "event_type": {"enum": EVENT_TYPES}, "concept": {"type": "string"},
                   "assertion": {"enum": ASSERTIONS}, "experiencer": {"enum": EXPERIENCERS}, "action": {"enum": ACTIONS},
                   "time_expression": {"type": ["string", "null"]}, "reason": {"type": ["string", "null"]},
                   "attributes": {"type": "object", "additionalProperties": {"anyOf": [{"type": ["string", "null"]},
                                  {"type": "object", "properties": {"value": {"type": ["string", "null"]}, "status": {"enum": STATUS}}}]}}}}
_ = (RESULTS_DIR / "fact_json_schema.json").write_text(json.dumps(FACT_JSON_SCHEMA, indent=1))

# ## 9. Clinical lexicon for normalisation
#
# A compact abbreviation/synonym lexicon (common MIMIC abbreviations, brand → generic drug names, lab analyte codes) maps surface forms to a canonical concept, e.g. "HTN" → hypertension, "Lasix" → furosemide, "Hgb" → hemoglobin. Unknown concepts are kept as cleaned text: normalisation never invents a concept. This is a stand-in for UMLS/RxNorm/SNOMED normalisation, which needs separate licensing.

CLINICAL_LEXICON = {
    # problems
    "hypertension": ("PROBLEM", ["htn", "high blood pressure"]), "hyperlipidemia": ("PROBLEM", ["hld", "dyslipidemia", "high cholesterol"]),
    "type 2 diabetes mellitus": ("PROBLEM", ["dm2", "t2dm", "dmii", "niddm", "type 2 diabetes", "diabetes mellitus type 2", "diabetes mellitus", "diabetes", "dm"]),
    "type 1 diabetes mellitus": ("PROBLEM", ["dm1", "t1dm", "iddm", "type 1 diabetes"]),
    "coronary artery disease": ("PROBLEM", ["cad"]), "heart failure": ("PROBLEM", ["chf", "congestive heart failure", "hfref", "hfpef", "systolic heart failure", "diastolic heart failure"]),
    "atrial fibrillation": ("PROBLEM", ["af", "afib", "a-fib", "a fib", "atrial fib", "paroxysmal atrial fibrillation"]),
    "chronic kidney disease": ("PROBLEM", ["ckd"]), "end-stage renal disease": ("PROBLEM", ["esrd"]), "acute kidney injury": ("PROBLEM", ["aki", "arf", "acute renal failure"]),
    "chronic obstructive pulmonary disease": ("PROBLEM", ["copd"]), "asthma": ("PROBLEM", []), "pneumonia": ("PROBLEM", ["pna", "cap", "hap"]),
    "urinary tract infection": ("PROBLEM", ["uti"]), "deep vein thrombosis": ("PROBLEM", ["dvt"]), "pulmonary embolism": ("PROBLEM", ["pe"]),
    "myocardial infarction": ("PROBLEM", ["mi", "nstemi", "stemi", "heart attack"]), "stroke": ("PROBLEM", ["cva", "cerebrovascular accident"]),
    "transient ischemic attack": ("PROBLEM", ["tia"]), "obstructive sleep apnea": ("PROBLEM", ["osa"]),
    "gastroesophageal reflux disease": ("PROBLEM", ["gerd", "reflux"]),
    "gastrointestinal bleed": ("PROBLEM", ["gi bleed", "gib", "ugib", "lgib", "upper gi bleed", "lower gi bleed", "gastrointestinal bleeding"]),
    "cirrhosis": ("PROBLEM", []), "hepatitis c": ("PROBLEM", ["hcv"]), "sepsis": ("PROBLEM", []), "cellulitis": ("PROBLEM", []),
    "anemia": ("PROBLEM", []), "hypothyroidism": ("PROBLEM", []), "depression": ("PROBLEM", ["mdd"]), "anxiety": ("PROBLEM", []),
    "dementia": ("PROBLEM", []), "seizure": ("PROBLEM", ["seizures"]), "delirium": ("PROBLEM", []), "hyponatremia": ("PROBLEM", []),
    "hyperkalemia": ("PROBLEM", []), "encephalopathy": ("PROBLEM", []), "pleural effusion": ("FINDING", ["effusion"]),
    "atelectasis": ("FINDING", []), "pulmonary edema": ("FINDING", []), "benign prostatic hyperplasia": ("PROBLEM", ["bph"]),
    "osteoarthritis": ("PROBLEM", ["oa"]), "alcohol use disorder": ("PROBLEM", ["etoh abuse", "alcohol abuse"]),
    # symptoms
    "chest pain": ("SYMPTOM", ["cp"]), "shortness of breath": ("SYMPTOM", ["sob", "dyspnea", "doe", "dyspnea on exertion"]),
    "fever": ("SYMPTOM", ["fevers", "febrile"]), "nausea": ("SYMPTOM", []), "vomiting": ("SYMPTOM", ["emesis"]),
    "abdominal pain": ("SYMPTOM", []), "diarrhea": ("SYMPTOM", []), "cough": ("SYMPTOM", []), "headache": ("SYMPTOM", []),
    "dizziness": ("SYMPTOM", []), "syncope": ("SYMPTOM", []), "edema": ("SYMPTOM", ["leg swelling", "lower extremity edema", "le edema"]),
    "fatigue": ("SYMPTOM", []), "weakness": ("SYMPTOM", []), "confusion": ("SYMPTOM", ["altered mental status", "ams"]),
    "melena": ("SYMPTOM", ["black stools"]), "hematochezia": ("SYMPTOM", ["brbpr"]), "hematemesis": ("SYMPTOM", []), "palpitations": ("SYMPTOM", []),
    # medications (generic <- brand/abbreviation)
    "aspirin": ("MEDICATION", ["asa"]), "atorvastatin": ("MEDICATION", ["lipitor"]), "simvastatin": ("MEDICATION", ["zocor"]),
    "metoprolol": ("MEDICATION", ["metoprolol tartrate", "metoprolol succinate", "metoprolol succinate xl", "lopressor", "toprol", "toprol xl"]),
    "carvedilol": ("MEDICATION", ["coreg"]), "lisinopril": ("MEDICATION", []), "losartan": ("MEDICATION", ["cozaar"]),
    "amlodipine": ("MEDICATION", ["norvasc"]), "furosemide": ("MEDICATION", ["lasix"]), "hydrochlorothiazide": ("MEDICATION", ["hctz"]),
    "spironolactone": ("MEDICATION", []), "warfarin": ("MEDICATION", ["coumadin"]), "apixaban": ("MEDICATION", ["eliquis"]),
    "rivaroxaban": ("MEDICATION", ["xarelto"]), "heparin": ("MEDICATION", []), "enoxaparin": ("MEDICATION", ["lovenox"]),
    "clopidogrel": ("MEDICATION", ["plavix"]), "insulin glargine": ("MEDICATION", ["glargine", "lantus"]),
    "insulin lispro": ("MEDICATION", ["lispro", "humalog"]), "insulin": ("MEDICATION", []), "metformin": ("MEDICATION", ["glucophage"]),
    "levothyroxine": ("MEDICATION", ["synthroid", "levothyroxine sodium"]), "omeprazole": ("MEDICATION", ["prilosec"]), "pantoprazole": ("MEDICATION", ["protonix"]),
    "acetaminophen": ("MEDICATION", ["paracetamol", "tylenol", "apap"]), "oxycodone": ("MEDICATION", []), "morphine": ("MEDICATION", []),
    "hydromorphone": ("MEDICATION", ["dilaudid"]), "gabapentin": ("MEDICATION", ["neurontin"]), "prednisone": ("MEDICATION", []),
    "albuterol": ("MEDICATION", []), "vancomycin": ("MEDICATION", ["vanc"]), "piperacillin-tazobactam": ("MEDICATION", ["zosyn", "pip-tazo"]),
    "ceftriaxone": ("MEDICATION", ["rocephin"]), "cefepime": ("MEDICATION", []), "ciprofloxacin": ("MEDICATION", ["cipro"]),
    "levofloxacin": ("MEDICATION", ["levaquin"]), "azithromycin": ("MEDICATION", ["zithromax"]), "metronidazole": ("MEDICATION", ["flagyl"]),
    "docusate": ("MEDICATION", ["colace"]), "senna": ("MEDICATION", []), "polyethylene glycol": ("MEDICATION", ["miralax"]),
    "ondansetron": ("MEDICATION", ["zofran"]), "lorazepam": ("MEDICATION", ["ativan"]), "quetiapine": ("MEDICATION", ["seroquel"]),
    "sertraline": ("MEDICATION", ["zoloft"]), "tamsulosin": ("MEDICATION", ["flomax"]), "potassium chloride": ("MEDICATION", ["kcl"]),
    "nitroglycerin": ("MEDICATION", ["ntg"]), "digoxin": ("MEDICATION", []), "amiodarone": ("MEDICATION", []), "diltiazem": ("MEDICATION", []),
    "hydralazine": ("MEDICATION", []),
    # investigations (incl. MIMIC lab codes)
    "hemoglobin": ("INVESTIGATION", ["hgb", "hb"]), "hematocrit": ("INVESTIGATION", ["hct"]), "white blood cell count": ("INVESTIGATION", ["wbc"]),
    "platelet count": ("INVESTIGATION", ["plt", "plt ct", "platelets"]), "creatinine": ("INVESTIGATION", ["cr", "creat"]),
    "blood urea nitrogen": ("INVESTIGATION", ["bun", "urean"]), "sodium": ("INVESTIGATION", ["na"]), "potassium": ("INVESTIGATION", ["k"]),
    "chloride": ("INVESTIGATION", ["cl"]), "bicarbonate": ("INVESTIGATION", ["hco3"]), "anion gap": ("INVESTIGATION", ["angap"]),
    "glucose": ("INVESTIGATION", []), "troponin t": ("INVESTIGATION", ["ctropnt", "trop", "troponin"]), "lactate": ("INVESTIGATION", []),
    "inr": ("INVESTIGATION", ["inr(pt)"]), "nt-probnp": ("INVESTIGATION", ["probnp", "ntprobnp", "bnp"]),
    "hemoglobin a1c": ("INVESTIGATION", ["hba1c", "a1c"]), "albumin": ("INVESTIGATION", []), "total bilirubin": ("INVESTIGATION", ["totbili", "tbili"]),
    "alt": ("INVESTIGATION", []), "ast": ("INVESTIGATION", []), "alkaline phosphatase": ("INVESTIGATION", ["alkphos"]),
    "lipase": ("INVESTIGATION", []), "tsh": ("INVESTIGATION", []), "magnesium": ("INVESTIGATION", ["mg"]), "phosphate": ("INVESTIGATION", ["phos"]),
    "calcium": ("INVESTIGATION", ["ca", "calcium total"]), "ejection fraction": ("INVESTIGATION", ["ef", "lvef"]),
    "chest x-ray": ("INVESTIGATION", ["cxr", "chest radiograph"]), "ct": ("INVESTIGATION", ["ct scan", "cat scan"]),
    "mri": ("INVESTIGATION", []), "echocardiogram": ("INVESTIGATION", ["echo", "tte", "tee"]), "electrocardiogram": ("INVESTIGATION", ["ekg", "ecg"]),
    "ultrasound": ("INVESTIGATION", ["us"]), "urinalysis": ("INVESTIGATION", ["ua"]), "blood culture": ("INVESTIGATION", ["blood cultures", "bcx"]),
    "urine culture": ("INVESTIGATION", ["ucx"]),
    # procedures / treatments
    "colonoscopy": ("PROCEDURE", []), "upper endoscopy": ("PROCEDURE", ["egd", "esophagogastroduodenoscopy"]),
    "cardiac catheterization": ("PROCEDURE", ["cardiac cath", "cath", "left heart catheterization"]), "pci": ("PROCEDURE", ["percutaneous coronary intervention"]),
    "cabg": ("PROCEDURE", ["coronary artery bypass graft"]), "intubation": ("PROCEDURE", []), "thoracentesis": ("PROCEDURE", []),
    "paracentesis": ("PROCEDURE", []), "hemodialysis": ("TREATMENT", ["hd", "dialysis"]), "blood transfusion": ("TREATMENT", ["transfusion", "prbc"]),
}
SYN2CANON = {}
for _c, (_t, _syns) in CLINICAL_LEXICON.items():
    SYN2CANON[_c] = _c
    for _s in _syns:
        SYN2CANON.setdefault(_s, _c)
ABBREV_RENDER = {"hb": "Hb", "hgb": "Hgb", "cr": "Cr", "na": "Na", "k": "K", "mg": "Mg", "ca": "Ca", "cl": "Cl", "hct": "Hct", "plt": "Plt"}

def _syn_patterns():
    pats = []
    for alias, canon in SYN2CANON.items():
        if len(alias) <= 3:   # short abbreviations: case-sensitive (HTN, Hb), never inside a unit like K/uL or mg
            if alias in ("mg", "ca", "us", "k", "pe", "cap", "cp", "ua", "hd", "dm", "oa", "ef", "cl", "na"):
                forms = re.escape(alias.upper()) if alias not in ABBREV_RENDER else "|".join({re.escape(alias.upper()), re.escape(ABBREV_RENDER[alias])})
            else:
                forms = "|".join(sorted({re.escape(alias.upper()), re.escape(alias.capitalize()), re.escape(ABBREV_RENDER.get(alias, alias.upper()))}))
            pats.append((alias, canon, re.compile(r"(?<![A-Za-z])(?:" + forms + r")(?![A-Za-z0-9/])")))   # "HD1" is hospital day 1, not dialysis
        else:
            pats.append((alias, canon, re.compile(r"(?<![A-Za-z])" + re.escape(alias) + r"(?![A-Za-z])", re.I)))
    return sorted(pats, key=lambda x: -len(x[0]))
SYN_PATTERNS = _syn_patterns()

def normalize_concept(text):
    if not text:
        return ""
    t = re.sub(r"\s+", " ", str(text).lower().strip(" .,:;()"))
    t = re.sub(r"\b(\d+(\.\d+)?\s*(mg|mcg|g|units?|ml|%)).*$", "", t).strip()
    t = re.sub(r"\b(xl|er|sr|cr|dr|hcl)\b\.?$", "", t).strip() or t
    if t in SYN2CANON:
        return SYN2CANON[t]
    import difflib
    best = difflib.get_close_matches(t, [k for k in SYN2CANON if len(k) > 4], n=1, cutoff=0.9)
    return SYN2CANON[best[0]] if best else t

def concept_type(c):
    return CLINICAL_LEXICON.get(c, (None, []))[0]

FREQ_MAP = {"bid": "bid", "twice daily": "bid", "twice a day": "bid", "b.i.d.": "bid", "tid": "tid", "three times daily": "tid", "t.i.d.": "tid",
            "qid": "qid", "four times daily": "qid", "daily": "daily", "once daily": "daily", "qd": "daily", "once a day": "daily",
            "every day": "daily", "qam": "qam", "qpm": "qpm", "at bedtime": "qhs", "qhs": "qhs", "nightly": "qhs", "prn": "prn",
            "as needed": "prn", "weekly": "weekly", "once": "once"}
ROUTE_MAP = {"po": "po", "by mouth": "po", "oral": "po", "orally": "po", "iv": "iv", "intravenous": "iv", "intravenously": "iv",
             "sc": "sc", "sq": "sc", "subq": "sc", "subcutaneous": "sc", "subcutaneously": "sc", "im": "im", "intramuscular": "im",
             "inh": "inh", "inhaled": "inh", "neb": "inh", "nebulized": "inh", "td": "td", "transdermal": "td", "patch": "td",
             "topical": "top", "tp": "top", "pr": "pr", "sl": "sl", "ng": "ng", "pv": "pv"}

def norm_value(slot, v):
    if v is None:
        return None
    s = str(v).strip().lower().strip(".,;")
    if not s:
        return None
    if slot == "frequency":
        m = re.search(r"q\s?(\d+)\s?h", s)
        if m:
            return f"q{m.group(1)}h"
        for k in sorted(FREQ_MAP, key=len, reverse=True):
            if re.search(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])", s):
                return FREQ_MAP[k]
        return s
    if slot == "route":
        for k in sorted(ROUTE_MAP, key=len, reverse=True):
            if re.search(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])", s):
                return ROUTE_MAP[k]
        return s
    if slot == "indication":
        return normalize_concept(s)
    return re.sub(r"\b(tablet|capsule|unit|puff|vial|pen|cap|tab)s\b", r"\1", s).replace(" ", "")

def value_in_text(slot, v, text):
    """Value grounding: the attribute value must be written in the source text."""
    if v is None:
        return False
    low = text.lower(); nv = norm_value(slot, v)
    if slot == "frequency":
        if re.fullmatch(r"q\d+h", nv or ""):
            return bool(re.search(r"q\s?" + nv[1:-1] + r"\s?h", low))
        aliases = [k for k, x in FREQ_MAP.items() if x == nv] + [nv]
        return any(re.search(r"(?<![a-z])" + re.escape(a) + r"(?![a-z])", low) for a in aliases if a)
    if slot == "route":
        aliases = [k for k, x in ROUTE_MAP.items() if x == nv] + [nv]
        return any(re.search(r"(?<![a-z])" + re.escape(a) + r"(?![a-z])", low) for a in aliases if a)
    if slot == "indication":
        c = normalize_concept(v)
        aliases = [c, str(v).lower()] + CLINICAL_LEXICON.get(c, (None, []))[1]
        return any(a and re.search(r"(?<![a-z])" + re.escape(a.lower()) + r"(?![a-z])", low) for a in aliases)
    compact = re.sub(r"(tablet|capsule|unit|puff|vial|pen|cap|tab)s", r"\1", re.sub(r"\s+", "", low))
    return bool(nv) and nv in compact

def _norm_enum(v, allowed, aliases, default):
    if v is None:
        return default, False
    s = str(v).strip().upper().replace(" ", "_").replace("-", "_")
    if s in allowed:
        return s, True
    return (aliases[s], True) if s in aliases else (default, False)

def ground_span(evidence, chunk_text, chunk_start):
    """Exact offsets of the quoted evidence in the note; never invents a quote."""
    if not evidence or not isinstance(evidence, str):
        return None, "NO_EVIDENCE"
    ev = evidence.strip().strip('"')
    i = chunk_text.find(ev)
    if i >= 0:
        return (chunk_start + i, chunk_start + i + len(ev)), "EXACT"
    i = chunk_text.lower().find(ev.lower())
    if i >= 0:
        return (chunk_start + i, chunk_start + i + len(ev)), "CASE_INSENSITIVE"
    toks = re.findall(r"\S+", ev)
    if toks:
        m = re.search(r"\s+".join(re.escape(t) for t in toks), chunk_text, re.I)
        if m:
            return (chunk_start + m.start(), chunk_start + m.end()), "WHITESPACE"
    return None, "UNGROUNDED"

def sentence_around(note_text, a, b):
    """The sentence (or list line) containing [a, b). A span that already ends with '.' ends the sentence there."""
    s = max(note_text.rfind("\n", 0, a), note_text.rfind(". ", 0, a)); s = 0 if s < 0 else s + 1
    ends = [x for x in (note_text.find("\n", b), note_text.find(". ", max(a, b - 1))) if x >= 0]
    e = min(ends) + 1 if ends else len(note_text)
    return note_text[s:e].strip()

# ---- source-level checks of the model's assertion / action / experiencer (deterministic; conservative) ----
NEG_RE = re.compile(r"\b(no|not|denies|denied|deny|denying|without|negative for|ruled out|rules out|free of|absence of|never|neither|nor)\b", re.I)
NEG_POST_RE = re.compile(r"^\W{0,3}(?:\w+\W+){0,4}?(was|is|were|are)?\s*(ruled out|negative|absent|not seen|not identified|unlikely)\b", re.I)
HEDGE_RE_SRC = re.compile(r"\b(possible|possibly|probable|probably|suspected|suspect|suspicion|likely|unlikely|cannot be excluded|can't be excluded|"
                          r"cannot rule out|concern for|concerning for|versus|vs\.?|questionable|query|\?|may|might|could|presumed|presumptive|"
                          r"differential|r/o|rule out|eval for|evaluate for|assess for)\b", re.I)
FAMILY_RE_SRC = re.compile(r"\b(mother|father|mom|dad|sister|brother|sibling|son|daughter|aunt|uncle|grandmother|grandfather|cousin|"
                           r"family history|fhx|fh|maternal|paternal|parents?)\b", re.I)
ACTION_CUE_RE = {
    "STARTED": r"start(ed|ing)?|initiat(ed|ing)|begun|began|commenced|given|received|administered|load(ed)?|placed on|put on|treated with|new(ly)? on|added",
    "STOPPED": r"stop(ped|ping)?|discontinu(ed|e|ing)|d/c'?d?|dc'?d|ceased|no longer|withdrawn|off\b|self-discontinued",
    "HELD": r"held|hold(ing)?|paused",
    "RESTARTED": r"restart(ed|ing)?|resum(ed|e|ing)|re-?started|re-?initiated|back on",
    "CHANGED": r"increas(ed|e|ing)|decreas(ed|e|ing)|reduc(ed|e|ing)|up-?titrated|down-?titrated|titrat(ed|ing)|chang(ed|e)|switch(ed)?|adjust(ed)?|taper(ed|ing)?|doubl(ed|e)|halv(ed|e)|lower(ed)?",
    "PRESCRIBED": r"prescri(bed|be|ption)|discharged on|rx|to take|will take|take\b",
}
ACTION_CUE_RE = {k: re.compile(r"\b(" + v + r")", re.I) for k, v in ACTION_CUE_RE.items()}
STOPLIKE = ("STOPPED", "HELD")
CLAUSE_SPLIT_RE = re.compile(r";|\.\s|\.$|,\s|\band\b|\bbut\b|\bthen\b|\bwhile\b|\bhowever\b", re.I)

def concept_aliases(concept, normalized):
    al = {concept.lower(), normalized.lower()} | {s.lower() for s in CLINICAL_LEXICON.get(normalized, (None, []))[1]}
    first = concept.lower().split()[0] if concept.split() else ""
    if len(first) >= 5:
        al.add(first)                       # "Metoprolol" for "Metoprolol Succinate XL"
    return {a for a in al if len(a) >= 2}

def find_concept(text, concept, normalized):
    """Earliest position of the concept (or a lexicon alias) in text; (-1, -1) if absent."""
    best = (-1, -1)
    for a in sorted(concept_aliases(concept, normalized), key=len, reverse=True):
        pat = (r"(?<![A-Za-z])" + re.escape(a) + r"(?![A-Za-z])")
        m = re.search(pat, text, 0 if len(a) <= 3 else re.I)
        if m is None and len(a) <= 3:
            m = re.search(pat, text, re.I) if a.upper() == a or a.lower() == a else None
        if m and (best[0] < 0 or m.start() < best[0]):
            best = (m.start(), m.end())
    return best

def _clauses(sent):
    """Clause boundaries as (start, end) offsets."""
    cuts = [0] + [m.end() for m in CLAUSE_SPLIT_RE.finditer(sent)] + [len(sent)]
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]

def _surface_spans(sent, surfaces):
    out = []
    for x in surfaces:
        x = str(x or "").strip()
        if len(x) >= 3:
            out += [(m.start(), m.end(), normalize_concept(x)) for m in re.finditer(r"(?<![A-Za-z])" + re.escape(x) + r"(?![A-Za-z])", sent, re.I)]
    return out

def concept_mentions(sent, etype=None, siblings=()):
    """(start, end, canonical concept) of clinical concept mentions in a sentence: lexicon concepts (of one type, or any type)
    plus the surface strings of the other facts the model extracted from the same chunk (so drugs or tests missing from the
    lexicon still count)."""
    spans = []
    for _, c, p in SYN_PATTERNS:
        if etype is None or concept_type(c) == etype:
            spans += [(m.start(), m.end(), c) for m in p.finditer(sent)]
    return sorted(set(spans + _surface_spans(sent, siblings)))

def _others(spans, pos, end, canonical=None):
    """Mentions of OTHER concepts: drops the mention itself, overlapping aliases, and other mentions of the same concept
    (a brand name in brackets, 'Metformin (Glucophage) 500 mg', is the same drug, not a boundary)."""
    return [(a, b) for a, b, c in spans if not (a < end and b > pos) and not (canonical and c == canonical)]

def attribute_segment(sent, pos, end, etype, siblings=(), canonical=None):
    """(start, end) of the stretch of the sentence that can hold this mention's attributes: from its clause start, but not before
    the previous mention of the same type, up to the next mention of the same type. 'Lisinopril was stopped, and amlodipine 5 mg
    was started' -> '5 mg' lies only in amlodipine's segment."""
    others = _others(concept_mentions(sent, etype, siblings), pos, end, canonical)
    nxt = min([a for a, b in others if a >= end], default=len(sent))
    prv = max([b for a, b in others if b <= pos], default=0)
    cl_start = next((a for a, b in _clauses(sent) if a <= pos < b), 0)
    return max(prv, cl_start), nxt

def time_window(sent, pos, end, siblings=(), canonical=None):
    """(start, end) of the text a time phrase may come from to belong to this mention: its own clause, extended to the previous
    and/or next clause only if that clause names no other clinical concept ('Two days prior to admission, he developed chest
    pain' attaches; 'Lisinopril was stopped 2 weeks ago, and amlodipine was started' does not attach to amlodipine)."""
    cl = _clauses(sent)
    i = next((k for k, (a, b) in enumerate(cl) if a <= pos < b), 0)
    a, b = cl[i]
    others = _others(concept_mentions(sent, None, siblings), pos, end, canonical)
    free = lambda x, y: not any(p < y and q > x for p, q in others)
    if i + 1 < len(cl) and free(*cl[i + 1]):
        b = cl[i + 1][1]
    if i > 0 and free(*cl[i - 1]):
        a = cl[i - 1][0]
    return a, b

def find_phrase(text, phrase):
    """All (start, end) occurrences of a phrase, case- and whitespace-insensitive."""
    toks = re.findall(r"\S+", str(phrase or "").strip().strip('"'))
    if not toks:
        return []
    return [(m.start(), m.end()) for m in re.finditer(r"(?<![A-Za-z0-9])" + r"\s+".join(re.escape(t) for t in toks) + r"(?![A-Za-z0-9])", text, re.I)]

def action_window(sent, pos, end):
    """The concept's clause plus the following clause (subjects are often elided: 'held given melena, restarted at discharge'),
    stopping before a clause that names another medication."""
    cl = _clauses(sent)
    i = next((k for k, (a, b) in enumerate(cl) if a <= pos < b), 0)
    a, b = cl[i]
    if i + 1 < len(cl):
        nxt = sent[cl[i + 1][0]:cl[i + 1][1]]
        if not any(concept_type(c) == "MEDICATION" and p.search(nxt) for _, c, p in SYN_PATTERNS):
            b = cl[i + 1][1]
    return sent[a:b]

def negation_window(sent, pos):
    """Text before the concept back to the last sentence/semicolon/contrast boundary (commas do not end negation scope:
    'denies fever, chills or cough')."""
    pre = sent[:pos]
    cut = max([m.end() for m in re.finditer(r";|\.\s|:\s|\bbut\b|\bhowever\b|\bexcept\b|\bwith\b(?!out)|\bpresents? with\b|\breports?\b|\bnotable for\b", pre, re.I)] + [0])
    return re.sub(r"\bno longer\b|\bnot only\b|\bno change\b|\bnot been\b", " ", pre[cut:], flags=re.I)

def check_semantics(fact, sent, sec):
    """Hard contradictions between the extracted fact and its own evidence sentence -> quarantine reasons.
    Weaker mismatches -> review flags. Deterministic and deliberately conservative; not a clinical NLP model."""
    q, flags = [], []
    pos, end = find_concept(sent, fact["concept"], fact["normalized_concept"])
    if pos < 0:
        return ["concept_not_in_evidence"], flags
    neg_pre = negation_window(sent, pos)
    negated_in_src = bool(NEG_RE.search(neg_pre)) or bool(NEG_POST_RE.search(sent[end:end + 60]))
    hedged_in_src = bool(HEDGE_RE_SRC.search(neg_pre[-60:])) or bool(re.search(
        r"^\W{0,3}(?:\w+\W+){0,3}?(versus|vs\.?|cannot be excluded|can't be excluded|not excluded|is (?:possible|likely|suspected)|likely|\?)", sent[end:end + 40], re.I))
    family_in_src = bool(FAMILY_RE_SRC.search(sent)) or sec == "FAMILY"
    a, act, et = fact["assertion"], fact["action"], fact["event_type"]
    if a == "NEGATED" and not negated_in_src:
        q.append("negation_not_in_source")
    if a in ("AFFIRMED", "HISTORICAL") and negated_in_src and not (et == "MEDICATION" and act in STOPLIKE):
        q.append("source_negates_fact")
    if a == "AFFIRMED" and hedged_in_src and et in ("PROBLEM", "FINDING", "SYMPTOM"):
        q.append("source_hedges_fact")
    if a == "POSSIBLE" and not hedged_in_src:
        flags.append("uncertainty_cue_absent")
    if a == "FAMILY_HISTORY" and not family_in_src:
        q.append("family_history_not_in_source")
    if a != "FAMILY_HISTORY" and sec == "FAMILY":
        q.append("family_section_fact_attributed_to_patient")
    if et == "MEDICATION":
        win = action_window(sent, pos, end)
        cues = {k for k, rx in ACTION_CUE_RE.items() if rx.search(win)}
        if act in ("STARTED", "STOPPED", "HELD", "RESTARTED", "CHANGED", "PRESCRIBED") and act not in cues:
            if act == "STOPPED" and "HELD" in cues or act == "HELD" and "STOPPED" in cues:
                flags.append("stopped_vs_held_ambiguous")
            elif act == "PRESCRIBED" and sec in ("MEDS_DISCHARGE", "INSTRUCTIONS"):
                pass                                    # a discharge list line is a prescription without a verb
            else:
                q.append(f"action_{act.lower()}_not_supported" + (f"_source_says_{'_'.join(sorted(cues)).lower()}" if cues else ""))
        if act in ("CONTINUED", "OTHER") and cues & set(STOPLIKE) and not cues & {"RESTARTED", "STARTED"}:
            q.append("source_says_stopped_or_held")
    return q, flags

def validate_fact(raw, chunk, method, siblings=()):
    """Schema + source validation of one raw fact. Returns (fact or None, issues). A returned fact carries
    fact["quarantine"]: a non-empty list means it failed a hard check and must NOT enter the event graph or retrieval
    index; it is kept, with its reasons, for human review. `siblings`: concepts of the other facts extracted from the same chunk,
    used as mention boundaries for attribute and time-phrase attachment."""
    issues = []
    if not isinstance(raw, dict):
        return None, ["not_an_object"]
    et, _ = _norm_enum(raw.get("event_type"), EVENT_TYPES, TYPE_ALIASES, None)
    if et is None:
        return None, ["bad_event_type"]
    concept = str(raw.get("concept") or "").strip()
    if not concept or "___" == concept.strip():
        return None, ["empty_or_redacted_concept"]
    assertion, ok = _norm_enum(raw.get("assertion"), ASSERTIONS, ASSERT_ALIASES, "AFFIRMED")
    if not ok:
        issues.append("assertion_defaulted")
    exp, _ = _norm_enum(raw.get("experiencer"), EXPERIENCERS, {"PT": "PATIENT", "SELF": "PATIENT", "RELATIVE": "FAMILY"}, "PATIENT")
    if assertion == "FAMILY_HISTORY":
        exp = "FAMILY"
    action, _ = _norm_enum(raw.get("action"), ACTIONS, ACTION_ALIASES, "OTHER")
    note_text = NOTE_TEXT[chunk["note_id"]]
    ctext = note_text[int(chunk["start"]):int(chunk["end"])]
    span, span_status = ground_span(raw.get("evidence"), ctext, int(chunk["start"]))
    quarantine = []
    if span is None:
        quarantine.append("evidence_quote_not_in_source")      # no substitution with another sentence: unverifiable -> review
    context = sentence_around(note_text, *span) if span else ""
    sec = section_at(chunk["note_id"], span[0]) if span else chunk["section"]
    normalized = normalize_concept(concept)
    if span is not None and method != "regex_lab":
        q, fl = check_semantics({"concept": concept, "normalized_concept": normalized, "assertion": assertion, "action": action,
                                 "event_type": et}, context, sec)
        quarantine += q; issues += fl
    own = {a.lower() for a in concept_aliases(concept, normalized)}
    siblings = [x for x in siblings if str(x or "").strip().lower() not in own]
    cpos, cend = find_concept(context, concept, normalized) if span is not None else (-1, -1)
    # attribute scope: this mention's own segment of the sentence (not the whole sentence)
    if cpos >= 0 and et in ("MEDICATION", "INVESTIGATION") and method != "regex_lab":
        sa, sb = attribute_segment(context, cpos, cend, et, siblings, normalized)
        seg_text = context[sa:sb]
    else:
        seg_text = context
    slots = ATTR_SLOTS_MED if et == "MEDICATION" else (ATTR_SLOTS_LAB if et == "INVESTIGATION" else [])
    raw_attrs = raw.get("attributes") if isinstance(raw.get("attributes"), dict) else {}
    attrs = {}
    for s in slots:
        rv = raw_attrs.get(s)
        val, st = (rv.get("value"), rv.get("status")) if isinstance(rv, dict) else (rv, None)
        val = None if val in ("", "null", "None", "N/A", "n/a") else (str(val) if isinstance(val, (int, float)) else val)
        status, _ = _norm_enum(st, STATUS, STATUS_ALIASES, None)
        if val is not None and "___" in str(val):
            attrs[s] = {"value": None, "status": "REDACTED"}; continue
        if status is None:
            status = "DOCUMENTED" if val is not None else "NOT_DOCUMENTED"
        if status == "DOCUMENTED" and val is None:
            status = "NOT_DOCUMENTED"; issues.append(f"{s}:documented_without_value")
        if val is not None and status in ("NOT_DOCUMENTED", "EXPLICIT_UNKNOWN"):
            status = "DOCUMENTED"
        if status == "DOCUMENTED" and not value_in_text(s, val, seg_text):
            why = "value_belongs_to_other_mention" if value_in_text(s, val, context) else "value_not_in_source"
            issues.append(f"{s}:{why}")
            attrs[s] = {"value": None, "raw_value": val, "status": "EXTRACTION_FAILURE", "rejected_because": why}; continue
        attrs[s] = {"value": val if status in ("DOCUMENTED", "AMBIGUOUS", "CONFLICTING") else None, "status": status}
    # time phrase: must be written in the evidence sentence AND attached to this mention; otherwise it is removed (never normalised)
    texpr, tspan, trej = raw.get("time_expression") or None, None, None
    if texpr is not None:
        texpr = str(texpr).strip()
        hits = find_phrase(context, texpr) if context else []
        if not hits:
            trej, texpr = {"phrase": texpr, "why": "time_expression_not_in_source"}, None
        elif cpos >= 0:
            wa, wb = time_window(context, cpos, cend, siblings, normalized)
            att = [h for h in hits if h[0] >= wa and h[1] <= wb]
            if att:
                tspan = [att[0][0], att[0][1]]; texpr = context[att[0][0]:att[0][1]]
            else:
                trej, texpr = {"phrase": texpr, "why": "time_expression_not_attached_to_this_fact"}, None
        if trej:
            issues.append(trej["why"])
    fact = {"fact_id": None, "patient_id": chunk["patient_id"], "note_id": chunk["note_id"], "encounter_id": chunk["encounter_id"],
            "chunk_id": chunk["chunk_id"], "section": sec, "note_type": chunk["note_type"], "event_type": et, "concept": concept,
            "normalized_concept": normalized, "assertion": assertion, "experiencer": exp, "action": action,
            "attributes": attrs, "flags": raw.get("flags") or [], "time_expression": texpr, "time_expression_rejected": trej,
            "llm_event_date": raw.get("event_date") or None, "reason": raw.get("reason") or None,
            "evidence": raw.get("evidence"), "span_start": span[0] if span else None, "span_end": span[1] if span else None,
            "span_status": span_status, "document_time": chunk["doc_time"], "available_at": NOTE_AVAIL[chunk["note_id"]],
            "extraction_method": method, "review_flags": [i for i in issues if i != "assertion_defaulted"], "quarantine": quarantine}
    if fact["reason"]:
        fact["normalized_reason"] = normalize_concept(fact["reason"])
        scope = (seg_text + " " + action_window(context, cpos, cend)) if (et == "MEDICATION" and cpos >= 0) else context
        if span is not None and not find_concept(scope, fact["reason"], fact["normalized_reason"])[0] >= 0:
            fact["review_flags"].append("reason_not_in_this_mentions_scope"); fact["reason"] = None; fact.pop("normalized_reason")
    return fact, issues + [f"quarantine:{x.split('_source_says')[0]}" for x in quarantine]
