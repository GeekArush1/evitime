"""§19-§20: software tests on invented strings (no MIMIC text is printed) and the aggregate processing summary.

Stage file (run by the evaluation pipeline through common/runner.py, in one shared namespace with the other stages).
Uses: everything defined by the common, longitudinal and summarization stages
Defines: TEST_RESULTS, TESTS, LEAK_PREVENTED, PROCESSING_SUMMARY
"""

# ## 19. Software tests (invented strings only; no MIMIC text is printed)
#
# Unit tests of the deterministic components on short **invented** inputs, plus integrity assertions on the real run (patient isolation, cutoff safety, span reproduction, no UNKNOWN time given a date). They test the software, not clinical accuracy.

TEST_RESULTS = []
def check(name, cond):
    TEST_RESULTS.append({"test": name, "passed": bool(cond)})

_T_ID = "__unit_test_note__"
_T_TEXT = ("Discharge Medications:\n1. Paracetamol 750 mg\n2. Furosemide 40 mg PO DAILY\n3. Lisinopril ___ mg PO DAILY\n"
           "Pertinent Results:\n07:20AM BLOOD WBC-12.3* Hgb-9.4* Plt Ct-210\n"
           "History of Present Illness:\nShe denies chest pain. Possible pneumonia. Apixaban was held given melena 3 days prior to admission. "
           "The patient denies taking warfarin. Lisinopril was stopped and amlodipine started. "
           "Lisinopril was stopped, and amlodipine 5 mg was started. Started 5 mg of amlodipine. "
           "Eplerenone was stopped and Zzzlimab 25 mg was started. Hgb 8.5, Cr 1.2. "
           "Metoprolol was stopped 2 weeks ago, and aspirin 81 mg was started. Two days prior to admission, he developed cough. "
           "Metformin (Glucophage) 500 mg PO BID\n"
           "Family History:\nMother with breast cancer.")
NOTE_TEXT[_T_ID] = _T_TEXT; NOTE_AVAIL[_T_ID] = "2150-01-02 00:00:00"; NOTE_CHART[_T_ID] = "2150-01-01 10:00:00"; NOTE_TYPE[_T_ID] = "DS"; NOTE_PATIENT[_T_ID] = "T0"
SECTION_SPANS[_T_ID] = segment_sections(_T_TEXT)
_tch = {"chunk_id": "t:k0", "patient_id": "T0", "note_id": _T_ID, "encounter_id": "T0:H1", "section": "MULTI", "note_type": "DS",
        "start": 0, "end": len(_T_TEXT), "doc_time": "2150-01-01 10:00:00"}
def _vf(evidence, et, concept, assertion, action, siblings=(), **kw):
    raw = {"evidence": evidence, "event_type": et, "concept": concept, "assertion": assertion, "action": action, **kw}
    return validate_fact(raw, _tch, "test", siblings=siblings)[0]
def _accepted(f):
    return f is not None and not f["quarantine"]
try:
    # ---- preprocessing / lab parser ----
    check("section whitelist finds discharge meds, labs, HPI, family history", [s[2] for s in SECTION_SPANS[_T_ID]] == ["MEDS_DISCHARGE", "LABS", "HPI", "FAMILY"])
    check("lab line detected", is_lab_line("07:20AM BLOOD WBC-12.3* Hgb-9.4* Plt Ct-210"))
    _a = _T_TEXT.find("07:20AM"); _labs = parse_lab_line(_T_ID, _a, _T_TEXT.find("\n", _a))
    check("lab parser: 3 analytes with exact spans and abnormal flags",
          [(x["concept"], x["attributes"]["value"], x["flags"]) for x in _labs] == [("WBC", "12.3", ["abnormal"]), ("Hgb", "9.4", ["abnormal"]), ("Plt Ct", "210", [])]
          and all(_T_TEXT[x["_span"][0]:x["_span"][1]] == x["evidence"] for x in _labs))
    # ---- attributes and missingness ----
    f = _vf("Paracetamol 750 mg", "MEDICATION", "Paracetamol", "AFFIRMED", "CONTINUED", attributes={"strength": "750 mg"})
    check("strength documented, dose/frequency/route NOT_DOCUMENTED (compact form)", _accepted(f) and f["attributes"]["strength"]["status"] == "DOCUMENTED"
          and all(f["attributes"][s]["status"] == "NOT_DOCUMENTED" for s in ("dose", "frequency", "route")))
    check("exact span reproduces the evidence", _T_TEXT[f["span_start"]:f["span_end"]] == "Paracetamol 750 mg")
    check("Paracetamol normalised to acetaminophen", f["normalized_concept"] == "acetaminophen")
    f = _vf("Paracetamol 750 mg", "MEDICATION", "Paracetamol", "AFFIRMED", "CONTINUED", attributes={"strength": "750 mg", "frequency": "BID"})
    check("hallucinated frequency rejected as EXTRACTION_FAILURE", f["attributes"]["frequency"]["status"] == "EXTRACTION_FAILURE" and f["attributes"]["frequency"]["value"] is None)
    f = _vf("Lisinopril ___ mg PO DAILY", "MEDICATION", "Lisinopril", "AFFIRMED", "CONTINUED", attributes={"strength": "___ mg", "route": "PO"})
    check("redacted strength -> REDACTED", _accepted(f) and f["attributes"]["strength"]["status"] == "REDACTED")
    f = _vf("Furosemide 40 mg PO DAILY", "MED", "Furosemide", "present", "continued",
            attributes={"strength": {"value": "40 mg", "status": "DOCUMENTED"}, "frequency": "daily", "route": "by mouth"})
    check("aliases normalised (MED, present); 'by mouth' grounded against PO", _accepted(f) and f["event_type"] == "MEDICATION"
          and f["attributes"]["route"]["status"] == "DOCUMENTED" and f["attributes"]["strength"]["value"] == "40 mg")
    # ---- issue: unverifiable or contradicted facts are quarantined (never re-anchored) ----
    f = _vf("Warfarin treatment was started", "MEDICATION", "warfarin", "AFFIRMED", "STARTED")
    check("misquoted evidence -> quarantined, not re-anchored to the warfarin sentence",
          f["quarantine"] == ["evidence_quote_not_in_source"] and f["span_start"] is None)
    f = _vf("The patient denies taking warfarin.", "MEDICATION", "warfarin", "AFFIRMED", "STARTED")
    check("'denies taking warfarin' extracted as an affirmed start -> quarantined",
          "source_negates_fact" in f["quarantine"] and any(q.startswith("action_started_not_supported") for q in f["quarantine"]))
    check("'denies taking warfarin' extracted as NEGATED -> accepted", _accepted(_vf("The patient denies taking warfarin.", "MEDICATION", "warfarin", "NEGATED", "OTHER")))
    f = _vf("Lisinopril was stopped and amlodipine started.", "MEDICATION", "Lisinopril", "AFFIRMED", "STARTED")
    check("swapped action (lisinopril 'started' when the source says stopped) -> quarantined", any(q.startswith("action_started_not_supported") for q in f["quarantine"]))
    check("correct actions in the same sentence accepted",
          _accepted(_vf("Lisinopril was stopped and amlodipine started.", "MEDICATION", "Lisinopril", "AFFIRMED", "STOPPED"))
          and _accepted(_vf("Lisinopril was stopped and amlodipine started.", "MEDICATION", "amlodipine", "AFFIRMED", "STARTED")))
    check("'Possible pneumonia' extracted as AFFIRMED -> quarantined; as POSSIBLE -> accepted",
          "source_hedges_fact" in _vf("Possible pneumonia.", "PROBLEM", "pneumonia", "AFFIRMED", "OBSERVED")["quarantine"]
          and _accepted(_vf("Possible pneumonia.", "PROBLEM", "pneumonia", "POSSIBLE", "OBSERVED")))
    check("'denies chest pain' as AFFIRMED -> quarantined; NEGATED -> accepted",
          "source_negates_fact" in _vf("She denies chest pain.", "SYMPTOM", "chest pain", "AFFIRMED", "OBSERVED")["quarantine"]
          and _accepted(_vf("She denies chest pain.", "SYMPTOM", "chest pain", "NEGATED", "OBSERVED")))
    check("NEGATED without a negation cue -> quarantined", "negation_not_in_source" in _vf("Possible pneumonia.", "PROBLEM", "pneumonia", "NEGATED", "OBSERVED")["quarantine"])
    check("mother's breast cancer attributed to the patient -> quarantined; FAMILY_HISTORY -> accepted",
          bool(_vf("Mother with breast cancer.", "PROBLEM", "breast cancer", "AFFIRMED", "OBSERVED")["quarantine"])
          and _accepted(_vf("Mother with breast cancer.", "PROBLEM", "breast cancer", "FAMILY_HISTORY", "OBSERVED")))
    check("concept absent from its evidence sentence -> quarantined", "concept_not_in_evidence" in _vf("She denies chest pain.", "PROBLEM", "pneumonia", "AFFIRMED", "OBSERVED")["quarantine"])
    f = _vf("Apixaban was held given melena 3 days prior to admission.", "MEDICATION", "Apixaban", "AFFIRMED", "HELD", reason="melena")
    check("held with a stated reason -> accepted, reason kept", _accepted(f) and f["normalized_reason"] == "melena")
    f = _vf("Apixaban was held given melena 3 days prior to admission.", "MEDICATION", "Apixaban", "AFFIRMED", "HELD", reason="bradycardia")
    check("reason not in this mention's scope -> dropped and flagged", _accepted(f) and f["reason"] is None and "reason_not_in_this_mentions_scope" in f["review_flags"])
    check("ground_span whitespace-tolerant", ground_span("Furosemide  40 mg", _T_TEXT, 0)[1] == "WHITESPACE")
    check("norm_value frequency", norm_value("frequency", "twice daily") == "bid" and norm_value("frequency", "Q6H") == "q6h")
    check("value_in_text route alias", value_in_text("route", "po", "take by mouth daily"))
    # ---- issue: temporal anchoring keeps uncertainty ----
    d0 = date(2150, 1, 10)
    t = parse_time_expression("3 days prior to admission", "HPI", "DS", d0, "2149-06-01")
    check("'3 days prior to admission' -> BOUNDED [prev discharge-3, discharge-3], not anchored to the earliest note",
          t["precision"] == "BOUNDED" and t["basis"] == "CONSERVATIVE_BOUND" and t["lb"] == date(2149, 5, 29) and t["ub"] == date(2150, 1, 7))
    t = parse_time_expression("3 days prior to admission", "HPI", "DS", d0, None)
    check("first admission: no lower bound invented", t["lb"] is None and t["ub"] == date(2150, 1, 7))
    t = parse_time_expression("2 weeks ago", "FINDINGS", "RR", d0, None)
    check("'2 weeks ago' in radiology -> APPROXIMATE window, not a single day", t["precision"] == "APPROXIMATE" and t["lb"] == date(2149, 12, 23) and t["ub"] == date(2149, 12, 31))
    check("'3 days ago' in radiology -> DAY computed from the exam time", parse_time_expression("3 days ago", "FINDINGS", "RR", d0, None)["lb"] == date(2150, 1, 7))
    t = parse_time_expression("on HD3", "COURSE", "DS", d0, "2149-06-01")
    check("'on HD3' -> ENCOUNTER interval [previous discharge, discharge]", t["precision"] == "ENCOUNTER" and t["lb"] == "2149-06-01" and t["ub"] == d0)
    check("redacted phrase -> UNKNOWN", parse_time_expression("in ___", "PMH", "DS", d0, None)["precision"] == "UNKNOWN")
    check("explicit month-year -> MONTH", parse_time_expression("in March 2149", "HPI", "DS", d0, None)["precision"] == "MONTH")
    def _tf(**kw):
        base = {"document_time": "2150-01-10 10:00:00", "encounter_id": "T0:N1", "note_type": "RR", "assertion": "AFFIRMED", "time_expression": None,
                "span_start": None, "extraction_method": "test", "section": "FINDINGS", "note_id": _T_ID}
        return normalize_fact_time({**base, **kw})
    check("radiology finding -> DAY at exam (NOTE_TIMESTAMP)", _tf()["time_basis"] == "NOTE_TIMESTAMP")
    check("history mentioned in a radiology report -> UNKNOWN, not the exam date", _tf(assertion="HISTORICAL")["time_precision"] == "UNKNOWN")
    check("radiology indication -> present by exam date, onset unknown", _tf(section="INDICATION")["time_basis"] == "DOCUMENTED_AS_PRESENT" and _tf(section="INDICATION")["time_lb"] is None)
    check("history with an admission phrase is not dated to the admission", _tf(note_type="DS", section="PMH", assertion="HISTORICAL", time_expression="on admission")["time_precision"] == "UNKNOWN")
    check("discharge diagnosis -> present by discharge (no previous-discharge lower bound)",
          _tf(note_type="DS", section="DIAGNOSES")["time_basis"] == "DOCUMENTED_AS_PRESENT" and _tf(note_type="DS", section="DIAGNOSES")["time_lb"] is None)
    check("proven_before uses bounds", proven_before({"time_ub": "2150-01-01", "time_lb": None, "time_precision": "BOUNDED"},
                                                      {"time_lb": "2150-01-05", "time_ub": "2150-01-09", "time_precision": "ENCOUNTER"}))
    check("no BEFORE edge without bounds", not proven_before({"time_ub": None, "time_lb": None, "time_precision": "UNKNOWN"},
                                                            {"time_lb": "2150-01-05", "time_ub": "2150-01-05", "time_precision": "DAY"}))
    # ---- issue: consolidation must not leak later documentation into an earlier view ----
    def _m(fid, note, avail, strength, concept="metoprolol", et="MEDICATION", assertion="HISTORICAL", action="CONTINUED", ind=None, enc="T9:H1"):
        attrs = {"strength": {"value": strength, "status": "DOCUMENTED"}} if strength else {}
        if ind:
            attrs["indication"] = {"value": ind, "status": "DOCUMENTED"}
        return {"fact_id": fid, "patient_id": "T9", "note_id": note, "encounter_id": enc, "section": "PMH", "note_type": "DS", "event_type": et,
                "concept": concept, "normalized_concept": normalize_concept(concept), "assertion": assertion, "experiencer": "PATIENT",
                "action": action, "attributes": attrs, "flags": [], "evidence": "x", "span_start": 0, "span_end": 1, "available_at": avail,
                "extraction_method": "test", "review_flags": [], "event_start": None, "event_end": None, "time_precision": "UNKNOWN",
                "time_basis": "UNKNOWN", "time_anchor": None, "time_lb": None, "time_ub": None}
    # two notes of one admission: the second (e.g. the discharge summary) becomes available after the cutoff
    _mentions = [_m("F900001", "N2022", "2022-03-01 00:00:00", "25 mg"), _m("F900002", "N2025", "2025-03-01 00:00:00", "50 mg")]
    _snapshot = json.dumps(_mentions, sort_keys=True)
    _glob, _ = build_view(_mentions)
    _asof, _ = build_view([m for m in _mentions if str(m["available_at"]) < "2023-01-01"])
    check("global view merges both notes of the admission (expected for whole-record display)",
          len(_glob) == 1 and _glob[0]["attributes"]["strength"]["status"] == "CONFLICTING" and len(_glob[0]["note_ids"]) == 2)
    check("first-mention gate alone would leak: merged event 'available' in 2022 but complete only in 2025",
          str(_glob[0]["available_at"]) < "2023-01-01" <= _glob[0]["complete_at"])
    check("as-of-2023 view contains only the 2022 mention and its attributes",
          len(_asof) == 1 and _asof[0]["attributes"]["strength"] == {"value": "25 mg", "status": "DOCUMENTED"} and _asof[0]["note_ids"] == ["N2022"])
    check("same event keeps the same id in both views", _glob[0]["ev_id"] == _asof[0]["ev_id"])
    check("building views never modifies the mentions", json.dumps(_mentions, sort_keys=True) == _snapshot)
    # ---- issue: relationship edges are labelled and never point to later documentation ----
    _rel = [_m("F900010", "N1", "2140-01-01 00:00:00", None, concept="hypertension", et="PROBLEM", action="OBSERVED", enc="T9:H1"),
            _m("F900011", "N2", "2141-01-01 00:00:00", "25 mg", assertion="AFFIRMED", ind="hypertension", enc="T9:H2"),
            _m("F900012", "N3", "2142-01-01 00:00:00", None, concept="hypertension", et="PROBLEM", action="DIAGNOSED", enc="T9:H3")]
    _ev, _ed = build_view(_rel)
    _tr = _ed[_ed.type == "TREATS"]
    check("TREATS without a same-note problem -> inferred target, the earlier problem, never the later one",
          len(_tr) == 1 and _tr.basis.iloc[0] == "DOCUMENTED_RELATION_INFERRED_TARGET" and _tr.dst.iloc[0].endswith("E900010"))
    _ev2, _ed2 = build_view(_rel + [_m("F900013", "N2", "2141-01-01 00:00:00", None, concept="hypertension", et="PROBLEM", action="OBSERVED", enc="T9:H2")])
    check("TREATS with the problem documented in the same note -> DOCUMENTED", set(_ed2[_ed2.type == "TREATS"].basis) == {"DOCUMENTED"})
    check("SAME_EPISODE / REDOCUMENTED_LATER labelled HEURISTIC, BEFORE labelled TEMPORAL_DERIVED",
          set(EDGES[EDGES.type.isin(["SAME_EPISODE", "REDOCUMENTED_LATER"])].basis) <= {"HEURISTIC"} and set(EDGES[EDGES.type == "BEFORE"].basis) <= {"TEMPORAL_DERIVED"})
    # ---- issue: a medication/lab attribute must belong to its own mention, not just appear in the sentence ----
    _S = "Lisinopril was stopped, and amlodipine 5 mg was started."
    f = _vf(_S, "MEDICATION", "Lisinopril", "AFFIRMED", "STOPPED", attributes={"strength": "5 mg"})
    check("reviewer case: amlodipine's 5 mg given to lisinopril -> rejected (belongs to other mention); fact itself kept",
          _accepted(f) and f["attributes"]["strength"]["status"] == "EXTRACTION_FAILURE" and f["attributes"]["strength"]["value"] is None
          and f["attributes"]["strength"]["rejected_because"] == "value_belongs_to_other_mention")
    f = _vf(_S, "MEDICATION", "amlodipine", "AFFIRMED", "STARTED", attributes={"strength": "5 mg"})
    check("amlodipine 5 mg in the same sentence -> DOCUMENTED", _accepted(f) and f["attributes"]["strength"] == {"value": "5 mg", "status": "DOCUMENTED"})
    check("brand name in brackets is the same drug, not a boundary ('Metformin (Glucophage) 500 mg PO BID')",
          all(v["status"] == "DOCUMENTED" for v in validate_fact({"evidence": "Metformin (Glucophage) 500 mg PO BID", "event_type": "MEDICATION",
              "concept": "Metformin", "assertion": "AFFIRMED", "action": "CONTINUED", "attributes": {"strength": "500 mg", "frequency": "BID", "route": "PO"}},
              {**_tch, "start": 0, "end": len(_T_TEXT)}, "test")[0]["attributes"].values() if v["status"] != "NOT_DOCUMENTED"))
    f = _vf("Started 5 mg of amlodipine.", "MEDICATION", "amlodipine", "AFFIRMED", "STARTED", attributes={"strength": "5 mg"})
    check("attribute written before the drug ('5 mg of amlodipine') -> DOCUMENTED", f["attributes"]["strength"]["status"] == "DOCUMENTED")
    f = _vf("Eplerenone was stopped and Zzzlimab 25 mg was started.", "MEDICATION", "Eplerenone", "AFFIRMED", "STOPPED",
            siblings=["Eplerenone", "Zzzlimab"], attributes={"strength": "25 mg"})
    check("drug missing from the lexicon still bounds attributes (via the chunk's other extracted concepts)",
          f["attributes"]["strength"]["rejected_because"] == "value_belongs_to_other_mention")
    check("lab value of another analyte rejected ('Hgb 8.5, Cr 1.2': Hgb=1.2), own value accepted",
          _vf("Hgb 8.5, Cr 1.2.", "INVESTIGATION", "Hgb", "AFFIRMED", "RESULTED", attributes={"value": "1.2"})["attributes"]["value"]["status"] == "EXTRACTION_FAILURE"
          and _vf("Hgb 8.5, Cr 1.2.", "INVESTIGATION", "Hgb", "AFFIRMED", "RESULTED", attributes={"value": "8.5"})["attributes"]["value"]["status"] == "DOCUMENTED")
    # ---- issue: a time phrase must be written in the source AND attached to this fact before it is normalised ----
    f = _vf(_S, "MEDICATION", "Lisinopril", "AFFIRMED", "STOPPED", time_expression="2 months ago")
    f["fact_id"] = "F999990"
    check("reviewer case: invented '2 months ago' removed before normalisation",
          _accepted(f) and f["time_expression"] is None and f["time_expression_rejected"]["why"] == "time_expression_not_in_source")
    check("...and the fact's time falls back to UNKNOWN (no chronology created)", normalize_fact_time(f)["time_precision"] == "UNKNOWN")
    _S2 = "Metoprolol was stopped 2 weeks ago, and aspirin 81 mg was started."
    f = _vf(_S2, "MEDICATION", "aspirin", "AFFIRMED", "STARTED", time_expression="2 weeks ago")
    check("phrase belonging to another drug in the sentence is not attached",
          f["time_expression"] is None and f["time_expression_rejected"]["why"] == "time_expression_not_attached_to_this_fact")
    check("phrase in the drug's own clause is kept", _vf(_S2, "MEDICATION", "Metoprolol", "AFFIRMED", "STOPPED", time_expression="2 weeks ago")["time_expression"] == "2 weeks ago")
    f = _vf(_S2, "MEDICATION", "aspirin", "AFFIRMED", "STARTED"); f["fact_id"] = "F999991"
    check("fallback never borrows another event's phrase from the same sentence", normalize_fact_time(f)["time_expression_used"] is None)
    f = _vf(_S2, "MEDICATION", "Metoprolol", "AFFIRMED", "STOPPED"); f["fact_id"] = "F999992"
    check("fallback still finds a phrase in the fact's own clause", normalize_fact_time(f)["time_expression_used"] == "2 weeks ago")
    check("fronted phrase in a concept-free preceding clause attaches ('Two days prior to admission, he developed cough')",
          _vf("Two days prior to admission, he developed cough.", "SYMPTOM", "cough", "AFFIRMED", "OBSERVED",
              time_expression="Two days prior to admission")["time_expression"] == "Two days prior to admission")
    check("stated phrase kept ('held given melena 3 days prior to admission')",
          _vf("Apixaban was held given melena 3 days prior to admission.", "MEDICATION", "Apixaban", "AFFIRMED", "HELD",
              time_expression="3 days prior to admission")["time_expression"] == "3 days prior to admission")
    # ---- issue: separate encounters are never merged into one event ----
    def _c(fid, note, enc, avail, assertion="AFFIRMED", concept="cough", et="SYMPTOM"):
        return {**_m(fid, note, avail, None, concept=concept, et=et, assertion=assertion, action="OBSERVED", enc=enc), "section": "HPI"}
    _cough = [_c("F900101", "N2021", "T9:H1", "2021-05-01 00:00:00"), _c("F900102", "N2024", "T9:H2", "2024-05-01 00:00:00")]
    _ev, _ed = build_view(_cough)
    check("reviewer case: undated cough in 2021 and 2024 -> two events, linked REDOCUMENTED_LATER (heuristic), not merged",
          len(_ev) == 2 and list(zip(_ed.type, _ed.basis)) == [("REDOCUMENTED_LATER", "HEURISTIC")] and all(len(e["encounter_ids"]) == 1 for e in _ev))
    _ev, _ = build_view([_c("F900103", "N1a", "T9:H1", "2021-05-01 00:00:00"), _c("F900104", "N1b", "T9:H1", "2021-05-03 00:00:00")])
    check("two notes of the SAME admission describing the cough -> one event", len(_ev) == 1 and len(_ev[0]["note_ids"]) == 2)
    _ev, _ed = build_view([_c("F900105", "N1", "T9:H1", "2021-05-01 00:00:00", "HISTORICAL", "hypertension", "PROBLEM"),
                           _c("F900106", "N2", "T9:H2", "2024-05-01 00:00:00", "HISTORICAL", "hypertension", "PROBLEM")])
    check("copy-forward history at two admissions -> two events + REDOCUMENTED_LATER", len(_ev) == 2 and "REDOCUMENTED_LATER" in set(_ed.type))
    check("undated events get no episode (undetermined), no SAME_EPISODE edge", all(e["episode_id"] is None for e in _ev) and "SAME_EPISODE" not in set(_ed.type))
    # ---- issue: strict verifier label parsing + claim checks ----
    check("verifier label: UNSUPPORTED / NOT SUPPORTED / prose -> INSUFFICIENT",
          [parse_verifier_label(x) for x in ("UNSUPPORTED", "NOT SUPPORTED", "Not supported.", "It is supported", "")] == ["INSUFFICIENT"] * 5)
    check("verifier label: exact labels (with punctuation/case) parsed",
          [parse_verifier_label(x) for x in ("SUPPORTED", "Supported.", " contradicted\n", "INSUFFICIENT")] == ["SUPPORTED", "SUPPORTED", "CONTRADICTED", "INSUFFICIENT"])
    _ev = {"normalized_concept": "apixaban", "concept": "Apixaban", "assertion": "AFFIRMED", "event_type": "MEDICATION", "action": "HELD", "reason": "melena"}
    _em = {"E1": {"text": "[E1] on/before 2150-01-02 | MEDICATION | Apixaban | HELD | reason: melena | strength not documented", "event": _ev}}
    check("claim check: supported claim passes", verify_claim({"text": "Apixaban was held on or before 2150-01-02 because of melena.", "evidence_ids": ["E1"]}, _em)[0])
    check("claim check: invented number fails", "number_not_in_evidence:5" in verify_claim({"text": "Apixaban 5 mg was held.", "evidence_ids": ["E1"]}, _em)[1])
    check("claim check: invented date fails", any(r.startswith("date_not_in_evidence") for r in verify_claim({"text": "Apixaban was held on 2150-03-01.", "evidence_ids": ["E1"]}, _em)[1]))
    check("claim check: held drug stated as current fails", "stopped_medication_stated_as_current" in verify_claim({"text": "She is currently taking apixaban.", "evidence_ids": ["E1"]}, _em)[1])
    check("claim check: held drug stated as started fails", "medication_action_contradicts_evidence" in verify_claim({"text": "Apixaban was started.", "evidence_ids": ["E1"]}, _em)[1])
    check("claim check: missing citation fails", verify_claim({"text": "Apixaban was held.", "evidence_ids": ["E9"]}, _em)[1] == ["no_valid_citation"])
    _ev2 = {"normalized_concept": "pneumonia", "concept": "pneumonia", "assertion": "POSSIBLE", "event_type": "PROBLEM", "action": "OBSERVED", "reason": None}
    _em2 = {"E2": {"text": "[E2] 2150-01-01 | PROBLEM | pneumonia | OBSERVED | POSSIBLE", "event": _ev2}}
    check("claim check: dropped uncertainty fails", "uncertainty_dropped" in verify_claim({"text": "She had pneumonia.", "evidence_ids": ["E2"]}, _em2)[1])
    check("claim check: hedged statement passes", verify_claim({"text": "Pneumonia was possible.", "evidence_ids": ["E2"]}, _em2)[0])
    check("JSON parser tolerates fences and trailing commas", parse_json_obj('```json\n{"facts": [{"a": 1},]}\n```') == {"facts": [{"a": 1}]})
    check("query facets parsed", parse_query("warfarin type:MEDICATION missing:dose") == ({"type": "MEDICATION", "missing": "dose"}, "warfarin"))
finally:
    for _dct in (NOTE_TEXT, NOTE_AVAIL, NOTE_CHART, NOTE_TYPE, NOTE_PATIENT, SECTION_SPANS):
        _dct.pop(_T_ID, None)

# ---- integrity checks on the real run (assertions; nothing printed from the notes) ----
check("every accepted fact belongs to its note's patient and has a verified span",
      all(f["patient_id"] == NOTE_PATIENT[f["note_id"]] and f["span_start"] is not None and not f["quarantine"] for f in FACTS))
check("no quarantined fact reached the event graph", not ({m for e in EVENTS for m in e["mention_ids"]} & {q["fact_id"] for q in QUARANTINE}))
check("no UNKNOWN time carries a date", not any(f.get("time_precision") == "UNKNOWN" and (f.get("time_lb") or f.get("time_ub")) for f in FACTS))
check("EXACT spans reproduce evidence (LLM facts)", VALIDATION["exact_span_text_mismatches"] == 0)
check("no graph edge crosses patients", GRAPH_CHECKS["edges_crossing_patients"] == 0)
check("no relation edge points to later documentation", GRAPH_CHECKS["relation_edges_pointing_to_later_documentation"] == 0)
check("no BEFORE cycles", GRAPH_CHECKS["before_cycles"] == 0)
check("no event merges mentions from different encounters", GRAPH_CHECKS["events_spanning_more_than_one_encounter"] == 0)
check("every kept time phrase is written in its fact's evidence sentence",
      all(f["extraction_method"] == "regex_lab" or not f.get("time_expression") or
          find_phrase(sentence_around(NOTE_TEXT[f["note_id"]], f["span_start"], f["span_end"]), f["time_expression"]) for f in FACTS))
_gate_ok = True
for c in SUMMARY_CASES[:5]:
    for e in retrieve(c["patient_id"], "medications problems", cutoff=c["cutoff"], k=50):
        _gate_ok &= e["patient_id"] == c["patient_id"] and event_is_before(e, c["cutoff"])
check("retrieval: patient isolation and mention-level cutoff hold for summary cases", _gate_ok)
_enc = ENCOUNTERS[(ENCOUNTERS.n_discharge > 0)].groupby("patient_id").filter(lambda g: len(g) >= 2)
if len(_enc):
    _r = _enc.sort_values("first_note_time").groupby("patient_id").tail(1).iloc[0]
    _res, _tr = retrieve(_r.patient_id, f"encounter:{_r.encounter_id} history", return_trace=True)
    check("encounter facet sets the encounter cutoff", _tr["cutoff"] == str(ENC_INFO[_r.encounter_id]["first_note_time"]))
check("summary evidence: same patient, every mention available before the cutoff",
      all(v["event"]["patient_id"] == c["patient_id"] and event_is_before(v["event"], c["cutoff"])
          for c in SUMMARY_CASES for v in EVIDENCE[c["case_id"]][1].values()))
# How many events would the old first-mention gate have leaked for the summary cases? (counts only)
LEAK_PREVENTED = {"global_events_first_available_before_cutoff_but_containing_later_mentions":
                  int(sum(1 for c in SUMMARY_CASES for e in GLOBAL_VIEW.patient_events(c["patient_id"])
                          if str(e["available_at"]) < c["cutoff"] <= str(e["complete_at"])))}
print("leakage that the as-of views prevent (summary cases):", LEAK_PREVENTED)

TESTS = pd.DataFrame(TEST_RESULTS)
TESTS.to_csv(RESULTS_DIR / "software_tests.csv", index=False)
print(f"software tests: {int(TESTS.passed.sum())}/{len(TESTS)} passed")
if not TESTS.passed.all():
    print(TESTS[~TESTS.passed].to_string(index=False))

# ## 20. Processing summary (aggregate; safe to report)
#
# Counts only. Failed records are listed by note ID (no text) so they can be re-run or inspected locally.

STEP_TIMES = {k: v.get("seconds") for k, v in STORE.manifest.items()}
PROCESSING_SUMMARY = {
    "cohort": {k: COHORT_STATS[k] for k in ("source", "patients", "notes", "by_type", "split_patients", "notes_without_hadm_id")},
    "encounters": {"total": len(ENCOUNTERS), "with_discharge_summary": int((ENCOUNTERS.n_discharge > 0).sum()),
                   "patients_with_2plus_admissions_in_cohort": int((ENCOUNTERS[ENCOUNTERS.n_discharge > 0].groupby("patient_id").size() >= 2).sum())},
    "preprocessing": {k: PREP_STATS[k] for k in ("sentences", "copied_forward_fraction", "lab_lines", "chunks_for_llm", "chunk_chars_mean")},
    "extraction": {k: VALIDATION[k] for k in ("chunk_status", "notes_by_llm_status", "facts_total", "facts_by_method", "facts_by_type",
                                              "span_status", "medication_facts", "values_rejected_not_in_source",
                                              "values_rejected_belong_to_other_mention", "time_phrases_kept", "time_phrases_removed", "facts_quarantined",
                                              "quarantine_reasons", "quarantine_rate_llm_facts", "sec_per_chunk_mean")},
    "future_leakage_prevented": LEAK_PREVENTED,
    "failed_records": {"failed_or_partial_notes": len(VALIDATION["failed_or_partial_note_ids"]),
                       "chunk_errors": CHUNK_STATUS[CHUNK_STATUS.status == "error"].error.fillna("").str[:80].value_counts().head(5).to_dict()},
    "temporal": TEMPORAL_STATS, "graph": GRAPH_CHECKS, "retrieval_stages": RETRIEVAL_STAGES,
    "summaries": {"cases": len(SUMMARY_CASES), "generation": GEN_INFO, "statuses": dict(Counter(g["status"] for g in GENERATIONS)), "verification": VERIFY_STATS},
    "software_tests": f"{int(TESTS.passed.sum())}/{len(TESTS)} passed", "step_seconds": STEP_TIMES,
}
(RESULTS_DIR / "processing_summary.json").write_text(json.dumps(PROCESSING_SUMMARY, indent=1, default=str))
print(json.dumps(PROCESSING_SUMMARY, indent=1, default=str))
