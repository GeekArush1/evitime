"""§21: demonstration on one held-out patient with several admissions (structured display; no source text unless
DISPLAY_LEVEL='full').

Stage file (run by the evaluation pipeline through common/runner.py, in one shared namespace with the other stages).
Uses: DEMO_PID, EVENTS, FACTS, EDGES, search, timeline_table, final_summary
Defines: DEMO
"""

# ## 21. Demonstration on one patient with several admissions
#
# The demo patient is the held-out (test-split) patient with the most admissions in the cohort (§18). The ten items below are produced from that patient's real records. With `DISPLAY_LEVEL="structured"` the tables show identifiers, categories, normalised concepts, dates, attribute statuses and verification outcomes, but **no source quotes and no summary sentences**; switch to `"full"` only for private local review. Nothing here is a metric: they are the system's outputs on one patient, for inspection.

NOTE_PROCESSING["quarantined"] = NOTE_PROCESSING.note_id.map(Counter(q["note_id"] for q in QUARANTINE)).fillna(0).astype(int)
DEMO = {}
if DEMO_PID is None:
    print("No patient with ≥ 2 admissions that have discharge summaries in this cohort; demonstration skipped.")
else:
    P = DEMO_PID
    pev = [e for e in EVENTS if e["patient_id"] == P]
    pf = [f for f in FACTS if f["patient_id"] == P]
    print(f"Demo patient {P} (split: {NOTES[NOTES.patient_id == P].split.iloc[0]})\n")

    print("(1) Encounters and source notes")
    enc_tab = ENCOUNTERS[ENCOUNTERS.patient_id == P][["encounter_id", "encounter_index", "n_notes", "n_discharge", "first_note_time", "discharge_time"]]
    show(enc_tab)
    DEMO["encounters"] = len(enc_tab)

    print("\n(2) Processing status per note (successful vs failed records)")
    np_tab = NOTE_PROCESSING[NOTE_PROCESSING.patient_id == P].merge(NOTES[["note_id", "encounter_id", "charttime"]], on="note_id")
    show(np_tab[["note_id", "note_type", "encounter_id", "charttime", "llm_status", "facts", "quarantined"]])
    pq = [q for q in QUARANTINE if q["patient_id"] == P]
    print(f"{len(pq)} extracted facts quarantined for review (not used downstream); reasons: "
          f"{dict(Counter(r.split('_source_says')[0] for q in pq for r in q['quarantine']).most_common())}")
    DEMO["quarantined_facts"] = len(pq)
    DEMO["notes_by_status"] = np_tab.llm_status.value_counts().to_dict()

    print("\n(3) Atomic facts with provenance (sample of 15; evidence quote hidden unless DISPLAY_LEVEL='full')")
    ft = pd.DataFrame([{"fact_id": f["fact_id"], "note_id": f["note_id"], "section": f["section"], "type": f["event_type"], "concept": f["normalized_concept"],
                        "assertion": f["assertion"], "action": f["action"], "span": f"{f['span_start']}–{f['span_end']}", "span_status": f["span_status"],
                        "method": f["extraction_method"], "evidence": f["evidence"]} for f in pf])
    if len(ft):
        show(ft.groupby("type", group_keys=False).head(3).head(15), text_cols=("evidence",))
    DEMO["facts"] = len(pf); DEMO["facts_by_type"] = dict(Counter(f["event_type"] for f in pf))

    print("\n(4) Medication metadata and missingness (every slot has a status)")
    mt = pd.DataFrame([{"event": e["short_id"], "drug": e["normalized_concept"], "action": e["action"], "when": fmt_when(e),
                        **{s: (e["attributes"].get(s, {}).get("value") if e["attributes"].get(s, {}).get("status") == "DOCUMENTED"
                               else e["attributes"].get(s, {}).get("status", "NOT_DOCUMENTED")) for s in ("strength", "dose", "frequency", "route", "indication")},
                        "sources": len(e["note_ids"])} for e in pev if e["event_type"] == "MEDICATION"])
    if len(mt):
        show(mt.sort_values("when").head(25))
    DEMO["medication_events"] = len(mt)
    DEMO["medication_slot_status"] = {s: dict(Counter(e["attributes"].get(s, {}).get("status", "NOT_DOCUMENTED") for e in pev if e["event_type"] == "MEDICATION"))
                                      for s in ("strength", "dose", "frequency", "route")}

    print("\n(5) Temporal normalisation: precision and basis of this patient's event times (uncertainty kept; unknown times are never dated)")
    tp = pd.DataFrame([{"precision": e["time_precision"], "basis": e["time_basis"]} for e in pev])
    show(tp.value_counts().rename("events").reset_index())
    ex_tab = pd.DataFrame([{"event": e["short_id"], "concept": e["normalized_concept"], "precision": e["time_precision"], "basis": e["time_basis"],
                            "lower": e["time_lb"], "upper": e["time_ub"], "shown_as": fmt_when(e)} for e in pev])
    ex_tab = ex_tab.groupby("basis", group_keys=False).head(2) if len(ex_tab) else ex_tab
    show(ex_tab)
    DEMO["time_precision"] = tp.precision.value_counts().to_dict(); DEMO["time_basis"] = tp.basis.value_counts().to_dict()

    print("\n(6) Temporal patient graph: edges for this patient, by how each relationship was established")
    pids = {e["ev_id"] for e in pev}
    pe = EDGES[EDGES.src.isin(pids)]
    show(pe.groupby(["type", "basis"]).size().rename("edges").reset_index())
    rel = pd.concat([pe[pe.type.isin(["TREATS", "STOPPED_DUE_TO"])], pe[pe.type.isin(["BEFORE", "OVERLAPS"])].head(6)]).head(12)
    show(pd.DataFrame([{"from": f"{EV_BY_ID[r.src]['short_id']} {EV_BY_ID[r.src]['normalized_concept']}", "edge": r.type, "basis": r.basis,
                        "to": f"{EV_BY_ID[r.dst]['short_id']} {EV_BY_ID[r.dst]['normalized_concept']}", "note": r.note_id} for r in rel.itertuples()]))
    print("Only DOCUMENTED relationships are clinical statements; TEMPORAL_DERIVED and HEURISTIC edges are ordering/grouping aids.")
    DEMO["edges_by_type_and_basis"] = {f"{t}/{b}": int(n) for (t, b), n in pe.groupby(["type", "basis"]).size().items()}

    print("\n(7) Search over the longitudinal record")
    last_enc = enc_tab[enc_tab.n_discharge > 0].sort_values("first_note_time").encounter_id.iloc[-1]
    first_med = next((e["normalized_concept"] for e in pev if e["event_type"] == "MEDICATION"), "medication")
    DEMO_QUERIES = [("free-text question", "why was the patient short of breath and what was done"),
                    ("one drug's history (concept facet)", f'concept:"{first_med}" dose frequency changes'),
                    ("stopped or held medications", "type:MEDICATION status:STOPPED medication stopped"),
                    ("held medications", "type:MEDICATION status:HELD medication held"),
                    ("medications with a missing strength", "type:MEDICATION missing:strength"),
                    ("abnormal investigations", "type:INVESTIGATION flag:abnormal latest results"),
                    ("history before the last admission (cutoff)", f"encounter:{last_enc} problems and medications"),
                    ("conflicting attributes", "conflict:any")]
    DEMO["searches"] = {}
    for label, q in DEMO_QUERIES:
        print(f"\n— {label}: {q}")
        r = search(P, q, k=5)
        DEMO["searches"][label] = len(r)

    print("\n(8) Chronological timeline (undated events drawn in a separate column)")
    TL = timeline_table(P)
    show(TL[["id", "when", "precision", "basis", "type", "concept", "action", "attributes", "missing", "related"]].head(30))
    undated = TL[TL.precision == "UNKNOWN"] if len(TL) else TL
    print(f"{len(TL)} timeline rows; {len(undated)} undated events are listed separately and not placed on a date.")
    fig = plot_timeline(P, path=RESTRICTED_DIR / f"timeline_{P}.png"); plt.show() if DISPLAY_LEVEL != "aggregate" else plt.close(fig)
    DEMO["timeline_rows"] = len(TL); DEMO["undated_events"] = len(undated)

    demo_case = next((c for c in SUMMARY_CASES if c["patient_id"] == P), None)
    for item, aud in (("(9) Doctor summary", "doctor"), ("(10) Patient summary", "patient")):
        print(f"\n{item} — {aud}-facing; every delivered claim passed automated claim checking, which is not clinical verification "
              f"(text shown only with DISPLAY_LEVEL='full')")
        if demo_case is None or not GENERATIONS:
            print("not generated in this run (needs the LLM)"); continue
        fs = final_summary(demo_case["case_id"], aud)
        allc = VER[(VER.case_id == demo_case["case_id"]) & (VER.audience == aud)]
        vt = allc.assign(reasons=allc.det_reasons.map(lambda r: ",".join(x.split(":")[0] for x in r)))[["claim_idx", "stage", "evidence_ids", "det_ok", "judge", "supported", "reasons", "text"]]
        show(vt, text_cols=("text",))
        if DISPLAY_LEVEL == "full":
            print("\nDelivered summary:\n" + "\n".join(f"• {t}  [{', '.join(ids)}]" for t, ids in zip(fs.text, fs.evidence_ids)))
        DEMO[f"{aud}_claims_delivered"] = len(fs); DEMO[f"{aud}_claims_generated"] = int((allc.stage == "original").sum())
    if demo_case is not None and GENERATIONS:
        conf = cross_summary_check(demo_case["case_id"])
        print(f"\nCross-summary consistency: {len(conf)} concept(s) with opposite polarity between doctor and patient summaries {conf if DISPLAY_LEVEL != 'aggregate' else ''}")
        DEMO["cross_summary_conflicts"] = len(conf)
        DEMO["evidence_items"] = len(EVIDENCE[demo_case["case_id"]][1]); DEMO["cutoff"] = demo_case["cutoff"]
(RESULTS_DIR / "demonstration_counts.json").write_text(json.dumps(DEMO, indent=1, default=str))
