"""Shared by the extraction model comparison and the extraction fine-tuning: run one system (model [+ adapter]) on the
evaluation chunks, rebuild its timeline, and compute patient-level metric tables.

Stage file (run by longitudinal/run_longitudinal.py with --compare-models or --finetune, through common/runner.py, in one shared namespace with the other stages).
Uses: EVAL_CHUNKS, EVAL_PATIENTS, GOLD_EXTRACTION, MANUAL_REFS, run_llm_extraction, facts_from_outputs, normalize_fact_time, build_view
Defines: CMP, MAIN_MODEL_ID, cmp_cache_path, run_system, finish_system, chunk_metric_table, fact_keys, consensus_recall_table,
         gold_extraction_scores, reference_timeline_scores, EXTRACTION_METRICS, patient_table
"""

# ## Evaluation metrics for extraction and timelines (patient-level, so the bootstrap resamples patients)
#
# | Metric | Meaning | Better |
# |---|---|---|
# | json_valid_rate | chunks whose output parsed (after one repair attempt) | higher |
# | quote_grounding_rate | extracted facts whose quoted evidence is found in the note | higher |
# | source_contradiction_rate | facts quarantined because their own sentence contradicts them (negation, hedging, family, medication action, concept absent) | lower |
# | value_hallucination_rate | attribute values the model asserted that are not in the drug's/test's own segment of the source | lower |
# | time_phrase_grounding_rate | time phrases the model asserted that are written in the source and attached to the fact | higher |
# | consensus_recall | share of facts (concept + type) found by ≥ 2 of the *other* models that this model also found; **agreement, not accuracy** | higher |
# | facts_per_chunk, timeline dated_fraction | volume / description only | — |
# | gold_f1, gold_strict_f1, gold_attribute_accuracy, gold_time_accuracy | **accuracy vs. human gold** (only if `gold_extraction.jsonl` exists) | higher |
# | ref_event_recall, ref_time_correct, ref_order_accuracy | **timeline vs. hand-written reference timelines** (only if filled manual references exist) | higher |

CMP = CONFIG["model_comparison"]
MAIN_MODEL_ID = EXTRACTION_INFO.get("model_id")

def main_cache_path(model_id):
    return RESTRICTED_DIR / "13_extraction_cache" / f"extract_{sha(PROMPT_HASH + model_id, 10)}.jsonl"

def cmp_cache_path(label, model_id):
    return main_cache_path(model_id) if model_id == MAIN_MODEL_ID else \
        RESTRICTED_DIR / "28_model_comparison_cache" / f"extract_{slug(label)}_{sha(PROMPT_HASH + model_id, 8)}.jsonl"

def run_system(label, model_id, chunks, cache_path, build=None, adapter=None, load_in_4bit=None):
    """One system = one model (+ optional adapter, + prompt builder): extraction on `chunks` and the validated facts (§13)."""
    llm = LocalLLM(model_id, adapter_path=adapter, load_in_4bit=load_in_4bit, role=f"evaluation system {label}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    cache = run_llm_extraction(chunks, llm=llm, cache_path=cache_path, build=build, desc=f"extraction {label}")
    recs = chunks.to_dict("records")
    facts, quar, st, iss = facts_from_outputs(recs, lambda c: cache.get(c["chunk_id"]) or {"status": "error", "parsed": None, "error": "missing"}, "llm")
    secs = [cache.get(c["chunk_id"], {}).get("sec") for c in recs]
    info = dict(llm.info, label=label, sec_per_chunk=round(float(np.mean([s for s in secs if s is not None])), 3) if any(s is not None for s in secs) else None,
                peak_gpu_memory_gb=round(torch.cuda.max_memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else None)
    del llm; free_gpu()
    return {"facts": facts, "quarantine": quar, "chunk_status": pd.DataFrame(st), "issues": dict(iss), "info": info}

def finish_system(facts, patients):
    """Copies of the facts (+ the deterministic lab facts of those patients) with times (§14) and an event view (§15)."""
    fs = [dict(f) for f in facts] + [dict(f) for f in lab_facts_for_notes(set(NOTES[NOTES.patient_id.isin(patients)].note_id))]
    for i, f in enumerate(fs):
        f["fact_id"] = f"F{i:06d}"
        f.update({k: _nn(v) for k, v in normalize_fact_time(f).items()})
    evs, edges = build_view(fs)
    return fs, evs, edges

SEMANTIC_Q = ("negation_not_in_source", "source_negates_fact", "source_hedges_fact", "family_history_not_in_source",
              "family_section_fact_attributed_to_patient", "concept_not_in_evidence", "action_", "source_says_stopped_or_held")

def chunk_metric_table(facts, quar, status_df, chunks):
    """Per-chunk numerators/denominators of the label-free metrics."""
    rows = {c: {"chunk_id": c, "patient_id": p, "n_chunks": 1, "json_ok": 0, "n_raw": 0, "n_acc": 0, "n_quote_ok": 0, "n_semantic_q": 0,
                "n_values_claimed": 0, "n_values_rejected": 0, "n_time_claimed": 0, "n_time_kept": 0}
            for c, p in zip(chunks.chunk_id, chunks.patient_id)}
    for r in status_df.itertuples():
        if r.chunk_id in rows:
            rows[r.chunk_id]["json_ok"] = int(r.status == "ok")
    for f in list(facts) + list(quar):
        if f["chunk_id"] not in rows or f["extraction_method"] == "regex_lab":
            continue
        r = rows[f["chunk_id"]]; q = f.get("quarantine") or []
        r["n_raw"] += 1; r["n_acc"] += int(not q)
        r["n_quote_ok"] += int("evidence_quote_not_in_source" not in q)
        r["n_semantic_q"] += int(any(x.startswith(SEMANTIC_Q) for x in q))
        for a in f["attributes"].values():
            claimed = a.get("status") == "DOCUMENTED" or a.get("rejected_because")
            r["n_values_claimed"] += int(bool(claimed)); r["n_values_rejected"] += int(bool(a.get("rejected_because")))
        if f.get("time_expression") or f.get("time_expression_rejected"):
            r["n_time_claimed"] += 1; r["n_time_kept"] += int(bool(f.get("time_expression")))
    return pd.DataFrame(rows.values())

def fact_keys(facts):
    out = {}
    for f in facts:
        if f["extraction_method"] != "regex_lab":
            out.setdefault(f["chunk_id"], set()).add((f["normalized_concept"], f["event_type"]))
    return out

def consensus_recall_table(keys_by_system, chunks):
    """For each system: facts found by >= max(2, half of the OTHER systems), and how many of those it found. Agreement only."""
    labels = list(keys_by_system)
    out = {}
    for lab in labels:
        others = [l for l in labels if l != lab]
        need = max(2, math.ceil(len(others) / 2))
        rows = []
        for c, p in zip(chunks.chunk_id, chunks.patient_id):
            cnt = Counter(k for o in others for k in keys_by_system[o].get(c, set()))
            cons = {k for k, n in cnt.items() if n >= need}
            rows.append({"chunk_id": c, "patient_id": p, "cons_total": len(cons), "cons_hit": len(cons & keys_by_system[lab].get(c, set()))})
        out[lab] = pd.DataFrame(rows)
    return out if len(labels) >= 3 else {}

def _tok_jaccard(a, b):
    A, B = set(re.findall(r"[a-z0-9]+", str(a).lower())), set(re.findall(r"[a-z0-9]+", str(b).lower()))
    return len(A & B) / max(1, len(A | B))

def _attr_state(v):
    if v is None:
        return ("MISSING", None)
    if isinstance(v, dict):
        st = v.get("status") or ("DOCUMENTED" if v.get("value") else "NOT_DOCUMENTED")
        return ("MISSING", None) if st in ("NOT_DOCUMENTED", "EXTRACTION_FAILURE") else (st, v.get("value"))
    return ("DOCUMENTED", v)

def gold_extraction_scores(facts, chunks):
    """Per-chunk counts vs. human gold: concept+type F1, strict F1 (+assertion+action), attribute and time-phrase accuracy."""
    by_chunk = {}
    for f in facts:
        if f["extraction_method"] != "regex_lab":
            by_chunk.setdefault(f["chunk_id"], []).append(f)
    rows = []
    for c, p in zip(chunks.chunk_id, chunks.patient_id):
        g = GOLD_EXTRACTION.get(c)
        if g is None:
            continue
        gold = [x for x in g.get("facts", []) if isinstance(x, dict) and x.get("concept")]
        sysf = list(by_chunk.get(c, []))
        used, tp, tp_s, a_ok, a_n, t_ok, t_n = set(), 0, 0, 0, 0, 0, 0
        for gf in gold:
            key = (normalize_concept(gf["concept"]), str(gf.get("event_type", "")).upper())
            cands = [i for i, f in enumerate(sysf) if i not in used and (f["normalized_concept"], f["event_type"]) == key]
            if not cands:
                continue
            i = next((i for i in cands if sysf[i]["assertion"] == str(gf.get("assertion", "AFFIRMED")).upper()), cands[0])
            used.add(i); f = sysf[i]; tp += 1
            tp_s += int(f["assertion"] == str(gf.get("assertion", "AFFIRMED")).upper() and f["action"] == str(gf.get("action", "")).upper())
            slots = ["strength", "dose", "frequency", "route"] if f["event_type"] == "MEDICATION" else (["value"] if f["event_type"] == "INVESTIGATION" else [])
            for s in slots:
                gs, gv = _attr_state((gf.get("attributes") or {}).get(s))
                ss, sv = _attr_state(f["attributes"].get(s))
                a_n += 1
                a_ok += int(gs == ss and (gs != "DOCUMENTED" or norm_value(s, gv) == norm_value(s, sv)))
            gt, st = gf.get("time_expression"), f.get("time_expression")
            if gt or st:
                t_n += 1; t_ok += int(bool(gt and st and _tok_jaccard(gt, st) >= 0.5))
        rows.append({"chunk_id": c, "patient_id": p, "g_tp2": 2 * tp, "g_den": len(sysf) + len(gold), "g_tps2": 2 * tp_s,
                     "g_tp": tp, "g_sys": len(sysf), "g_gold": len(gold), "g_attr_ok": a_ok, "g_attr_n": a_n, "g_time_ok": t_ok, "g_time_n": t_n})
    return pd.DataFrame(rows)

def reference_timeline_scores(events, refs):
    """Per-patient counts vs. hand-written reference timelines: event recall, time correctness, over-precision, order accuracy."""
    rows = []
    for ref in refs:
        pid = ref["patient_id"]
        evs = [e for e in events if e["patient_id"] == pid and (not ref.get("cutoff") or e["complete_at"] < ref["cutoff"])]
        hit, ok, over, matched = 0, 0, 0, []
        for t in ref["timeline"]:
            key = (normalize_concept(t["concept"]), str(t.get("event_type", "")).upper())
            cands = [e for e in evs if (e["normalized_concept"], e["event_type"]) == key]
            if not cands:
                continue
            hit += 1
            d = t.get("date")
            def contains(e):
                return d and (e.get("time_lb") or "0000") <= d <= (e.get("time_ub") or "9999") and e["time_precision"] != "UNKNOWN"
            e = next((e for e in cands if contains(e)), cands[0])
            if d:
                ok += int(bool(contains(e)))
            else:
                lo, hi = t.get("lb"), t.get("ub")
                ok += int(e["time_precision"] == "UNKNOWN" if not (lo or hi) else
                          ((e.get("time_lb") or "0000") <= (hi or "9999") and (lo or "0000") <= (e.get("time_ub") or "9999")))
                over += int(e["time_precision"] == "DAY")
            matched.append((d, e))
        good = bad = und = 0
        dated = [(d, e) for d, e in matched if d]
        for i in range(len(dated)):
            for j in range(len(dated)):
                (di, ei), (dj, ej) = dated[i], dated[j]
                if di < dj:
                    if proven_before(ei, ej): good += 1
                    elif proven_before(ej, ei): bad += 1
                    else: und += 1
        rows.append({"patient_id": pid, "r_hit": hit, "r_n": len(ref["timeline"]), "r_time_ok": ok, "r_over": over,
                     "r_undated_ref": sum(1 for t in ref["timeline"] if not t.get("date")), "r_order_ok": good, "r_order_n": good + bad,
                     "r_order_undetermined": und})
    return pd.DataFrame(rows)

# (name, numerator, denominator, higher_is_better (None = descriptive), table)
EXTRACTION_METRICS = [("json_valid_rate", "json_ok", "n_chunks", True), ("facts_per_chunk", "n_acc", "n_chunks", None),
                      ("quote_grounding_rate", "n_quote_ok", "n_raw", True), ("source_contradiction_rate", "n_semantic_q", "n_raw", False),
                      ("value_hallucination_rate", "n_values_rejected", "n_values_claimed", False),
                      ("time_phrase_grounding_rate", "n_time_kept", "n_time_claimed", True), ("consensus_recall", "cons_hit", "cons_total", True),
                      ("gold_f1", "g_tp2", "g_den", True), ("gold_strict_f1", "g_tps2", "g_den", True), ("gold_precision", "g_tp", "g_sys", True),
                      ("gold_recall", "g_tp", "g_gold", True), ("gold_attribute_accuracy", "g_attr_ok", "g_attr_n", True),
                      ("gold_time_accuracy", "g_time_ok", "g_time_n", True),
                      ("timeline_dated_fraction", "t_dated", "t_events", None), ("ref_event_recall", "r_hit", "r_n", True),
                      ("ref_time_correct", "r_time_ok", "r_hit", True), ("ref_order_accuracy", "r_order_ok", "r_order_n", True)]

def patient_table(label, facts, quar, status_df, chunks, events, cons_tables):
    t = chunk_metric_table(facts, quar, status_df, chunks)
    if label in cons_tables:
        t = t.merge(cons_tables[label][["chunk_id", "cons_total", "cons_hit"]], on="chunk_id", how="left")
    g = gold_extraction_scores(facts, chunks)
    if len(g):
        t = t.merge(g.drop(columns="patient_id"), on="chunk_id", how="left")
    pt = t.drop(columns="chunk_id").groupby("patient_id").sum(numeric_only=True)
    tl = pd.DataFrame([{"patient_id": p, "t_events": sum(1 for e in events if e["patient_id"] == p and "regex_lab" not in e["methods"]),
                        "t_dated": sum(1 for e in events if e["patient_id"] == p and "regex_lab" not in e["methods"] and e["time_precision"] != "UNKNOWN")}
                       for p in sorted(chunks.patient_id.unique())]).set_index("patient_id")
    pt = pt.join(tl, how="left")
    refs = [r for r in MANUAL_REFS if r["patient_id"] in pt.index and r["timeline"]]
    if refs:
        pt = pt.join(reference_timeline_scores(events, refs).groupby("patient_id").sum(numeric_only=True), how="left")
    return pt.fillna(0)
