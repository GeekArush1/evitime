"""§18 (part 1): doctor and patient summaries from one evidence set.

Stage file (run by the summarization and evaluation pipelines through common/runner.py, in one shared namespace with the other stages).
Uses: SUMMARY_CASES (common/evaluation_set.py), retrieve, view_as_of, fmt_when (longitudinal/retrieval.py), get_llm, llm_json_batch
Defines: DOCTOR_SYSTEM, PATIENT_SYSTEM, fmt_evidence_line, coverage_anchors, plan_evidence, summary_messages, EVIDENCE, GENERATIONS, GEN_INFO
"""

# ## 18. Doctor and patient summaries from one evidence set, with verification and controlled repair
#
# **Question and cutoff.** For each selected patient the evidence is restricted to documentation available **before** the last admission (`summary_cutoff="last_admission"`; `"none"` summarises all notes), using the as-of view (§15–16): events are rebuilt from only the mentions available before the cutoff, so no attribute, conflict, source count or relationship from a later note can reach the summary. The question is the last admission's chief complaint, which is known at presentation; it is taken from that admission's discharge summary and used **only as the retrieval query**, never as evidence (`summary_query_uses_chief_complaint=False` removes it).
#
# **Evidence selection** (shared by both audiences), filled in priority order until the 3,072-token budget:
# 1. the top events from hybrid retrieval for the question (§16);
# 2. coverage anchors so the history is not purely query-driven: affirmed/historical problems documented in more than one note or in discharge diagnoses, medication starts/stops/holds/changes/restarts (most recent first), procedures and treatments, outcomes, abnormal lab results (latest per analyte), and medications with conflicting or missing key attributes.
#
# **Generation.** One local model, two audience prompts. A single model keeps the two summaries comparable: the only difference is the audience instruction. Output is JSON `{"claims": [{"text", "evidence_ids"}], "unknowns": [...]}`; greedy decoding; output caps 640 (doctor) and 512 (patient) tokens. The patient prompt asks for plain language with the medical term kept in brackets, and forbids advice, new diagnoses, causal statements not in the evidence, and reassurance that removes documented uncertainty.
#
# **Automated claim checking (a prototype, not a factuality verifier).** A claim passes the deterministic gates only if: it cites ≥ 1 evidence ID that was actually given; every date and number in it appears in the cited evidence; frequency/route terms appear in the cited evidence; it names a cited concept; it does not state a NEGATED fact positively; it keeps the uncertainty of POSSIBLE/CONDITIONAL facts; it does not call a stopped/held medication current; its start/stop wording does not contradict the cited medication action; causal wording is backed by a documented reason. An optional local LLM judge then labels each claim SUPPORTED / CONTRADICTED / INSUFFICIENT against its cited evidence only; its answer is parsed strictly (the first word must be exactly one label, so "UNSUPPORTED" or "NOT SUPPORTED" can never be read as SUPPORTED; anything else counts as INSUFFICIENT).
#
# **What this does and does not establish.** These checks are mostly lexical (are the concepts, numbers, dates and polarity of the claim present in the cited evidence lines?) plus a same-family LLM judgement. They do not establish that a claim is entailed by the original source notes, and the cited evidence lines are themselves extracted facts that can be wrong. "Supported" below therefore means *passed automated claim checking*, not *clinically verified*.
#
# **Repair.** Failed claims get one repair attempt (failure reason + cited evidence); claims that still fail are removed and logged. Finally a cross-summary check flags any concept stated with opposite polarity in the doctor and patient summaries.

DOCTOR_SYSTEM = """You write an evidence-grounded longitudinal clinical history for a clinician who will review it.
Use ONLY the evidence items. Each claim is one atomic statement and cites the ids of the evidence items that support it.
Keep dates, numbers, units and drug strengths exactly as in the evidence; describe bounded dates as written (e.g. "on or before").
If an attribute is marked not documented or redacted, say so instead of guessing. Keep uncertainty ("possible") as uncertainty.
Do not state causes unless an evidence item states the reason. Do not give advice, recommendations or new diagnoses.
Cover: active and historical problems, disease course, relevant investigations and values, medication history (starts, stops,
changes), procedures and treatments, outcomes, and unresolved or uncertain items.
Return JSON only: {"claims": [{"text": "...", "evidence_ids": ["E1"]}], "unknowns": ["..."]}. Write 6 to 10 claims."""

PATIENT_SYSTEM = """You explain a patient's own medical history to the patient in plain, friendly language (reading age about 12).
Use ONLY the evidence items. Each claim is one short statement citing the ids of the evidence items that support it.
Explain medical words simply and keep the medical term in brackets, e.g. "a blood thinner (apixaban)".
Keep dates and numbers exactly as in the evidence. If something is not documented or uncertain, say so honestly.
Do not give medical advice, do not reassure beyond the evidence, and do not add causes or diagnoses that are not written.
Return JSON only: {"claims": [{"text": "...", "evidence_ids": ["E1"]}], "unknowns": ["..."]}. Write 5 to 8 claims."""

def fmt_evidence_line(e):
    attrs = []
    for s, v in e["attributes"].items():
        if s in ("duration", "unit") and v["status"] == "NOT_DOCUMENTED":
            continue
        attrs.append(f"{s} {v['value']}" if v["status"] == "DOCUMENTED" else (f"{s} CONFLICTING ({v['value']})" if v["status"] == "CONFLICTING"
                     else f"{s} {v['status'].lower().replace('_', ' ')}"))
    if "abnormal" in e["flags"]:
        attrs.append("flagged abnormal")
    head = f"[{e['short_id']}] {fmt_when(e)} | {e['event_type']} | {e['concept']} | {e['action']}"
    if e["assertion"] != "AFFIRMED":
        head += f" | {e['assertion']}"
    if e.get("reason"):
        head += f" | reason: {e['reason']}"
    return head + (" | " + "; ".join(attrs) if attrs else "") + f' | source: "{(e.get("evidence") or "")[:200]}"'

def coverage_anchors(pid, cutoff):
    evs = [e for e in view_as_of(pid, cutoff).patient_events(pid) if e["experiencer"] == "PATIENT"]   # as-of view: no later mentions
    by = lambda pred, key, n: sorted([e for e in evs if pred(e)], key=key, reverse=True)[:n]
    n_docs = Counter(e["normalized_concept"] for e in evs)        # events are encounter-scoped: count documentations per concept
    probs, seen_c = [], set()
    for e in sorted([e for e in evs if e["event_type"] in ("PROBLEM", "OUTCOME") and e["assertion"] in ("AFFIRMED", "HISTORICAL")
                     and (n_docs[e["normalized_concept"]] > 1 or "DIAGNOSES" in e["sections"] or e["event_type"] == "OUTCOME")],
                    key=lambda e: (str(e["available_at"]), e["ev_id"]), reverse=True):
        if e["normalized_concept"] not in seen_c and len(probs) < 8:   # most recent documentation of each problem
            probs.append(e); seen_c.add(e["normalized_concept"])
    meds = by(lambda e: e["event_type"] == "MEDICATION" and e["action"] in ("STARTED", "STOPPED", "HELD", "CHANGED", "RESTARTED", "PRESCRIBED"), sort_date, 10)
    procs = by(lambda e: e["event_type"] in ("PROCEDURE", "TREATMENT") and e["assertion"] in ("AFFIRMED", "HISTORICAL"), sort_date, 6)
    labs, seen = [], set()
    for e in sorted([e for e in evs if "abnormal" in e["flags"]], key=sort_date, reverse=True):
        if e["normalized_concept"] not in seen:
            labs.append(e); seen.add(e["normalized_concept"])
    gaps = by(lambda e: e["event_type"] == "MEDICATION" and (e["conflicting_attributes"] or {"strength", "frequency"} & set(e["missing_attributes"])), sort_date, 4)
    return probs + meds + procs + labs[:6] + gaps

def plan_evidence(pid, question, cutoff):
    retrieved = retrieve(pid, question, cutoff=cutoff, k=30)
    lines, emap, used, seen = [], {}, 0, set()
    for e in retrieved + coverage_anchors(pid, cutoff):
        if e["ev_id"] in seen:
            continue
        line = fmt_evidence_line(e)
        if used + approx_tokens(line) > CONFIG["summary_evidence_token_budget"]:
            break
        seen.add(e["ev_id"]); lines.append(line); used += approx_tokens(line)
        emap[e["short_id"]] = {"text": line, "event": e}
    return lines, emap


def summary_messages(case, lines, audience):
    system = DOCTOR_SYSTEM if audience == "doctor" else PATIENT_SYSTEM
    user = (f"QUESTION: {case['question']}\nRECORDS AVAILABLE BEFORE: {case['cutoff'][:10]}\n\nEVIDENCE ITEMS:\n" + "\n".join(lines))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]

EVIDENCE = {c["case_id"]: plan_evidence(c["patient_id"], c["question"], c["cutoff"]) for c in SUMMARY_CASES}

def _generation_step():
    if not USE_LLM:
        return {"generations": [], "gen_info": {"ran": False, "reason": "extractor='rule' (no LLM in this run)"}}
    llm = get_llm(); bs = auto_batch_size(llm.model_id)
    cache = JsonlCache(RESTRICTED_DIR / "18_generation_cache" / f"gen_{sha(llm.model_id + DOCTOR_SYSTEM + PATIENT_SYSTEM, 10)}.jsonl")
    jobs = [(f"{c['case_id']}|{aud}|{sha(EVIDENCE[c['case_id']][0], 8)}", c, aud) for c in SUMMARY_CASES for aud in ("doctor", "patient")]
    todo = [j for j in jobs if j[0] not in cache or (CONFIG["retry_failed"] and cache.get(j[0], {}).get("status") != "ok")]
    log(f"summaries: {len(jobs) - len(todo)} cached, {len(todo)} to run")
    for i in tqdm(range(0, len(todo), max(bs, 2)), desc="summaries"):
        part = todo[i:i + max(bs, 2)]
        try:
            raw, parsed = llm_json_batch(llm, [summary_messages(c, EVIDENCE[c["case_id"]][0], aud) for _, c, aud in part],
                                         max(CONFIG["doctor_max_new_tokens"], CONFIG["patient_max_new_tokens"]), bs, CONFIG["json_retries"])
            cache.put_many([(k, {"status": "ok" if p else "json_failed", "raw": r, "parsed": p}) for (k, _, _), r, p in zip(part, raw, parsed)])
        except Exception as e:
            log(f"summary batch error: {type(e).__name__}: {str(e)[:200]}")
            cache.put_many([(k, {"status": "error", "raw": None, "parsed": None, "error": str(e)[:300]}) for k, _, _ in part])
    gens = []
    for key, c, aud in jobs:
        o = cache.get(key) or {}
        claims = [x for x in ((o.get("parsed") or {}).get("claims") or []) if isinstance(x, dict) and x.get("text")]
        gens.append({"key": key, "case_id": c["case_id"], "patient_id": c["patient_id"], "audience": aud, "status": o.get("status", "missing"),
                     "claims": [{"text": str(x["text"]), "evidence_ids": [str(i).strip("[] ") for i in (x.get("evidence_ids") or [])]} for x in claims],
                     "unknowns": (o.get("parsed") or {}).get("unknowns") or [], "evidence_ids": list(EVIDENCE[c["case_id"]][1]),
                     "evidence_tokens": sum(approx_tokens(l) for l in EVIDENCE[c["case_id"]][0])})
    return {"generations": gens, "gen_info": {"ran": True, "model": llm.model_id, "cases": len(SUMMARY_CASES)}}

_gen = run_step("18_generation", {"cases": sha([(c["case_id"], c["cutoff"], c["question"]) for c in SUMMARY_CASES]),
                                  "evidence": sha({k: v[0] for k, v in EVIDENCE.items()}), "model": choose_llm() if USE_LLM else None,
                                  "max_new": [CONFIG["doctor_max_new_tokens"], CONFIG["patient_max_new_tokens"]]}, ["16_embeddings" if EMB else "15_events_graph"],
                _generation_step, retry_if=lambda o: USE_LLM and CONFIG["retry_failed"] and any(g["status"] != "ok" for g in o["generations"]))
GENERATIONS, GEN_INFO = _gen["generations"], _gen["gen_info"]
print("generation:", GEN_INFO, "| statuses:", dict(Counter(g["status"] for g in GENERATIONS)))
