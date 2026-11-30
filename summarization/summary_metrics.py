"""Shared by the summary model comparison and the summary fine-tuning: generate summaries with any model (+ adapter) from FIXED
evidence, and score them per patient.

Stage file (run by summarization/run_summarization.py with --compare-models or --finetune, through common/runner.py).
Uses: EVIDENCE, SUMMARY_CASES, summary_messages, verify_claim, LocalLLM, llm_json_batch, JsonlCache
Defines: CMP, SUMMARY_METRICS, generate_summaries_with, summary_system, generations_as_rows, summary_table
"""
# Every system receives the same evidence lines (planned once by summarization/summaries.py from the main pipeline's events), so
# differences between systems come from generation alone. Metrics (patient-level, for the paired bootstrap):
#
# | Metric | Meaning | Better |
# |---|---|---|
# | summary_json_valid_rate | summaries whose output parsed as the required JSON (after one repair attempt) | higher |
# | claims_per_summary | number of claims | descriptive |
# | claim_check_pass_rate | generated claims that pass the deterministic claim checks (§18: valid citation, dates and numbers in the cited evidence, negation/uncertainty kept, medication action not contradicted, no unsupported causality) | higher |
#
# claim_check_pass_rate is automated checking against the cited evidence lines, not clinical verification; the LLM judge
# (evaluation/llm_judge) and human raters (evaluation/human_eval) grade faithfulness, coverage and readability.

CMP = CONFIG["model_comparison"]
SUMMARY_METRICS = [("summary_json_valid_rate", "s_ok", "s_n", True), ("claims_per_summary", "s_claims", "s_n", None),
                   ("claim_check_pass_rate", "s_pass", "s_claims", True)]


def generate_summaries_with(llm, cases, cache_path, evidence=None):
    """Doctor + patient summary for each case with one model; cached after every batch (resumable). evidence: case_id ->
    (lines, emap); default the main run's EVIDENCE."""
    evidence = EVIDENCE if evidence is None else evidence
    cache = JsonlCache(cache_path); bs = auto_batch_size(llm.model_id)
    jobs = [(f"{c['case_id']}|{a}|{sha(evidence[c['case_id']][0], 8)}", c, a) for c in cases for a in ("doctor", "patient")]
    todo = [j for j in jobs if j[0] not in cache or cache.get(j[0], {}).get("status") != "ok"]
    log(f"summaries with {llm.model_id}{' + adapter' if llm.adapter_path else ''}: {len(jobs) - len(todo)} cached, {len(todo)} to run")
    for i in tqdm(range(0, len(todo), max(bs, 2)), desc="summaries"):
        part = todo[i:i + max(bs, 2)]
        try:
            raw, parsed = llm_json_batch(llm, [summary_messages(c, evidence[c["case_id"]][0], a) for _, c, a in part],
                                         max(CONFIG["doctor_max_new_tokens"], CONFIG["patient_max_new_tokens"]), bs, CONFIG["json_retries"])
            cache.put_many([(k, {"status": "ok" if p else "json_failed", "parsed": p}) for (k, _, _), p in zip(part, parsed)])
        except Exception as e:
            log(f"summary batch error: {type(e).__name__}: {str(e)[:200]}")
            cache.put_many([(k, {"status": "error", "parsed": None}) for k, _, _ in part]); free_gpu()
    out = []
    for key, c, a in jobs:
        o = cache.get(key) or {}
        p = o.get("parsed") or {}
        claims = [x for x in (p.get("claims") or []) if isinstance(x, dict) and x.get("text")]
        out.append({"case_id": c["case_id"], "patient_id": c["patient_id"], "audience": a, "status": o.get("status", "missing"),
                    "claims": [str(x["text"]) for x in claims],
                    "claim_ids": [[str(i).strip("[] ") for i in (x.get("evidence_ids") or [])] for x in claims],
                    "unknowns": [str(u) for u in (p.get("unknowns") or []) if u]})
    return out


def summary_system(label, model_id, cases, cache_path, adapter=None, load_in_4bit=None, evidence=None):
    """One system = one model (+ optional LoRA adapter) generating summaries for `cases`; loaded, run and unloaded."""
    llm = LocalLLM(model_id, adapter_path=adapter, load_in_4bit=load_in_4bit, role=f"summary system {label}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    gens = generate_summaries_with(llm, cases, cache_path, evidence)
    info = dict(llm.info, label=label, seconds=round(time.time() - t0, 1),
                peak_gpu_memory_gb=round(torch.cuda.max_memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else None)
    del llm; free_gpu()
    return {"summaries": gens, "info": info}


def generations_as_rows(gens):
    """The main run's GENERATIONS (summaries.py) in the same row format as generate_summaries_with."""
    return [{"case_id": g["case_id"], "patient_id": g["patient_id"], "audience": g["audience"], "status": g["status"],
             "claims": [c["text"] for c in g["claims"]], "claim_ids": [c["evidence_ids"] for c in g["claims"]],
             "unknowns": g.get("unknowns") or []} for g in gens]


def summary_table(gens, evidence=None):
    """Per-patient counts for SUMMARY_METRICS (claims checked against the evidence the generator was given)."""
    evidence = EVIDENCE if evidence is None else evidence
    rows = []
    for g in gens:
        emap = evidence[g["case_id"]][1]
        passes = [verify_claim({"text": t, "evidence_ids": ids}, emap)[0]
                  for t, ids in zip(g["claims"], g.get("claim_ids") or [[]] * len(g["claims"]))]
        rows.append({"patient_id": g["patient_id"], "s_n": 1, "s_ok": int(g["status"] == "ok"), "s_claims": len(passes), "s_pass": int(sum(passes))})
    return pd.DataFrame(rows).groupby("patient_id").sum(numeric_only=True) if rows else pd.DataFrame()
