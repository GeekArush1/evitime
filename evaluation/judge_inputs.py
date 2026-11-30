"""§27 (main system): writes the main pipeline's timelines and summaries (before and after claim checking), the cases and the
source excerpts to restricted/judge_inputs/ for the LLM judge and the human-evaluation kit.

Stage file (run by the evaluation pipeline through common/runner.py, in one shared namespace with the other stages).
Uses: SUMMARY_CASES, EVAL_PATIENTS, EVIDENCE, GENERATIONS, final_summary, GLOBAL_VIEW, MAIN_LABEL, timeline_record, summary_rows
Defines: JUDGE_PATIENTS
"""

# The model-comparison and fine-tuning stages add their own systems to the same files (one row per system; re-running replaces
# that system's rows), so the judge and the human raters see every system that was run.
JUDGE_PATIENTS = sorted({c["patient_id"] for c in SUMMARY_CASES} | set(EVAL_PATIENTS))
write_jsonl(JUDGE_DIR / "cases.jsonl", [{"case_id": c["case_id"], "patient_id": c["patient_id"], "cutoff": c["cutoff"], "question": c["question"],
                                        "evidence_lines": EVIDENCE[c["case_id"]][0]} for c in SUMMARY_CASES])
write_jsonl(JUDGE_DIR / "sources.jsonl", [{"patient_id": p, "excerpts": source_excerpts(p)} for p in JUDGE_PATIENTS])
if GENERATIONS:
    _verified = [{"case_id": c["case_id"], "patient_id": c["patient_id"], "audience": a, "status": "ok",
                  "claims": list(final_summary(c["case_id"], a).text.dropna())} for c in SUMMARY_CASES for a in ("doctor", "patient")]
    _unverified = [{"case_id": g["case_id"], "patient_id": g["patient_id"], "audience": g["audience"], "status": g["status"],
                    "claims": [x["text"] for x in g["claims"]]} for g in GENERATIONS]
    upsert_jsonl(JUDGE_DIR / "summaries.jsonl", summary_rows(f"pipeline:{MAIN_LABEL}|after-checking", _verified), f"pipeline:{MAIN_LABEL}|after-checking")
    upsert_jsonl(JUDGE_DIR / "summaries.jsonl", summary_rows(f"pipeline:{MAIN_LABEL}|before-checking", _unverified), f"pipeline:{MAIN_LABEL}|before-checking")
upsert_jsonl(JUDGE_DIR / "timelines.jsonl", [timeline_record(f"pipeline:{MAIN_LABEL}", p, GLOBAL_VIEW.patient_events(p), "all notes")
                                             for p in JUDGE_PATIENTS], f"pipeline:{MAIN_LABEL}")
print(f"judge inputs written to {JUDGE_DIR} (restricted): {len(SUMMARY_CASES)} cases, {len(JUDGE_PATIENTS)} patients")
