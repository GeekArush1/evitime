"""§22-§24: model/configuration table, implementation status, restricted annotation package for human labelling.

Stage file (run by the evaluation pipeline through common/runner.py, in one shared namespace with the other stages).
Uses: everything defined by the earlier stages
Defines: MODEL_TABLE, ENV_RECORD, STATUS_TABLE, ANN_DIR
"""

# ## 22. Model and configuration table (recorded at run time)
#
# Values come from the loaded objects, not from documentation. The main pipeline is inference-only; the optional LoRA fine-tuning
# stages record their own training settings (optimizer, learning rate, batch size, epochs, loss) in results/*_finetune_training.json.

def _row(component, model, role, **kw):
    return {"component": component, "model / method": model, "role": role, **kw}

MODEL_TABLE = [
    _row("A. Preprocessing", "rule-based (regex section whitelist, sentence splitter)", "sections, sentences, copy-forward, chunks",
         settings=f"chunk_max_chars={CONFIG['chunk_max_chars']}; skipped sections={CONFIG['skip_sections_for_llm']}"),
    _row("B. Fact extraction", EXTRACTION_INFO.get("model_id") or EXTRACTION_INFO.get("extractor"), "schema-guided atomic fact extraction (3-shot)",
         settings=json.dumps({k: EXTRACTION_INFO.get(k) for k in ("parameters_billion", "dtype", "quantization", "tokenizer", "max_position_embeddings",
                              "batch_size", "extract_max_new_tokens", "prompt_tokens_mean", "decoding", "gpu_memory_after_load_gb") if k in EXTRACTION_INFO})),
    _row("B'. Lab tables", "deterministic parser (regex)", "INVESTIGATION facts from MIMIC lab panels", settings="exact spans; unit NOT_DOCUMENTED"),
    _row("C. Normalisation", "clinical lexicon (~250 concepts) + fuzzy match ≥0.9", "concept, frequency, route normalisation", settings="no UMLS licence needed"),
    _row("B''. Source checks", "deterministic cue rules (check_semantics)", "span, concept, negation, hedging, family, medication action vs. evidence",
         settings="failures quarantined; attributes and time phrases must belong to their own mention"),
    _row("D. Temporal", "LLM-quoted phrase + deterministic rules", "interval + precision + basis (EXPLICIT_DATE … CONSERVATIVE_BOUND … UNKNOWN)",
         settings="admission start never assumed; history never dated from the note"),
    _row("E. Graph", "NetworkX MultiDiGraph; edges labelled DOCUMENTED / TEMPORAL_DERIVED / HEURISTIC", "encounter-scoped events; BEFORE/OVERLAPS/SAME_EPISODE/REDOCUMENTED_LATER/TREATS/STOPPED_DUE_TO/SUPPORTED_BY",
         settings=f"episode_gap_days={CONFIG['episode_gap_days']}"),
    _row("F. Event store", "pandas table + EventView (concept index, adjacency); as-of views per patient/cutoff", "metadata filters, time-safe views",
         settings="views rebuilt from mentions available before the cutoff"),
    _row("G. Sparse retrieval", "BM25", "lexical ranking", settings=f"k1={CONFIG['bm25_k1']}, b={CONFIG['bm25_b']}, depth={CONFIG['fusion_depth']}"),
    _row("G. Dense retrieval", ENCODER.info["model_id"] if ENCODER else f"{CONFIG['embed_model_id']} (NOT LOADED)", "event embeddings",
         settings=json.dumps(ENCODER.info) if ENCODER else "stage disabled in this run"),
    _row("G. Fusion", "weighted RRF", "BM25 + dense + recency", settings=f"k={CONFIG['rrf_k']}; weights 1/1/{CONFIG['recency_weight']}"),
    _row("G. Reranking", RERANKER.info["model_id"] if RERANKER else f"{CONFIG['rerank_model_id']} (NOT LOADED)", "cross-encoder",
         settings=json.dumps(RERANKER.info) if RERANKER else "stage disabled in this run"),
    _row("G. Graph expansion", "1-hop over SAME_EPISODE/TREATS/STOPPED_DUE_TO", "adds related events",
         settings=f"max_extra={CONFIG['graph_max_extra']}, decay={CONFIG['graph_decay']}, final_k={CONFIG['final_k']}"),
    _row("I/J. Summaries", GEN_INFO.get("model") or "not run", "doctor + patient summaries from one evidence set",
         settings=f"evidence budget={CONFIG['summary_evidence_token_budget']} tok; max_new={CONFIG['doctor_max_new_tokens']}/{CONFIG['patient_max_new_tokens']}; greedy"),
    _row("K. Claim checking", "deterministic gates + same-model LLM judge (strict label parsing)", "automated claim checking (prototype); repair once",
         settings=f"judge={CONFIG['enable_llm_verifier']}, repair={CONFIG['enable_repair']}"),
]
MODEL_TABLE = pd.DataFrame(MODEL_TABLE)
MODEL_TABLE.to_csv(RESULTS_DIR / "model_configuration_table.csv", index=False)
ENV_RECORD = {**ENV, "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__, "pandas": pd.__version__,
              "training": "main pipeline: none (inference only); optional LoRA stages: see results/*_finetune_training.json", "code_version": CODE_VERSION, "prompt_sha256": PROMPT_HASH}
(RESULTS_DIR / "environment.json").write_text(json.dumps(ENV_RECORD, indent=1, default=str))
print(MODEL_TABLE.to_string(index=False, max_colwidth=90))

# ## 23. Implementation status (generated from this run)

def _st(ok, ran_note="ran in this run", miss="not run in this run"):
    return "implemented · " + (ran_note if ok else miss)

def _ran(result_file):
    """Optional stages are run by their own commands; their status is read from the results they wrote."""
    return "implemented · " + ("results present" if (RESULTS_DIR / result_file).exists() else "not run yet for this RUN_DIR")

STATUS_TABLE = pd.DataFrame([
    ("A. Preprocessing", _st(len(CHUNKS) > 0), f"{len(NOTES)} notes → {len(CHUNKS)} chunks"),
    ("B. Atomic fact extraction", _st(USE_LLM, "LLM", "rule extractor only (debug)"),
     f"{len(FACTS)} accepted facts, {len(QUARANTINE)} quarantined; chunk status {VALIDATION['chunk_status']}"),
    ("C. Medication metadata & missingness (attributes scoped to their own mention)", _st(VALIDATION["medication_facts"] > 0),
     f"{VALIDATION['medication_facts']} medication mentions; values rejected: {VALIDATION['values_rejected_not_in_source']} not in source, "
     f"{VALIDATION['values_rejected_belong_to_other_mention']} belonging to another mention"),
    ("D. Hybrid temporal normalisation (only grounded, attached phrases)", _st(len(TIMES) > 0),
     f"{json.dumps(TEMPORAL_STATS['basis'])}; phrases removed: {VALIDATION['time_phrases_removed']}"),
    ("E. Encounter-scoped events & temporal graph (heuristic graph; edges labelled by basis)", _st(len(EVENTS) > 0), json.dumps(GRAPH_CHECKS["edges_by_type_and_basis"])),
    ("F. Searchable event store + as-of views", _st(len(EVENT_STORE) > 0), f"{len(EVENT_STORE)} events; leakage prevented: {LEAK_PREVENTED}"),
    ("G. Hybrid RAG", _st(True), json.dumps(RETRIEVAL_STAGES)),
    ("H. Timeline visualisation", _st(DEMO_PID is not None), "table + plot; undated events separate"),
    ("I. Doctor summary", _st(bool(GENERATIONS)), f"{VERIFY_STATS.get('delivered_claims_by_audience', {}).get('doctor', 0)} verified claims"),
    ("J. Patient summary", _st(bool(GENERATIONS)), f"{VERIFY_STATS.get('delivered_claims_by_audience', {}).get('patient', 0)} verified claims"),
    ("K. Automated claim checking & repair (prototype)", _st(len(VER) > 0), json.dumps({k: VERIFY_STATS.get(k) for k in ('claims_generated', 'supported_before_repair', 'repaired_and_supported', 'removed_after_repair')})),
    ("Internal validation & software tests", _st(True), f"{int(TESTS.passed.sum())}/{len(TESTS)} tests passed"),
    ("Extraction/timeline model-size comparison", _ran("extraction_model_comparison_metrics.csv"),
     "longitudinal/run_longitudinal.py --compare-models; label-free metrics, gold P/R/F1 only with a human gold file"),
    ("Extraction fine-tuning (LoRA/QLoRA)", _ran("extraction_finetune_metrics.csv"), "longitudinal/run_longitudinal.py --finetune"),
    ("Summary model-size comparison", _ran("summary_model_comparison_metrics.csv"), "summarization/run_summarization.py --compare-models"),
    ("Summary fine-tuning (LoRA/QLoRA)", _ran("summary_finetune_metrics.csv"), "summarization/run_summarization.py --finetune"),
    ("LLM-as-judge", _ran("judge_scores_by_system.csv"), "evaluation/llm_judge/evitime_llm_judge.py (inputs written by evaluation/judge_inputs.py)"),
    ("Human evaluation", _ran("human_eval_scores_by_system.csv"), "evaluation/human_eval/ (blinded rating sheets, scoring, inter-rater agreement)"),
], columns=["stage", "status", "this run"])
STATUS_TABLE.to_csv(RESULTS_DIR / "implementation_status.csv", index=False)
print(STATUS_TABLE.to_string(index=False, max_colwidth=110))

# ## 24. Annotation package for the evaluation phase (restricted) and safe aggregate export
#
# **Annotation package** (written under `restricted/annotation_package/`, never exported): for the held-out test patients, every extracted mention with its note ID, offsets and evidence quote, the events, and every summary claim with its cited evidence; plus all quarantined facts with their reasons (so reviewers can also measure how often quarantine rejected correct facts); with blank label columns and the label definitions. Annotators with credentialed access label these locally; gold labels then enable the deferred metrics.
#
# **Safe export.** `evitime_results_aggregate.zip` contains only `results/` (counts, configuration, status tables, software tests). Before zipping, every results file is scanned for any source sentence of ≥ 40 characters; the export is refused if one is found.

ANN_DIR = RESTRICTED_DIR / "annotation_package"; ANN_DIR.mkdir(exist_ok=True)
test_pids = set(NOTES[NOTES.split == "test"].patient_id)
with open(ANN_DIR / "mentions_to_label.jsonl", "w", encoding="utf-8") as fh:
    for f in FACTS:
        if f["patient_id"] in test_pids:
            fh.write(json.dumps({**{k: f.get(k) for k in ("fact_id", "patient_id", "note_id", "section", "span_start", "span_end", "evidence", "event_type",
                                                          "normalized_concept", "assertion", "action", "attributes", "time_precision", "event_start", "event_end")},
                                 "label_correct": None, "label_corrected_fields": None}, default=str) + "\n")
with open(ANN_DIR / "quarantined_facts_to_review.jsonl", "w", encoding="utf-8") as fh:
    for q in QUARANTINE:
        fh.write(json.dumps({**{k: q.get(k) for k in ("fact_id", "patient_id", "note_id", "section", "evidence", "event_type", "concept",
                                                      "assertion", "action", "attributes", "quarantine")},
                             "label_actually_correct": None}, default=str) + "\n")
with open(ANN_DIR / "summary_claims_to_label.jsonl", "w", encoding="utf-8") as fh:
    for r in VER[VER.patient_id.isin(test_pids)].itertuples():
        emap = EVIDENCE[r.case_id][1]
        fh.write(json.dumps({"case_id": r.case_id, "audience": r.audience, "stage": r.stage, "claim": r.text, "evidence": [emap[i]["text"] for i in r.evidence_ids if i in emap],
                             "system_supported": bool(r.supported), "label_supported": None, "label_error_type": None}, default=str) + "\n")
(ANN_DIR / "LABELS.md").write_text("""Mention labels: label_correct ∈ {correct, partially_correct, wrong, not_a_fact}; label_corrected_fields lists fields to fix.
Claim labels: label_supported ∈ {supported, partially_supported, unsupported, contradicted}; label_error_type ∈ {hallucinated_value, wrong_time,
dropped_negation, dropped_uncertainty, wrong_patient, unsupported_causality, omission, other}. Missingness statuses as defined in §8.""")
(ANN_DIR / "events.jsonl").write_text("\n".join(json.dumps(e, default=str) for e in EVENTS if e["patient_id"] in test_pids))
print(f"annotation package: {sum(1 for f in FACTS if f['patient_id'] in test_pids)} mentions, {len(QUARANTINE)} quarantined facts, "
      f"{int(VER.patient_id.isin(test_pids).sum()) if len(VER) else 0} claims → {ANN_DIR} (restricted)")
