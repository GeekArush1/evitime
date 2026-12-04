"""§28 (extraction and timeline): the same pipeline with Qwen2.5 0.5B → 1.5B → 3B → 7B, to test whether quality improves with size.

Stage file (run by longitudinal/run_longitudinal.py --compare-models, through common/runner.py).
Uses: CMP, EVAL_CHUNKS, EVAL_PATIENTS, run_system, finish_system, patient_table, consensus_recall_table, fact_keys,
      cluster_bootstrap, trend_report, plot_metrics, timeline_record, upsert_jsonl
Defines: CMP_RESULTS, SIZE_OF, STATS_28, TREND_28
Writes: results/extraction_model_comparison_{models,metrics,trends}.csv, _report.txt, .png; judge timelines "size:<label>".
"""
# **Design.** One model family (Qwen2.5-Instruct 0.5B, 1.5B, 3B, 7B) so that size is the main difference. Every model gets the
# identical 3-shot extraction prompt, greedy decoding, the same output budget, the same validation (§13: grounding, quarantine,
# attribute scoping, time-phrase attachment), the same temporal rules (§14) and event/graph construction (§15), on the same
# held-out evaluation chunks (common/evaluation_set.py). Models are loaded one at a time and unloaded; outputs are cached per
# batch (resumable). Recorded per model: measured parameter count, precision/quantisation, seconds per chunk and peak GPU memory.
# The summary side of the comparison (same evidence, different generators) is summarization/model_comparison.py.
#
# **Statistics.** 95% intervals from a paired cluster bootstrap over patients (1,000 resamples; the same resample for every
# model). For each metric the report states whether it improves monotonically with size and whether the largest-vs-smallest
# difference interval excludes zero. With few test patients the intervals are wide; the report says so rather than claiming a
# trend it cannot support.

CMP_RESULTS = {}
if not USE_LLM:
    print("extraction model comparison skipped: needs the LLM extractor (this is a CPU debug run with extractor='rule')")
else:
    unload_llm()
    _eval_fp = sha(sorted(EVAL_CHUNK_IDS))
    for _m in CMP["models"]:
        def _cmp_step(m=_m):
            return run_system(m["label"], m["id"], EVAL_CHUNKS, cmp_cache_path(m["label"], m["id"]),
                              load_in_4bit=m.get("load_in_4bit", CMP["load_in_4bit"]))
        try:
            CMP_RESULTS[_m["label"]] = run_step(f"28_cmp_{slug(_m['label'])}", {"model": _m, "chunks": _eval_fp, "prompt": PROMPT_HASH},
                                                ["13_extraction"], _cmp_step)
        except Exception as e:        # e.g. a model that cannot be downloaded or does not fit: reported, the others still run
            log(f"model comparison: {_m['label']} failed ({type(e).__name__}: {str(e)[:300]}); it is reported as not run")
            free_gpu()

if CMP_RESULTS:
    SIZE_OF = {lab: (r["info"].get("parameters_billion") or model_size_billion(next(m["id"] for m in CMP["models"] if m["label"] == lab)))
               for lab, r in CMP_RESULTS.items()}
    order = sorted(CMP_RESULTS, key=lambda l: SIZE_OF[l])
    VIEWS_28 = {lab: finish_system(CMP_RESULTS[lab]["facts"], EVAL_PATIENTS) for lab in order}
    cons = consensus_recall_table({lab: fact_keys(CMP_RESULTS[lab]["facts"]) for lab in order}, EVAL_CHUNKS)
    PT_28 = {lab: patient_table(lab, CMP_RESULTS[lab]["facts"], CMP_RESULTS[lab]["quarantine"], CMP_RESULTS[lab]["chunk_status"],
                                EVAL_CHUNKS, VIEWS_28[lab][1], cons) for lab in order}
    STATS_28 = cluster_bootstrap(PT_28, EXTRACTION_METRICS, CMP["bootstrap"], CMP["seed"], ref_label=order[0])
    MODEL_INFO_28 = pd.DataFrame([{"system": lab, "model_id": CMP_RESULTS[lab]["info"]["model_id"], "parameters_billion": SIZE_OF[lab],
                                   "dtype": CMP_RESULTS[lab]["info"].get("dtype"), "quantization": CMP_RESULTS[lab]["info"].get("quantization"),
                                   "sec_per_chunk": CMP_RESULTS[lab]["info"].get("sec_per_chunk"),
                                   "peak_gpu_memory_gb": CMP_RESULTS[lab]["info"].get("peak_gpu_memory_gb"),
                                   "chunk_status": json.dumps(CMP_RESULTS[lab]["chunk_status"].status.value_counts().to_dict())} for lab in order])
    LINES_28, TREND_28 = trend_report(STATS_28, SIZE_OF)
    not_run = [m["label"] for m in CMP["models"] if m["label"] not in CMP_RESULTS]
    MODEL_INFO_28.to_csv(RESULTS_DIR / "extraction_model_comparison_models.csv", index=False)
    STATS_28.to_csv(RESULTS_DIR / "extraction_model_comparison_metrics.csv", index=False)
    TREND_28.to_csv(RESULTS_DIR / "extraction_model_comparison_trends.csv", index=False)
    (RESULTS_DIR / "extraction_model_comparison_report.txt").write_text(
        f"Extraction/timeline model-size comparison on {len(EVAL_CHUNKS)} chunks / {len(EVAL_PATIENTS)} patients; 95% patient-level bootstrap intervals.\n"
        f"Gold-annotated chunks: {len(GOLD_EXTRACTION)} | filled reference timelines: {sum(1 for r in MANUAL_REFS if r['timeline'])}\n"
        + (f"Models not run: {not_run}\n" if not_run else "")
        + ("No human gold: metrics are label-free reliability measures and agreement, not accuracy.\n" if not GOLD_EXTRACTION else "")
        + "\n".join(LINES_28) + "\n")
    plot_metrics(STATS_28, SIZE_OF, RESULTS_DIR / "extraction_model_comparison.png",
                 f"Extraction + timeline, same pipeline and prompt, model sizes {', '.join(order)} ({len(EVAL_PATIENTS)} test patients, 95% CI)")
    print(MODEL_INFO_28.to_string(index=False))
    print("\n" + "\n".join(LINES_28))
    if not_run:
        print("not run:", not_run)
    for lab in order:
        upsert_jsonl(JUDGE_DIR / "timelines.jsonl", [timeline_record(f"size:{lab}", p, VIEWS_28[lab][1], "evaluation chunks") for p in EVAL_PATIENTS],
                     f"size:{lab}")
