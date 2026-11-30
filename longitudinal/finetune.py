"""§29: LoRA / QLoRA fine-tuning of a small model for fact extraction, then before/after evaluation on the held-out chunks.

Stage file (run by longitudinal/run_longitudinal.py --finetune through common/runner.py, in one shared namespace with the other stages).
Uses: FACTS, QUARANTINE, CHUNK_STATUS, CHUNKS, EVAL_CHUNKS, GOLD_EXTRACTION, SYSTEM_PROMPT, chunk_user_message, train_lora,
      run_system, finish_system, patient_table, cluster_bootstrap, verdict_vs_reference
Defines: FT, FT_DIR, build_ft_messages, compact_target, build_sft_examples, FT_RESULTS, STATS_29
Writes: results/extraction_finetune_{training.json,history.csv,loss.png,metrics.csv,report.txt}; judge timelines "finetune:<label>".
"""

# ## 29. Extraction fine-tuning: LoRA / QLoRA for fact extraction, then before/after evaluation
#
# **Targets.** A training example is one chunk (training split only, `dev`) and its target JSON in the extraction format (§10).
# * `targets="auto"`: human gold for training-split chunks in `gold_extraction.jsonl` where available, otherwise the **validated** output of the main run's model (the teacher). Teacher examples are used only if the chunk parsed, none of its facts was quarantined, and no attribute value or time phrase was rejected; rejected values are never in a target. Chunks with no facts make up at most 15% of examples. This is *validated distillation*: without gold the student learns the teacher's validated behaviour, not ground truth.
# * Validation examples come from the `val` split (loss only); evaluation uses the held-out test-split chunks, which are never trained on.
#
# **Model and training** (trainer: common/lora_training.py). Student `Qwen/Qwen2.5-1.5B-Instruct`; on CUDA the base is loaded in 4-bit NF4 (QLoRA), on CPU in fp32 (plain LoRA, for debugging only). LoRA r = 16, α = 32, dropout 0.05 on all attention and MLP projections. Zero-shot prompt (the §10 system prompt without examples) so prompt + chunk + target fit in 2,048 tokens; longer examples are skipped and counted. Loss only on the target tokens. AdamW, lr 2e-4, linear warm-up (3%) then cosine decay, batch 1 × 8 accumulation steps, 2 epochs, gradient clipping 1.0, gradient checkpointing; bf16 on Ampere or newer, fp16 with loss scaling on T4/P100. Validation loss every 100 optimizer steps and at each epoch end; the best adapter (lowest validation loss) is kept. State is saved at each validation so an interrupted run resumes.
#
# **Evaluation (same test chunks, same validation, same metrics as the model comparison):** student base 3-shot, student base zero-shot, **student + LoRA zero-shot**, and the teacher. Also reported: agreement with the teacher (F1 over concept + type), which measures fidelity of the distillation, not accuracy. Paired patient-level bootstrap of LoRA − base. Adapters are trained on MIMIC text: they stay in `restricted/` and must not be uploaded or shared.

FT = CONFIG["finetune"]
FT_DIR = RESTRICTED_DIR / "29_finetune"; FT_DIR.mkdir(parents=True, exist_ok=True)   # adapters: restricted, never shared

def build_ft_messages(ch):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": chunk_user_message(ch)}]

def compact_target(facts):
    out = []
    for f in sorted(facts, key=lambda x: (x["span_start"] if x["span_start"] is not None else 0)):
        item = {"evidence": f["evidence"], "event_type": f["event_type"], "concept": f["concept"], "assertion": f["assertion"],
                "action": f["action"], "time_expression": f.get("time_expression"), "reason": f.get("reason")}
        if f.get("experiencer") not in (None, "PATIENT"):
            item["experiencer"] = f["experiencer"]
        if f["event_type"] in ("MEDICATION", "INVESTIGATION"):
            attrs = {}
            for s_, v in f["attributes"].items():
                if v.get("status") == "DOCUMENTED" and v.get("value"):
                    attrs[s_] = v["value"]
                elif v.get("status") in ("REDACTED", "EXPLICIT_UNKNOWN", "AMBIGUOUS"):
                    attrs[s_] = {"status": v["status"]}
            item["attributes"] = attrs
        out.append(item)
    return {"facts": out}

def gold_target(g):
    return {"facts": [x for x in g.get("facts", []) if isinstance(x, dict) and x.get("concept")]}

def build_sft_examples(split, limit, seed):
    """(chunk record, target dict, source) for one split. Never includes evaluation chunks."""
    ch = CHUNKS[(CHUNKS.split == split) & ~CHUNKS.chunk_id.isin(EVAL_CHUNK_IDS)]
    st = CHUNK_STATUS.set_index("chunk_id")
    by_chunk, q_chunks = {}, {q["chunk_id"] for q in QUARANTINE}
    for f in FACTS:
        if f["extraction_method"] != "regex_lab":
            by_chunk.setdefault(f["chunk_id"], []).append(f)
    ex, empty, skipped = [], [], Counter()
    for c in ch.to_dict("records"):
        if FT["targets"] in ("auto", "gold") and c["chunk_id"] in GOLD_EXTRACTION:
            ex.append((c, gold_target(GOLD_EXTRACTION[c["chunk_id"]]), "gold")); continue
        if FT["targets"] == "gold":
            continue
        if c["chunk_id"] not in st.index or st.loc[c["chunk_id"], "status"] != "ok":
            skipped["teacher_output_failed"] += 1; continue
        if c["chunk_id"] in q_chunks:
            skipped["chunk_had_quarantined_fact"] += 1; continue
        fs = by_chunk.get(c["chunk_id"], [])
        if any(a.get("rejected_because") for f in fs for a in f["attributes"].values()) or any(f.get("time_expression_rejected") for f in fs):
            skipped["chunk_had_rejected_value_or_time"] += 1; continue
        (ex if fs else empty).append((c, compact_target(fs), "teacher"))
    rng = random.Random(seed)
    rng.shuffle(ex); rng.shuffle(empty)
    total = min(limit, len(ex) + len(empty))
    n_empty = min(len(empty), int(FT["empty_target_fraction_max"] * total))    # at most 15% of the examples have no facts
    n_ex = min(len(ex), total - n_empty)
    out = ex[:n_ex] + empty[:n_empty]
    rng.shuffle(out)
    return out, dict(skipped, empty_available=len(empty), empty_used=n_empty)


FT_RESULTS = {}
if not USE_LLM:
    print("extraction fine-tuning skipped: needs the LLM extractor (this is a CPU debug run with extractor='rule')")
else:
    try:
        unload_llm()
        TRAIN_EX, train_skips = build_sft_examples(FT["train_split"], FT["max_train_examples"], FT["seed"])
        VAL_EX, _ = build_sft_examples(FT["val_split"], FT["max_val_examples"], FT["seed"] + 1)
        _src = Counter(s for _, _, s in TRAIN_EX)
        print(f"fine-tuning data: {len(TRAIN_EX)} training examples ({dict(_src)}), {len(VAL_EX)} validation examples; skipped: {train_skips}")
        _data_fp = sha([(c["chunk_id"], t) for c, t, _ in TRAIN_EX + VAL_EX])
        _tr = run_step("29_finetune_train", {"cfg": FT, "data": _data_fp}, ["13_extraction"],
                       lambda: train_lora([(build_ft_messages(c), t) for c, t, _ in TRAIN_EX], [(build_ft_messages(c), t) for c, t, _ in VAL_EX], FT,
                                          FT_DIR / f"train_{sha([FT, _data_fp], 10)}"))
        FT_INFO = dict(_tr["train_info"], train_sources=dict(_src), teacher=MAIN_MODEL_ID, skipped=train_skips)
        HIST = plot_training_history(_tr["history"], RESULTS_DIR / "extraction_finetune_loss.png",
                                     f"LoRA fine-tuning of {FT['student'].split('/')[-1]} for extraction")
        HIST.to_csv(RESULTS_DIR / "extraction_finetune_history.csv", index=False)
        (RESULTS_DIR / "extraction_finetune_training.json").write_text(json.dumps(FT_INFO, indent=1, default=str))
        adapter = FT_INFO["adapter"]
        _stu_label = FT["student"].split("/")[-1]
        _cmp_match = next((m for m in CMP["models"] if m["id"] == FT["student"]), None)
        systems = {
            f"{_stu_label} base 3-shot": dict(build=None, adapter=None,
                                              cache=cmp_cache_path(_cmp_match["label"], FT["student"]) if _cmp_match else FT_DIR / "eval_base_fewshot.jsonl"),
            f"{_stu_label} base zero-shot": dict(build=build_ft_messages, adapter=None, cache=FT_DIR / "eval_base_zeroshot.jsonl"),
            f"{_stu_label} + LoRA zero-shot": dict(build=build_ft_messages, adapter=adapter, cache=FT_DIR / f"eval_lora_{sha([FT, _data_fp], 10)}.jsonl"),
        }
        for lab, s_ in systems.items():
            def _ft_eval(lab=lab, s_=s_):
                return run_system(lab, FT["student"], EVAL_CHUNKS, s_["cache"], build=s_["build"], adapter=s_["adapter"])
            FT_RESULTS[lab] = run_step(f"29_eval_{slug(lab)}", {"chunks": sha(sorted(EVAL_CHUNK_IDS)), "adapter": _data_fp if s_["adapter"] else None,
                                                                "prompt": PROMPT_HASH, "build": "zero-shot" if s_["build"] else "3-shot"},
                                       ["29_finetune_train"] if s_["adapter"] else ["13_extraction"], _ft_eval)
        _teacher_label = f"teacher {MAIN_LABEL} 3-shot"
        FT_RESULTS[_teacher_label] = {"facts": [f for f in FACTS if f["chunk_id"] in EVAL_CHUNK_IDS],
                                      "quarantine": [q for q in QUARANTINE if q["chunk_id"] in EVAL_CHUNK_IDS],
                                      "chunk_status": CHUNK_STATUS[CHUNK_STATUS.chunk_id.isin(EVAL_CHUNK_IDS)], "info": EXTRACTION_INFO}
    except Exception as e:      # e.g. the student cannot be downloaded, peft missing, or out of memory: reported, the run continues
        log(f"extraction fine-tuning not completed ({type(e).__name__}: {str(e)[:300]}); the rest of the run continues")
        FT_RESULTS = {}; free_gpu()

if FT_RESULTS:
    labs = list(FT_RESULTS)
    VIEWS_29 = {lab: finish_system(FT_RESULTS[lab]["facts"], EVAL_PATIENTS) for lab in labs}
    teacher_keys = fact_keys(FT_RESULTS[_teacher_label]["facts"])
    PT_29 = {}
    for lab in labs:
        pt = patient_table(lab, FT_RESULTS[lab]["facts"], FT_RESULTS[lab]["quarantine"], FT_RESULTS[lab]["chunk_status"], EVAL_CHUNKS, VIEWS_29[lab][1], {})
        if lab != _teacher_label:
            k = fact_keys(FT_RESULTS[lab]["facts"])
            agr = pd.DataFrame([{"patient_id": p, "a_tp2": 2 * len(k.get(c, set()) & teacher_keys.get(c, set())),
                                 "a_den": len(k.get(c, set())) + len(teacher_keys.get(c, set()))}
                                for c, p in zip(EVAL_CHUNKS.chunk_id, EVAL_CHUNKS.patient_id)]).groupby("patient_id").sum()
            pt = pt.join(agr, how="left").fillna(0)
        PT_29[lab] = pt
    FT_METRICS = [m for m in EXTRACTION_METRICS if m[0] != "consensus_recall"] + [("agreement_with_teacher_f1", "a_tp2", "a_den", True)]
    base_lab = f"{_stu_label} base zero-shot"
    STATS_29 = cluster_bootstrap(PT_29, FT_METRICS, CMP["bootstrap"], CMP["seed"], ref_label=base_lab)
    ft_lab = f"{_stu_label} + LoRA zero-shot"
    lines = [f"Extraction fine-tuning evaluation on {len(EVAL_CHUNKS)} test chunks / {len(EVAL_PATIENTS)} patients (95% patient bootstrap); "
             f"training targets: {FT_INFO['train_sources']}" + ("" if GOLD_EXTRACTION else " | no human gold: label-free metrics and teacher agreement only")]
    lines += verdict_vs_reference(STATS_29, ft_lab, labs, "fine-tuning")
    STATS_29.to_csv(RESULTS_DIR / "extraction_finetune_metrics.csv", index=False)
    (RESULTS_DIR / "extraction_finetune_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    for lab in labs:
        upsert_jsonl(JUDGE_DIR / "timelines.jsonl", [timeline_record(f"finetune:{lab}", p, VIEWS_29[lab][1], "evaluation chunks") for p in EVAL_PATIENTS],
                     f"finetune:{lab}")
