"""§29 (summaries): LoRA / QLoRA fine-tuning of a small model to write doctor and patient summaries, then before/after evaluation.

Stage file (run by summarization/run_summarization.py --finetune, through common/runner.py).
Uses: NOTES, ENCOUNTERS, make_summary_case, plan_evidence, summary_messages, verify_claim, GENERATIONS, SUMMARY_CASES, EVIDENCE,
      generate_summaries_with, summary_system, summary_table, train_lora, cluster_bootstrap, verdict_vs_reference
Defines: SFT, SFT_DIR, training_summary_cases, summary_sft_examples, SFT_RESULTS, STATS_29S
Writes: results/summary_finetune_{training.json,history.csv,loss.png,metrics.csv,report.txt}; judge summaries "finetune:summary ...".
"""
# **Training cases** (never the evaluation patients). For every patient of the training split (`dev`) with at least two
# admissions that have a discharge summary, one case per admission after the first: the history available before that
# admission (as-of view, same evidence planning as the main run, §18). Validation cases come from the `val` split the same way.
#
# **Targets: validated distillation.** The main model (the teacher) writes the doctor and patient summary for each training case.
# Only claims that pass the deterministic claim checks (§18: valid citation, dates/numbers in the cited evidence, negation and
# uncertainty kept, medication action not contradicted, no unsupported causality) are kept in the target; a summary is used only
# if at least `min_checked_claims` (3) claims pass. Failed claims never become targets. Without human-written summaries the
# student learns the teacher's checked behaviour, not ground truth.
#
# **Model and training** (trainer: common/lora_training.py). Student `Qwen/Qwen2.5-1.5B-Instruct`; the same prompt format as
# the main run (system prompt per audience + question + evidence lines); target = the JSON {"claims": [...], "unknowns": [...]}.
# LoRA r = 16, α = 32, dropout 0.05 on all attention and MLP projections; loss only on the target tokens; max 4,608 tokens per
# example (longer examples are skipped and counted); AdamW, lr 1e-4, warm-up 3% then cosine, batch 1 × 8 accumulation, 3 epochs,
# gradient clipping 1.0; QLoRA (4-bit NF4 base) on CUDA; best adapter on validation loss.
#
# **Evaluation** on the held-out summary cases with the main run's evidence lines (identical input for every system): student
# base, student + LoRA, and the teacher. Metrics: JSON validity, claims per summary, claim-check pass rate (patient bootstrap,
# LoRA − base with 95% interval). The LLM judge and human raters then grade faithfulness, coverage and readability of the
# exported summaries. Adapters are trained on MIMIC-derived text: they stay in restricted/ and must not be shared.

SFT = CONFIG["summary_finetune"]
SFT_DIR = RESTRICTED_DIR / "29s_summary_finetune"; SFT_DIR.mkdir(parents=True, exist_ok=True)   # adapters: restricted, never shared


def training_summary_cases(split):
    """One case per admission after the first, for patients of `split` with ≥ 2 admissions that have a discharge summary."""
    cases = []
    for pid in sorted(NOTES[NOTES.split == split].patient_id.unique()):
        encs = ENCOUNTERS[(ENCOUNTERS.patient_id == pid) & (ENCOUNTERS.n_discharge > 0)].sort_values("first_note_time")
        for i in range(1, len(encs)):
            cases.append(make_summary_case(pid, encs.iloc[i]))
    return cases


def summary_sft_examples(cases, teacher_gens, evidence, limit, seed):
    """(chat messages, target) pairs from the teacher's summaries, keeping only claims that pass claim checking."""
    by = {(g["case_id"], g["audience"]): g for g in teacher_gens}
    ex, skipped, claims_kept, claims_dropped = [], Counter(), 0, 0
    for c in cases:
        lines_, emap = evidence[c["case_id"]]
        for aud in ("doctor", "patient"):
            g = by.get((c["case_id"], aud))
            if not g or g["status"] != "ok":
                skipped["teacher_output_failed"] += 1; continue
            kept = [{"text": t, "evidence_ids": ids} for t, ids in zip(g["claims"], g["claim_ids"])
                    if verify_claim({"text": t, "evidence_ids": ids}, emap)[0]]
            claims_kept += len(kept); claims_dropped += len(g["claims"]) - len(kept)
            if len(kept) < SFT["min_checked_claims"]:
                skipped["fewer_checked_claims_than_minimum"] += 1; continue
            ex.append((summary_messages(c, lines_, aud), {"claims": kept, "unknowns": g.get("unknowns") or []}))
    random.Random(seed).shuffle(ex)
    return ex[:limit], dict(skipped, claims_kept=claims_kept, claims_dropped_failed_checking=claims_dropped, available=len(ex))


SFT_RESULTS = {}
if not USE_LLM:
    print("summary fine-tuning skipped: needs the LLM (this is a CPU debug run with extractor='rule')")
else:
    try:
        unload_llm()
        TRAIN_CASES = training_summary_cases(SFT["train_split"])
        VAL_CASES = training_summary_cases(SFT["val_split"])
        _eval_pids = {c["patient_id"] for c in SUMMARY_CASES}
        assert MODE == "smoke" or not (_eval_pids & {c["patient_id"] for c in TRAIN_CASES + VAL_CASES}), \
            "summary evaluation patients overlap the fine-tuning training/validation cases"
        print(f"summary fine-tuning cases: {len(TRAIN_CASES)} training ({SFT['train_split']}), {len(VAL_CASES)} validation ({SFT['val_split']})")
        if not TRAIN_CASES:
            raise RuntimeError(f"no training cases in split '{SFT['train_split']}' (patients need ≥ 2 admissions with a discharge summary)")
        TRAIN_EVIDENCE = {c["case_id"]: plan_evidence(c["patient_id"], c["question"], c["cutoff"]) for c in TRAIN_CASES + VAL_CASES}
        _teacher_id = choose_llm()
        _cases_fp = sha([(c["case_id"], c["cutoff"], c["question"]) for c in TRAIN_CASES + VAL_CASES])

        def _teacher_step():
            gens = generate_summaries_with(get_llm(), TRAIN_CASES + VAL_CASES,
                                           SFT_DIR / f"teacher_{sha(_teacher_id + DOCTOR_SYSTEM + PATIENT_SYSTEM, 10)}.jsonl", TRAIN_EVIDENCE)
            return {"summaries": gens}
        _tg = run_step("29s_teacher_summaries", {"teacher": _teacher_id, "cases": _cases_fp,
                                                 "evidence": sha({k: v[0] for k, v in TRAIN_EVIDENCE.items()}),
                                                 "prompts": sha(DOCTOR_SYSTEM + PATIENT_SYSTEM)},
                       ["18_generation"], _teacher_step,
                       retry_if=lambda o: CONFIG["retry_failed"] and any(g["status"] != "ok" for g in o["summaries"]))
        unload_llm()
        SUM_TRAIN_EX, _train_info = summary_sft_examples(TRAIN_CASES, _tg["summaries"], TRAIN_EVIDENCE, SFT["max_train_examples"], SFT["seed"])
        SUM_VAL_EX, _val_info = summary_sft_examples(VAL_CASES, _tg["summaries"], TRAIN_EVIDENCE, SFT["max_val_examples"], SFT["seed"] + 1)
        print(f"summary fine-tuning data: {len(SUM_TRAIN_EX)} training examples {_train_info}; {len(SUM_VAL_EX)} validation examples {_val_info}")
        if not SUM_TRAIN_EX:
            raise RuntimeError("no teacher summary passed claim checking with enough claims to be a training target")
        _data_fp = sha([(m[-1]["content"], t) for m, t in SUM_TRAIN_EX + SUM_VAL_EX])
        _run_dir = SFT_DIR / f"train_{sha([SFT, _data_fp], 10)}"
        _tr = run_step("29s_finetune_train", {"cfg": SFT, "data": _data_fp}, ["29s_teacher_summaries"],
                       lambda: train_lora(SUM_TRAIN_EX, SUM_VAL_EX, SFT, _run_dir))
        SFT_INFO = dict(_tr["train_info"], teacher=_teacher_id, training_cases=len(TRAIN_CASES), validation_cases=len(VAL_CASES),
                        train_selection=_train_info, val_selection=_val_info, target="teacher claims that passed claim checking")
        HIST_S = plot_training_history(_tr["history"], RESULTS_DIR / "summary_finetune_loss.png",
                                       f"LoRA fine-tuning of {SFT['student'].split('/')[-1]} for doctor/patient summaries")
        HIST_S.to_csv(RESULTS_DIR / "summary_finetune_history.csv", index=False)
        (RESULTS_DIR / "summary_finetune_training.json").write_text(json.dumps(SFT_INFO, indent=1, default=str))

        _stu = SFT["student"].split("/")[-1]
        _systems = {f"summary {_stu} base": dict(adapter=None, cache=SFT_DIR / f"eval_base_{slug(_stu)}.jsonl"),
                    f"summary {_stu} + LoRA": dict(adapter=SFT_INFO["adapter"], cache=SFT_DIR / f"eval_lora_{sha([SFT, _data_fp], 10)}.jsonl")}
        _ev_fp = sha({k: v[0] for k, v in EVIDENCE.items()})
        for lab, s_ in _systems.items():
            def _eval_step(lab=lab, s_=s_):
                return summary_system(lab, SFT["student"], SUMMARY_CASES, s_["cache"], adapter=s_["adapter"])
            SFT_RESULTS[lab] = run_step(f"29s_eval_{slug(lab)}", {"evidence": _ev_fp, "adapter": _data_fp if s_["adapter"] else None,
                                                                  "student": SFT["student"]},
                                        ["29s_finetune_train"] if s_["adapter"] else ["18_generation"], _eval_step)
        _teacher_lab = f"summary teacher {MAIN_LABEL}"
        SFT_RESULTS[_teacher_lab] = {"summaries": generations_as_rows(GENERATIONS), "info": GEN_INFO}
    except Exception as e:      # e.g. the student cannot be downloaded, peft missing, or out of memory: reported, the run continues
        log(f"summary fine-tuning not completed ({type(e).__name__}: {str(e)[:300]}); the rest of the run continues")
        SFT_RESULTS = {}; free_gpu()

if SFT_RESULTS:
    _labs = list(SFT_RESULTS)
    _base, _lora = _labs[0], _labs[1]
    ST_29S = {lab: summary_table(SFT_RESULTS[lab]["summaries"]) for lab in _labs}
    STATS_29S = cluster_bootstrap(ST_29S, SUMMARY_METRICS, CMP["bootstrap"], CMP["seed"], ref_label=_base)
    _lines = [f"Summary fine-tuning evaluation on {len(SUMMARY_CASES)} held-out cases x 2 audiences (95% patient bootstrap; same evidence "
              f"for every system). Training targets: teacher claims that passed claim checking "
              f"({SFT_INFO['train_selection'].get('claims_kept', 0)} kept, {SFT_INFO['train_selection'].get('claims_dropped_failed_checking', 0)} dropped).",
              "No human-written summaries: these are automated checks; see the LLM judge and the human evaluation for quality."]
    _lines += verdict_vs_reference(STATS_29S, _lora, _labs, "fine-tuning")
    STATS_29S.to_csv(RESULTS_DIR / "summary_finetune_metrics.csv", index=False)
    (RESULTS_DIR / "summary_finetune_report.txt").write_text("\n".join(_lines) + "\n")
    print("\n".join(_lines))
    for lab in (_base, _lora):
        upsert_jsonl(JUDGE_DIR / "summaries.jsonl", summary_rows(f"finetune:{lab}", SFT_RESULTS[lab]["summaries"]), f"finetune:{lab}")
