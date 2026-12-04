# evaluation/ — pipeline 4: evaluation

1. **Evaluation package** (after pipelines 1 and 2; same options):

       python evaluation/run_evaluation.py --authorized --approval-basis "..."

   `internal_checks.py` (§19–20: 88 software tests on invented strings, processing summary) → `demonstration.py` (§21: one
   held-out patient, structured display) → `judge_inputs.py` (§27: main system's timelines and summaries, cases, source excerpts)
   → `report.py` (§22–24: model/configuration table, implementation status, restricted annotation package for human gold).

2. **LLM-as-judge** — `llm_judge/evitime_llm_judge.py` (standalone; Prometheus 2 7B by default):

       python evaluation/llm_judge/evitime_llm_judge.py --calibrate --out-dir judge_calibration      # synthetic cases, no MIMIC
       python evaluation/llm_judge/evitime_llm_judge.py --run-dir <RUN_DIR> --approval-basis "..."

   `llm_judge/manual_references.py` holds five INVENTED cases with hand-written summaries/timelines and known corruptions, used
   for calibration and as a format example. Real hand-written references go in `<RUN_DIR>/restricted/manual_references/`.

3. **Human evaluation** — `human_eval/` (protocol and rubric: `human_eval/HUMAN_EVALUATION.md`):

       python evaluation/human_eval/make_rating_sheets.py --run-dir <RUN_DIR> --raters R1 R2 R3 --approval-basis "..."
       python evaluation/human_eval/score_human_ratings.py --run-dir <RUN_DIR>
       python evaluation/llm_judge/evitime_llm_judge.py --run-dir <RUN_DIR> --approval-basis "..." \
              --human-ratings <RUN_DIR>/restricted/human_eval/human_ratings.csv

Run `evaluation/run_evaluation.py` once more at the end so the implementation-status table and the aggregate zip include the
judge and human results.
