#!/usr/bin/env python3
"""Pipeline 4 - evaluation package (run after pipelines 1 and 2; everything is reloaded from their checkpoints).

Writes, for the same RUN_DIR:
  results/   software tests, processing summary, demonstration counts, model/configuration table, implementation status
             (aggregate only; scanned for clinical text before the zip export)
  restricted/judge_inputs/       cases, source excerpts, timelines and summaries of every system that was run, for the LLM judge
                                 and the human-evaluation kit
  restricted/annotation_package/ mentions, quarantined facts and summary claims to label (human gold)

Then (separate commands, same approved machine):
  LLM judge     python evaluation/llm_judge/evitime_llm_judge.py --calibrate --out-dir judge_calibration
                python evaluation/llm_judge/evitime_llm_judge.py --run-dir <RUN_DIR> --approval-basis "..."
  Human raters  python evaluation/human_eval/make_rating_sheets.py --run-dir <RUN_DIR> --raters R1 R2 R3 --approval-basis "..."
                python evaluation/human_eval/score_human_ratings.py --run-dir <RUN_DIR>
                python evaluation/llm_judge/evitime_llm_judge.py --run-dir <RUN_DIR> --approval-basis "..." \
                       --human-ratings <RUN_DIR>/restricted/human_eval/human_ratings.csv

Example
  python evaluation/run_evaluation.py --authorized --approval-basis "<who approved this machine and why>" --data-root /data/mimic
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.runner import COMMON, LONGITUDINAL_CORE, SUMMARIZATION_CORE, FINISH, base_parser, overrides_from_args, main  # noqa: E402

EVALUATION = ["evaluation/internal_checks.py", "evaluation/demonstration.py", "evaluation/judge_inputs.py", "evaluation/report.py"]


def stages_for():
    return COMMON + LONGITUDINAL_CORE + SUMMARIZATION_CORE + EVALUATION + FINISH


if __name__ == "__main__":
    args = base_parser(__doc__).parse_args()
    main(stages_for(), overrides_from_args(args, "evaluation"))
