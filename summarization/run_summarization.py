#!/usr/bin/env python3
"""Pipeline 2 - evidence-grounded doctor and patient summaries.

For each held-out patient with at least two admissions: the history available BEFORE the last admission (as-of view, no later
information), one evidence set chosen by hybrid retrieval plus coverage anchors, a doctor-facing and a patient-facing summary in
which every claim cites evidence, automated claim checking (deterministic gates + strict LLM judge), one repair pass and a
cross-summary consistency check. Needs the longitudinal record: if pipeline 1 has already run with the same settings, its
results are reloaded from checkpoints; otherwise they are built first.

Optional experiments (evaluated on the held-out summary cases with identical evidence for every system):
  --compare-models   summaries from the same evidence with Qwen2.5 0.5B / 1.5B / 3B / 7B; claim-check metrics, bootstrap CIs, trend report
  --finetune         LoRA/QLoRA fine-tuning of Qwen2.5-1.5B on the teacher's checked claims for training-split cases, then
                     base vs LoRA vs teacher

Examples
  python summarization/run_summarization.py --authorized --approval-basis "<who approved this machine and why>" --data-root /data/mimic
  python summarization/run_summarization.py --authorized --approval-basis "..." --compare-models --finetune
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.runner import COMMON, LONGITUDINAL_CORE, SUMMARIZATION_CORE, FINISH, base_parser, overrides_from_args, main  # noqa: E402


def stages_for(compare_models=False, finetune=False):
    stages = COMMON + LONGITUDINAL_CORE + SUMMARIZATION_CORE
    if compare_models or finetune:
        stages += ["summarization/summary_metrics.py"]
    if compare_models:
        stages += ["summarization/model_comparison.py"]
    if finetune:
        stages += ["common/lora_training.py", "summarization/finetune.py"]
    return stages + FINISH


if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--compare-models", action="store_true", help="summary model-size comparison (GPU; hours)")
    ap.add_argument("--finetune", action="store_true", help="LoRA/QLoRA fine-tuning for summaries + before/after evaluation (GPU)")
    args = ap.parse_args()
    main(stages_for(args.compare_models, args.finetune), overrides_from_args(args, "summarization", needs_peft=args.finetune))
