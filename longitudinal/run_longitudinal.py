#!/usr/bin/env python3
"""Pipeline 1 - longitudinal patient record and timeline from MIMIC-IV-Note.

Builds, for every patient of the cohort: atomic clinical facts with evidence spans (local LLM, validated and quarantined when
the source contradicts them), medication/lab attributes with explicit missingness, normalised times with their precision,
encounter-scoped events with an episode graph, a searchable event store with hybrid retrieval, and a chronological timeline.

Optional experiments (both use the held-out test split for evaluation; nothing evaluated is ever trained on):
  --compare-models   the same extraction + timeline with Qwen2.5 0.5B / 1.5B / 3B / 7B; patient-bootstrap CIs and a size-trend report
  --finetune         LoRA/QLoRA fine-tuning of Qwen2.5-1.5B for extraction (validated distillation, or human gold if present),
                     then base vs LoRA vs teacher on the same test chunks

Examples
  python longitudinal/run_longitudinal.py --authorized --approval-basis "<who approved this machine and why>" --data-root /data/mimic
  python longitudinal/run_longitudinal.py --authorized --approval-basis "..." --compare-models --finetune
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.runner import COMMON, LONGITUDINAL_CORE, FINISH, base_parser, overrides_from_args, main  # noqa: E402


def stages_for(compare_models=False, finetune=False):
    stages = COMMON + LONGITUDINAL_CORE
    if compare_models or finetune:
        stages += ["longitudinal/extraction_metrics.py"]
    if compare_models:
        stages += ["longitudinal/model_comparison.py"]
    if finetune:
        stages += ["common/lora_training.py", "longitudinal/finetune.py"]
    return stages + FINISH


if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--compare-models", action="store_true", help="extraction/timeline model-size comparison (GPU; hours)")
    ap.add_argument("--finetune", action="store_true", help="LoRA/QLoRA fine-tuning for extraction + before/after evaluation (GPU)")
    args = ap.parse_args()
    main(stages_for(args.compare_models, args.finetune), overrides_from_args(args, "longitudinal", needs_peft=args.finetune))
