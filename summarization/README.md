# summarization/ — pipeline 2: doctor and patient summaries

    python summarization/run_summarization.py --authorized --approval-basis "..." [--compare-models] [--finetune]

Runs the common and longitudinal stages first (reloaded from checkpoints when pipeline 1 has run with the same settings), then:
`summaries.py` (§18: for each held-out patient with ≥ 2 admissions, the history before the last admission; one evidence set from
hybrid retrieval + coverage anchors; doctor and patient summaries with cited claims) → `claim_checking.py` (§18: deterministic
claim checks, strict LLM judge, one repair pass, cross-summary consistency).

Optional:
* `--compare-models` → `summary_metrics.py` + `model_comparison.py` (§28): summaries from the **same evidence** with Qwen2.5
  0.5B/1.5B/3B/7B; JSON validity, claims per summary, claim-check pass rate; patient bootstrap and trend report;
  `results/summary_model_comparison_*`.
* `--finetune` → `summary_metrics.py` + `../common/lora_training.py` + `finetune.py` (§29): training cases = the history before
  every admission after the first, for `dev`-split patients; the main model writes summaries; only claims that pass claim
  checking become targets (≥ 3 per summary); LoRA/QLoRA on Qwen2.5-1.5B; base vs LoRA vs teacher on the held-out cases;
  `results/summary_finetune_*`. Adapters stay in `restricted/29s_summary_finetune/`.

All summaries (main before/after checking, every size, base and LoRA) are exported to `restricted/judge_inputs/summaries.jsonl`.
"Claim checking" is automated checking against the cited evidence, not clinical verification; quality is graded by the LLM
judge and human raters (`../evaluation/`).
