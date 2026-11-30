# longitudinal/ — pipeline 1: longitudinal patient record and timeline

    python longitudinal/run_longitudinal.py --authorized --approval-basis "..." [--compare-models] [--finetune]

Stages (after `common/`): `fact_schema.py` (§8–9 schema, missingness, lexicon, source checks) → `extraction.py` (§10, §12–13
prompt, lab parser, resumable LLM extraction, validation and quarantine) → `temporal.py` (§14 times with precision and basis) →
`events_graph.py` (§15 encounter-scoped events, episodes, graph, as-of views) → `retrieval.py` (§16 event store and hybrid search)
→ `timeline.py` (§17).

Optional:
* `--compare-models` → `extraction_metrics.py` + `model_comparison.py` (§28): the same extraction and timeline with Qwen2.5
  0.5B/1.5B/3B/7B on the held-out test chunks; label-free metrics (and gold P/R/F1 when a human gold file exists); patient
  bootstrap; `results/extraction_model_comparison_*`.
* `--finetune` → `extraction_metrics.py` + `../common/lora_training.py` + `finetune.py` (§29): LoRA/QLoRA for Qwen2.5-1.5B on the
  `dev` split (human gold, else validated teacher output), then base 3-shot / base zero-shot / LoRA / teacher on the same test
  chunks; `results/extraction_finetune_*`. Adapters stay in `restricted/29_finetune/`.

Both experiments export their timelines to `restricted/judge_inputs/` for the LLM judge and the human raters.
