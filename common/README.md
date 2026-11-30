# common/ — shared stages and the stage runner

Every MIMIC pipeline (1 longitudinal, 2 summarization, 4 evaluation) starts with these stages, in this order:

| File | § | What it does |
|---|---|---|
| `config.py` | 1 | all settings (`CONFIG`), run folder `RUN_DIR = <out>/mimic_<mode>`; command-line options arrive as `OVERRIDES` |
| `environment.py` | 2–4 | data-use preflight (stops without `--authorized` + `--approval-basis`), dependency check, utilities, checkpoint store (`run_step`), per-batch LLM cache (`JsonlCache`) |
| `cohort.py` | 5–6 | reproduces the team's MIMIC-IV-Note cohort from the CSVs (seed 42, 40 patients, ≥ 2 admissions, 8-note cap, 60/20/20 split); encounters; `encounter_cutoff` |
| `preprocess.py` | 7 | sections, sentences with offsets, copy-forward links, lab lines, extraction chunks |
| `evaluation_set.py` | 27 | summary cases, the held-out evaluation chunks (whole test patients), gold/reference templates, judge-input helpers, safe aggregate export |
| `llm_runtime.py` | 11 | local LLM runtime: model choice, batching, OOM handling, 4-bit, LoRA adapters, JSON parsing/repair |
| `stats.py` | — | paired patient-level cluster bootstrap, size-trend statements, metric plots |

Used only by some pipelines: `lora_training.py` (LoRA/QLoRA trainer for both fine-tunings) and `finish.py` (last stage of every
pipeline: unload models, aggregate export).

`runner.py` is the only regular Python module here: it runs a list of stage files in one shared namespace
(`run_stages(stages, overrides)`) and defines the command-line options common to all pipelines (`base_parser`). See the
repository README, section 7.
