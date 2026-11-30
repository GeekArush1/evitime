# EviTime — evidence-grounded longitudinal patient records and summaries

**Project 7I · Longitudinal Patient Record & Clinical Timeline AI · NLP for Healthcare, IIIT Hyderabad · Team SOS: Arush Sachdeva, Swarang Joshi**

EviTime turns a patient's clinical notes into (1) a longitudinal, searchable record — atomic facts with evidence spans,
medication/lab attributes with explicit missingness, normalised times with their precision, an event graph and a timeline —
and (2) doctor-facing and patient-facing summaries in which every claim cites its evidence and passes automated claim checking.
All models run locally; no clinical text is sent to any external service.

The repository has four pipelines, each in its own folder:

| # | Pipeline | Folder | Entry point | What it produces |
|---|---|---|---|---|
| 1 | Longitudinal record + timeline | `longitudinal/` | `run_longitudinal.py` | facts, times, events, graph, search, timelines; optional model-size comparison and LoRA fine-tuning for extraction |
| 2 | Summarization | `summarization/` | `run_summarization.py` | doctor + patient summaries with claim checking; optional model-size comparison and LoRA fine-tuning for summaries |
| 3 | GUI (report portal) | `gui/` | `scripts/dev_portal.py` | web app for uploaded reports: timeline linked to source sentences, Q&A, verified summaries |
| 4 | Evaluation | `evaluation/` | `run_evaluation.py`, `llm_judge/`, `human_eval/` | software tests, demonstration, status/annotation packages, LLM-as-judge, blinded human evaluation |

Pipelines 1, 2 and 4 run on **MIMIC-IV-Note v2.2**. Pipeline 3 is an independent package for uploaded reports (see `gui/README.md`).

---

## Contents
1. [Data: MIMIC-IV-Note](#1-data-mimic-iv-note)
2. [Data use (read before running)](#2-data-use-read-before-running)
3. [Installation and tested versions](#3-installation-and-tested-versions)
4. [How to run](#4-how-to-run)
5. [Outputs](#5-outputs)
6. [Configuration, resuming and hardware](#6-configuration-resuming-and-hardware)
7. [How the code is organised](#7-how-the-code-is-organised)
8. [Evaluation design](#8-evaluation-design)
9. [Testing](#9-testing)
10. [Limitations](#10-limitations)

---

## 1. Data: MIMIC-IV-Note

* **Dataset:** MIMIC-IV-Note: Deidentified free-text clinical notes, version 2.2 — **https://physionet.org/content/mimic-iv-note/2.2/**
  (Johnson, A., Pollard, T., Horng, S., Celi, L. A., & Mark, R. (2023). PhysioNet. https://doi.org/10.13026/1n74-ne17).
* **Access:** credentialed PhysioNet users only. Each person needs their own PhysioNet credentialing, the CITI course
  "Data or Specimens Only Research", and must sign the PhysioNet Credentialed Health Data Use Agreement 1.5.0 on the project page.
* **Download** (after signing, with your own PhysioNet account):

  ```bash
  wget -r -N -c -np --user <your-physionet-username> --ask-password https://physionet.org/files/mimic-iv-note/2.2/
  ```

  This creates `physionet.org/files/mimic-iv-note/2.2/note/` with `discharge.csv.gz`, `discharge_detail.csv.gz`,
  `radiology.csv.gz` and `radiology_detail.csv.gz` (uncompressed `.csv` files also work).
* **Point the pipelines at it** with `--data-root <folder that contains physionet.org/...>` (or `export MIMIC_DATA_ROOT=...`).
  The folder is searched recursively; if several copies exist, the one under `mimic-iv-note/2.2/` is used.

Cohort (default `--mode pilot`, identical to the team's loader): seed 42; 40 patients with at least two distinct admissions
(`hadm_id`); at most 8 notes per patient; patients split 60/20/20 into `dev` / `val` / `test`. `--mode smoke` uses 2 patients
(debugging); `--mode full` uses 150 patients and no note cap (edit `CONFIG["cohort"]` for other sizes).

## 2. Data use (read before running)

* Process MIMIC **only** in an environment that is permitted under the PhysioNet Data Use Agreement and your institution's rules,
  typically your own or your institution's local CUDA machine. PhysioNet's guidance on LLMs and online services says the DUA
  prohibits sending the data through APIs or using it on online platforms, and recommends locally deployed models.
* Every pipeline stops at its first stage (data-use preflight) unless you pass **both** `--authorized` and
  `--approval-basis "<who approved this environment and why>"`. A flag is not permission by itself; the approval basis is written
  to `RUN_DIR/preflight.json`. On Kaggle the pipelines also refuse to run without `--allow-kaggle`, which you should only pass
  with written approval.
* All models run on the local machine. **Never send MIMIC text to external LLM APIs.**
* Everything that can contain clinical text — checkpoints, LLM caches, LoRA adapters (trained on MIMIC text), judge inputs,
  rating packets, the annotation package — is written under `RUN_DIR/restricted/`. Keep it on the approved machine; do not
  upload, share or commit it (`.gitignore` excludes it).
* `RUN_DIR/results/` holds aggregates only (counts, metrics, plots). Before the zip export each file is scanned for any note
  sentence of ≥ 40 characters, and the export is refused if one is found. Patient identifiers are kept out of `results/`.
* `--display-level structured` (default) prints identifiers, categories, dates and attributes but no source quotes or summary
  text; `full` prints clinical text and is for private local viewing only (never publish such output); `aggregate` prints counts.
* For anything shared outside the approved environment (slides, reports, posters), use synthetic or redacted examples.
  `evaluation/llm_judge/manual_references.py` contains five invented cases for that purpose; never present them as MIMIC results.
* The GUI's Kamineni hospital files are **not de-identified** and must stay on the cluster.

## 3. Installation and tested versions

```bash
git clone https://github.com/GeekArush1/evitime.git && cd evitime
git checkout organized-pipelines
python -m venv .venv && source .venv/bin/activate
pip install torch==2.15.0                    # install the build for YOUR CUDA from https://pytorch.org/get-started/locally/
pip install -r requirements/pipelines.txt    # pipelines 1, 2, 4, LLM judge, human evaluation
pip install -r requirements/gui.txt          # pipeline 3 (GUI); or requirements/all.txt for everything
# CUDA only, for 4-bit loading (QLoRA, 7B on a 16 GB GPU): pip install -r requirements/gpu-4bit.txt
```

Each pipeline writes the versions it actually ran with to `RUN_DIR/environment.json` and `results/environment.json`; quote
those in reports.

**Tested runs.** Every run below executed `tests/run_smoke_test.py` (all pipelines end to end, both model comparisons, both
LoRA fine-tunings, the LLM judge, the human-evaluation kit) on Python 3.13.18, Linux x86_64, **CPU only**, with invented
MIMIC-format notes, tiny randomly initialised models and a scripted LLM (see [Testing](#9-testing)).

| Package | Run A — `requirements/pipelines.txt` (+ GUI) | Run B — `requirements/pipelines-transformers4.txt` |
|---|---|---|
| Python | 3.13.18 | 3.13.18 |
| torch | 2.15.0 | 2.15.0 |
| transformers | 5.24.1 | 4.46.3 |
| tokenizers | 0.23.3 | 0.20.3 |
| huggingface_hub | 2.5.0 | 0.36.2 |
| safetensors | 0.8.0 | 0.8.0 |
| accelerate | 1.16.0 | 1.16.0 |
| peft | 0.22.0 | 0.22.0 |
| numpy | 2.5.3 | 2.1.3 |
| pandas | 3.0.5 | 2.2.3 |
| pyarrow | 26.0.1 | 19.0.1 |
| matplotlib | 3.11.2 | 3.11.2 |
| networkx | 3.7 | 3.7 |
| tqdm / psutil / jinja2 | 4.70.1 / 7.2.2 / 3.1.6 | 4.70.1 / 7.2.2 / 3.1.6 |
| GUI (`gui/requirements.txt`) | fastapi 0.165.0, starlette 1.7.0, uvicorn 0.54.0, pydantic 2.13.5, python-multipart 0.0.32, itsdangerous 2.2.0, httpx 0.29.0, pymupdf 2.2, rouge-score 0.1.2, scikit-learn 1.9.1, scipy 1.18.1, pytest 9.1.1 — 83/83 GUI tests | not tested |
| Result | smoke test passed; 88/88 software tests; GUI 83/83 | smoke test passed; 88/88 software tests |

**Not covered by these runs:** a CUDA GPU, `bitsandbytes` (4-bit/QLoRA), downloading and running the real Qwen2.5, BGE and
Prometheus weights, and real MIMIC-IV-Note data. The code paths are the same, but run the pipelines once in `--mode smoke`
on your GPU machine before a full run.

Models (downloaded from the Hugging Face Hub on first use; none is gated): `Qwen/Qwen2.5-3B-Instruct` or `-7B-Instruct`
(main model), `Qwen/Qwen2.5-{0.5B,1.5B,3B,7B}-Instruct` (model comparison; 1.5B is the fine-tuning student),
`BAAI/bge-base-en-v1.5` (embeddings), `BAAI/bge-reranker-base` (reranker), `prometheus-eval/prometheus-7b-v2.0` (LLM judge).
For an offline machine, download them once and pass local paths through `--llm-model` / `--config`.

## 4. How to run

All commands run from the repository root. Use the same `--mode`, `--data-root` and `--out` for every pipeline: they share one
`RUN_DIR = <out>/mimic_<mode>` and reuse each other's finished steps.

```bash
export MIMIC_DATA_ROOT=/data/mimic                 # folder containing physionet.org/files/mimic-iv-note/2.2/
APPROVAL="Local workstation in <lab>; every user individually credentialed on PhysioNet; approved by <PI>"
```

**Step 0 (optional, 2-3 minutes, CPU): check the installation** — no MIMIC data needed.

```bash
python tests/run_smoke_test.py
```

**Pipeline 1 — longitudinal record and timeline**

```bash
python longitudinal/run_longitudinal.py --authorized --approval-basis "$APPROVAL"                                   # main pipeline
python longitudinal/run_longitudinal.py --authorized --approval-basis "$APPROVAL" --compare-models --finetune       # + experiments
```

**Pipeline 2 — doctor and patient summaries** (reuses pipeline 1's checkpoints; builds them if missing)

```bash
python summarization/run_summarization.py --authorized --approval-basis "$APPROVAL"
python summarization/run_summarization.py --authorized --approval-basis "$APPROVAL" --compare-models --finetune
```

**Pipeline 3 — GUI** (independent of MIMIC; see `gui/README.md`)

```bash
cd gui && pytest && EVITIME_DEMO_PW=<password> python scripts/seed_portal.py --db portal_data/portal.db && python scripts/dev_portal.py
```

**Pipeline 4 — evaluation** (after pipelines 1 and 2)

```bash
python evaluation/run_evaluation.py --authorized --approval-basis "$APPROVAL"
RUN=evitime_mimic_runs/mimic_pilot

# LLM-as-judge: first check the judge on the synthetic hand-written cases, then grade every system
python evaluation/llm_judge/evitime_llm_judge.py --calibrate --out-dir judge_calibration
python evaluation/llm_judge/evitime_llm_judge.py --run-dir $RUN --approval-basis "$APPROVAL"

# Human evaluation (blinded): make packets, raters fill their sheets, score, then judge-human agreement
python evaluation/human_eval/make_rating_sheets.py --run-dir $RUN --raters R1 R2 R3 --approval-basis "$APPROVAL" --max-cases 10
python evaluation/human_eval/score_human_ratings.py --run-dir $RUN
python evaluation/llm_judge/evitime_llm_judge.py --run-dir $RUN --approval-basis "$APPROVAL" \
       --human-ratings $RUN/restricted/human_eval/human_ratings.csv
python evaluation/run_evaluation.py --authorized --approval-basis "$APPROVAL"     # again, so the status table and the aggregate zip include the judge and human results
```

Every pipeline prints `--help` with all options: `--mode`, `--data-root`, `--out`, `--display-level`, `--llm-model`,
`--extractor`, `--config`, `--force-steps`, and the data-use options. Without a GPU the pipelines stop with a message;
`--extractor rule` runs a deterministic CPU extractor for debugging only (no summaries, no LLM experiments).

**Optional human gold (strongly recommended).** Accuracy (precision/recall/F1) can only be measured against human annotations.
The pipelines write templates to `RUN_DIR/restricted/gold/gold_extraction_TEMPLATE.jsonl` (evaluation chunks to annotate) and
`RUN_DIR/restricted/manual_references/TEMPLATE_real_cases.json` (five held-out cases for hand-written summaries and timelines).
Credentialed annotators fill copies on the approved machine (`gold_extraction.jsonl`, `real_cases_<initials>.json`); the model
comparison, the fine-tuning (gold targets for training-split chunks) and the judge use them automatically when present.
`evaluation/run_evaluation.py` also writes `restricted/annotation_package/` (mentions, quarantined facts and summary claims to label).

## 5. Outputs

`RUN_DIR = <out>/mimic_<mode>` (default `./evitime_mimic_runs/mimic_pilot`):

```
RUN_DIR/
├── preflight.json, environment.json, manifest.json, run.log
├── evitime_results_aggregate.zip           # results/ only, after the note-text scan
├── results/                                # aggregates only: shareable after your own review
│   ├── cohort_stats.json, preprocessing_stats.json, extraction_validation.json, temporal_stats.json, graph_checks.json
│   ├── verification_stats.json, processing_summary.json, software_tests.csv, demonstration_counts.json
│   ├── model_configuration_table.csv, implementation_status.csv, environment.json
│   ├── extraction_model_comparison_{models,metrics,trends}.csv, _report.txt, .png      (pipeline 1 --compare-models)
│   ├── extraction_finetune_{training.json,history.csv,loss.png,metrics.csv,report.txt}   (pipeline 1 --finetune)
│   ├── summary_model_comparison_{models,metrics,trends}.csv, _report.txt, .png         (pipeline 2 --compare-models)
│   ├── summary_finetune_{training.json,history.csv,loss.png,metrics.csv,report.txt}      (pipeline 2 --finetune)
│   ├── judge_{scores_by_system,pairwise_summary,human_agreement}.csv, judge_report.txt   (LLM judge)
│   └── human_eval_{scores_by_system,agreement,pairwise}.csv, human_eval_report.txt        (human evaluation)
└── restricted/                             # clinical text, IDs, adapters: never leaves the approved machine
    ├── <step>/                             # checkpoints of every step (facts, events, summaries, ...)
    ├── 13_extraction_cache/, 18_generation_cache/, 28_model_comparison_cache/   # per-batch LLM caches (resume)
    ├── 29_finetune/, 29s_summary_finetune/ # LoRA adapters and training state
    ├── judge_inputs/                       # cases, sources, summaries, timelines of every system
    ├── gold/, manual_references/           # templates and your human references
    ├── annotation_package/, human_eval/    # labelling files, rating packets, unblinding key
    └── judge_feedback.jsonl, judge_absolute_scores.csv, cross_summary_conflicts.json, timeline_<patient>.png
```

Each `*_report.txt` states the results in words, including when a larger or fine-tuned model is **not** better and when an
interval includes zero. Without human gold, the reports say that their metrics are label-free reliability measures, not accuracy.

## 6. Configuration, resuming and hardware

* **Settings** live in `common/config.py` (`CONFIG`, with a comment on every key). Override any key per run with
  `--config my_settings.json`, which is deep-merged, e.g.
  `{"model_comparison": {"max_eval_chunks": 200, "models": [{"id": "Qwen/Qwen2.5-3B-Instruct", "label": "Qwen2.5-3B"}]}, "finetune": {"epochs": 1}}`.
* **Resuming.** Every expensive step is checkpointed under `restricted/<step>/` with a fingerprint of its settings, inputs and
  code; LLM outputs are cached after every batch. Re-running the same command after an interruption reloads finished steps and
  continues from the last batch; LoRA training resumes from its last validation. Chunks or summaries that failed are retried on
  the next run (`retry_failed`). `--force-steps 13_extraction 18_generation` recomputes named steps.
* **Hardware.** One CUDA GPU with ≥ 15 GB (T4/P100) runs Qwen2.5-3B-Instruct in fp16; ≥ 22 GB (A10/L4/A100) selects
  Qwen2.5-7B-Instruct in bf16. The model comparison loads 7B in 4-bit on a 16 GB GPU (`bitsandbytes`). 16 GB of system RAM is
  enough for the 40-patient cohort; building a cohort streams the large note CSVs in chunks. Budget several extra GPU hours
  each for `--compare-models` and `--finetune`. On GPU out-of-memory, generation batches halve automatically down to 1 and then
  the generation budget drops to 256 tokens; failures are recorded, never hidden.

## 7. How the code is organised

```
common/          shared stages (every pipeline runs these first) and the stage runner
longitudinal/    pipeline 1: facts → times → events/graph → search → timeline (+ model comparison, fine-tuning)
summarization/   pipeline 2: evidence planning → doctor/patient summaries → claim checking (+ model comparison, fine-tuning)
gui/             pipeline 3: report portal (own package, tests and README)
evaluation/      pipeline 4: internal checks, demonstration, judge inputs, report; llm_judge/; human_eval/
requirements/    pinned requirements of the tested runs
tests/           CPU smoke test on invented data (fixtures generated on the fly; nothing downloaded)
```

Each pipeline is a list of **stage files** run in order by `common/runner.py` in one shared namespace (like the cells of a
notebook): a later stage uses the objects earlier stages defined. The header of every stage file lists what it **uses** and
**defines**. The entry scripts (`run_*.py`) only choose the stages from the command-line options. Section numbers (§) in the
code comments are stable references:

| § | Stage | File |
|---|---|---|
| 1 | configuration | `common/config.py` |
| 2–4 | data-use preflight, environment, utilities, checkpoint store (`run_step`, `JsonlCache`) | `common/environment.py` |
| 5–6 | cohort (reproduce the loader's cohort from the CSVs), encounters, `encounter_cutoff` | `common/cohort.py` |
| 7 | sections, sentences, copy-forward, lab lines, extraction chunks | `common/preprocess.py` |
| 27 | summary cases, held-out evaluation set, gold/reference templates, judge-input helpers, safe export | `common/evaluation_set.py` |
| 11 | local LLM runtime (batching, OOM handling, 4-bit, LoRA adapters) | `common/llm_runtime.py` |
| — | paired patient-level cluster bootstrap, trend statements, plots | `common/stats.py` |
| — | LoRA/QLoRA trainer shared by both fine-tunings | `common/lora_training.py` |
| 8–9 | fact schema, missingness, lexicon, source checks (`validate_fact`, `check_semantics`) | `longitudinal/fact_schema.py` |
| 10, 12–13 | extraction prompt, lab parser, resumable extraction, validation and quarantine | `longitudinal/extraction.py` |
| 14 | temporal normalisation (interval + precision + basis) | `longitudinal/temporal.py` |
| 15 | encounter-scoped events, episodes, temporal graph, as-of views | `longitudinal/events_graph.py` |
| 16 | event store, hybrid retrieval (BM25 + dense + recency, RRF, reranker, graph expansion) | `longitudinal/retrieval.py` |
| 17 | timeline table and plot | `longitudinal/timeline.py` |
| 28 | extraction/timeline metrics and systems; model-size comparison | `longitudinal/extraction_metrics.py`, `longitudinal/model_comparison.py` |
| 29 | extraction fine-tuning + before/after evaluation | `longitudinal/finetune.py` |
| 18 | evidence planning and summary generation; claim checking, repair, cross-summary check | `summarization/summaries.py`, `summarization/claim_checking.py` |
| 28 | summary metrics and systems; summary model-size comparison | `summarization/summary_metrics.py`, `summarization/model_comparison.py` |
| 29 | summary fine-tuning + before/after evaluation | `summarization/finetune.py` |
| 19–20 | 88 software tests (invented strings), processing summary | `evaluation/internal_checks.py` |
| 21 | demonstration on one held-out patient | `evaluation/demonstration.py` |
| 27 | judge inputs of the main system | `evaluation/judge_inputs.py` |
| 22–24 | model/configuration table, implementation status, annotation package | `evaluation/report.py` |
| — | unload models, aggregate export | `common/finish.py` |

To work interactively (e.g. in Jupyter on the approved machine), run the same stages in your kernel:

```python
import sys; sys.path.insert(0, "/path/to/evitime")
from common.runner import run_stages, COMMON, LONGITUDINAL_CORE
ns = run_stages(COMMON + LONGITUDINAL_CORE, {"authorized": True, "approval_basis": "<who approved this machine and why>",
                                             "mode": "pilot", "config": {"mimic_data_root": "/data/mimic"}})
ns["timeline_table"](ns["DEMO_PID"]).head()
```

## 8. Evaluation design

* **Splits.** Patients (not notes) are split `dev` / `val` / `test`. Fine-tuning trains on `dev`, selects on `val`, and every
  comparison is evaluated on whole `test` patients; the code asserts that evaluation patients never appear in training.
* **Model-size comparison.** One family (Qwen2.5-Instruct 0.5B, 1.5B, 3B, 7B) with the identical prompt, greedy decoding,
  validation and downstream processing. Extraction/timeline metrics: JSON validity, quote grounding, source contradictions,
  hallucinated attribute values, time-phrase grounding, consensus recall (agreement, not accuracy), gold P/R/F1 and attribute/time
  accuracy (only with human gold), timeline scores against hand-written references (only when filled). Summary metrics: JSON
  validity, claims per summary, claim-check pass rate — every model receives the **same evidence lines**.
* **Statistics.** 95% intervals from a paired cluster bootstrap over patients (1,000 resamples, the same resample for every
  system). Reports say per metric whether it improves monotonically with size and whether the largest − smallest interval
  excludes zero; with few test patients the intervals are wide and the reports say so.
* **Fine-tuning.** LoRA r 16 / α 32 / dropout 0.05 on all attention and MLP projections of Qwen2.5-1.5B-Instruct; QLoRA (4-bit
  NF4 base) on CUDA; loss on target tokens only; AdamW with warm-up and cosine decay; best adapter on validation loss.
  Extraction targets: human gold where available, else the teacher's *validated* output (chunks with quarantined facts or
  rejected values are excluded). Summary targets: the teacher's claims that pass claim checking (summaries with < 3 passing
  claims are excluded). This is validated distillation: without gold, the student can match but cannot be shown to exceed the
  teacher. Evaluation: base vs LoRA (vs teacher) on the held-out test set, LoRA − base with a 95% interval.
* **LLM-as-judge** (`evaluation/llm_judge/`): Prometheus 2 7B, a different model family from the generator; 1–5 absolute scores
  per criterion with and without hand-written references; pairwise comparisons in both orders to cancel position bias;
  strict output parsing (unparsable answers are counted, never defaulted); calibration on five synthetic cases with known
  corruptions (`manual_references.py`) — run it first and do not trust a criterion the judge cannot detect.
* **Human evaluation** (`evaluation/human_eval/`, protocol in `HUMAN_EVALUATION.md`): blinded, randomised packets per rater with
  the judge's rubric; per-system means with patient-bootstrap CIs; Krippendorff's alpha and pairwise quadratic-weighted kappa;
  paired system comparisons; judge-human agreement (Spearman, quadratic-weighted kappa).

No result in this repository is a MIMIC result: the numbers you report must come from your own runs on the approved machine.

## 9. Testing

`python tests/run_smoke_test.py` (about 2-3 minutes on a CPU; `--mode smoke` for 2 patients, `--skip-gui` to skip the portal
tests) creates invented MIMIC-format notes (`tests/make_fake_mimic.py`), tiny randomly initialised models
(`tests/make_tiny_models.py`) and replaces generation with a scripted LLM (`tests/mock_llm_stage.py`, which injects realistic
errors such as hallucinated doses, flipped negations and malformed JSON). It then runs pipelines 1, 2 and 4 as separate
processes on one RUN_DIR (with `--compare-models --finetune`), the judge (`--calibrate` and `--run-dir`) with scripted judge
answers, the human-evaluation kit with synthetic test ratings, and the GUI's 83 tests, and checks that all 88 software tests
pass, every expected result file exists, the aggregate export is not refused, and no note sentence or patient ID appears in
`results/`. All numbers it produces are meaningless; it verifies that the code runs, not how well it works.

## 10. Limitations

* **Accuracy needs human gold labels.** Without the gold files, the comparison and fine-tuning reports give label-free quality
  metrics (grounding, contradiction, hallucinated values, time-phrase grounding) and agreement with other models or the teacher.
  These are evidence about reliability, not accuracy. P/R/F1 are computed only from human-annotated gold.
* **Model comparison confounds.** The prompt was written and checked with the 3B model; the 7B model runs in 4-bit on a 16 GB GPU
  (different numerics); consensus recall rewards agreeing with the other models.
* **Fine-tuning on teacher output is distillation.** Without gold, agreement with the teacher measures fidelity, not correctness.
  Adapters trained on MIMIC text are restricted data.
* **Automated claim checking ≠ factuality verification.** The checks are mostly lexical plus a same-family LLM judge; a claim
  that passes can still be clinically wrong, e.g. if the cited fact was itself mis-extracted.
* **Source checks are cue rules.** `check_semantics` catches clear contradictions (negated, hedged, family, wrong medication
  action) but not subtle ones, and may quarantine some correct facts; the quarantine rate and review file make this measurable.
* **Attribute scoping is positional**, and **time attachment is clause-based**: some correct values and time phrases are
  dropped (a missed value, not a wrong one).
* **Encounter-scoped events**: a chronic problem documented at five admissions is five linked events (REDOCUMENTED_LATER).
* **The graph is heuristic.** Only DOCUMENTED edges are clinical statements; TEMPORAL_DERIVED and HEURISTIC edges are ordering
  and grouping aids.
* **MIMIC-IV-Note coverage.** Discharge summaries and radiology reports only; no admission dates, outpatient notes or medication
  administration records, so many times can only be bounded. The 8-note cap of the pilot cohort truncates long histories.
* **Normalisation** uses a small hand-built lexicon, not UMLS/RxNorm.
* **Defaults not yet validated**: chunk size, retrieval weights, episode gap and evidence budget are engineering defaults.
* **Patient summaries** have not been reviewed by clinicians or patients; they are a research artefact, not patient-facing material.
* **LLM judge**: an automated proxy with its own biases; report it next to the human ratings and the calibration results.
