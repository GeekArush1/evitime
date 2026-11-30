# EviTime on MIMIC-IV-Note v2.2 (v1.3.0)

Full pipeline on real MIMIC-IV-Note discharge summaries and radiology reports: preprocessing, LLM atomic-fact extraction
with source-grounded validation and quarantine, medication metadata and missingness, temporal normalisation with explicit
uncertainty, encounter-scoped events and a labelled temporal graph, hybrid retrieval with as-of-time views, timelines,
doctor/patient summaries with automated claim checking, a model-size comparison, LoRA/QLoRA fine-tuning, and inputs for
an LLM-as-judge evaluation.

| File | What it is |
|---|---|
| `evitime_pipeline.py` | the pipeline (percent-format cells; run as a script or cell by cell) |
| `EviTime_MIMIC_Notebook.ipynb` | the same code as a notebook |
| `evitime_llm_judge.py` | LLM-as-judge (Prometheus 2, local); run after the pipeline |
| `evitime_manual_references.py` | hand-written SYNTHETIC reference cases for judge calibration + the format for real references |

**Data use.** Run only on a machine approved under the PhysioNet Credentialed Health Data Use Agreement. The pipeline refuses
to start until `MIMIC_PROCESSING_AUTHORIZED` and `APPROVAL_BASIS` are set (§2). All models run locally; no clinical text
is sent to any API. Run outputs (`evitime_mimic_runs/`, anything under `restricted/`, LoRA adapters) contain or are
derived from restricted data and are git-ignored: never commit them.

Quick start:

    python evitime_pipeline.py                     # after setting the §1/§2 flags
    python evitime_llm_judge.py --calibrate --run-dir evitime_mimic_runs/mimic_pilot --approval-basis "..."
