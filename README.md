# EviTime
Evidence-grounded longitudinal patient timeline + summary (NLP for Healthcare, Team SOS).

## Run locally (conda env `amb`)
    conda activate amb
    python scripts/run_baselines.py --n 100      # synthetic cohort, writes results/
    pytest

## Run on ada-gw1 (Slurm)
    cd ~/evitime
    sbatch scripts/llm_extract.sbatch <hf_model_snapshot_path> 30   # rule vs LLM extraction
    sbatch scripts/inspect_kamineni.sbatch medium                    # hospital data inventory + ASR

The LLM job uses the conda env `codemix-llm-aug`; the inspection job and the portal use `~/evitime/.venv`
(system site packages + pymupdf, faster-whisper and the portal deps). Progress bars (tqdm) go to `logs/`.

## Report portal (demo)
Staff and patients upload reports (typed PDFs, scans, photos); each patient gets a timeline whose items link
to the exact source sentence, plus Q&A and summaries that show only verified, cited sentences.
Design: `docs/superpowers/specs/2026-11-30-report-portal-design.md`; plan: `docs/superpowers/plans/2026-11-30-report-portal.md`.

Local (UI only, keyword stand-in for the LLM):

    EVITIME_DEMO_PW=... python scripts/seed_portal.py --db portal_data/portal.db
    python scripts/dev_portal.py            # http://127.0.0.1:8000

On Ada (real model, OCR, Kamineni files; data stays on the cluster):

    EVITIME_DEMO_PW=... bash scripts/start_portal.sh   # prints the ssh tunnel command for your laptop

The model server is `evitime.portal.llm_server` (transformers, fp16): Ada's GTX 1080 Ti GPUs are not
supported by vLLM 0.8. Default model Qwen2.5-3B-Instruct; set `EVITIME_MODEL_PATH` for another.

## Layout
- `src/evitime/schema.py` event tuple e=(t,gamma,y,x,delta,v,s,p); `lexicon.py` toy concept lexicon
- `extract.py` segmentation, dedup, day-first date parsing, temporal normalization, episode linking
- `llm_extract.py` LLM event extractor for the synthetic benchmark
- `retrieve.py` BM25 + dense/TF-IDF + recency + episode hybrid score
- `generate.py` template generator and claim-evidence verifier (baselines)
- `pipeline.py` B0, B1, B2, full EviTime and ablations; `metrics.py`; `synth.py` synthetic records
- `portal/` web app: reading + OCR, classifier, extraction, linking, strict verifier, Q&A, pipeline, evaluation

## MIMIC-IV-Note pipeline
The MIMIC version of EviTime (extraction, timelines, summaries, model-size comparison, LoRA fine-tuning, LLM-as-judge)
is in `mimic_pipeline/`; see its README.

## Data
Hospital data (Kamineni) and MIMIC are never committed: they live under `data/` on the cluster and are
git-ignored. The Kamineni files are not de-identified; do not send them to external APIs.

## Status
Pipeline and portal run end to end on synthetic data (83 tests). Qwen2.5-3B extraction on synthetic notes:
event F1 0.90, date accuracy 0.62 (`results/llm_extract.json`). Live run on Kamineni data pending.
