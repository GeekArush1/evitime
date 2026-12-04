# Pipeline 3 — EviTime report portal (GUI)

Evidence-grounded longitudinal patient timeline and summary, as a web application (NLP for Healthcare, Team SOS).
Staff and patients upload reports (typed PDFs, scans, photos); each patient gets a timeline whose items link to the exact
source sentence, plus Q&A and summaries that show only verified, cited sentences.

This folder is a self-contained Python package (`src/evitime`) with its own tests. It does **not** read MIMIC: it works on
uploaded reports, the synthetic cohort (`src/evitime/synth.py`) and, on the Ada cluster only, the Kamineni hospital files.
The MIMIC-IV-Note pipelines are in the repository root (see `../README.md`).

**Run every command below from this `gui/` folder.**

## Install and test

    python -m venv .venv && source .venv/bin/activate          # Python 3.13 was tested; 3.10+ is required by pyproject.toml
    pip install torch==2.15.0                                  # or the CUDA build for your machine (pytorch.org)
    pip install -r requirements.txt                            # exact tested versions
    pytest                                                     # 83 tests, about 10 s, no GPU and no network needed

Optional features (`requirements-optional.txt`, not part of the tested run): `sentence-transformers` for the dense retriever
term (falls back to TF-IDF without it) and `python-doctr[torch]` for OCR of scans and photos (`EVITIME_OCR=1`).

Tested versions (Python 3.13.18, Linux x86_64; `pytest` 83/83 passed, portal seeded, started and served):

| Package | Version | Package | Version |
|---|---|---|---|
| fastapi | 0.165.0 | numpy | 2.5.3 |
| starlette | 1.7.0 | pandas | 3.0.5 |
| uvicorn | 0.54.0 | scikit-learn | 1.9.1 |
| pydantic | 2.13.5 | scipy | 1.18.1 |
| jinja2 | 3.1.6 | rouge-score | 0.1.2 |
| python-multipart | 0.0.32 | torch | 2.15.0 |
| itsdangerous | 2.2.0 | transformers | 5.24.1 |
| httpx | 0.29.0 | tqdm | 4.70.1 |
| pymupdf | 2.2 | pytest | 9.1.1 |

## Synthetic benchmark (baselines)

    python scripts/run_baselines.py --n 100      # synthetic cohort, writes results/baselines.{csv,md}

## Report portal, local (UI only, keyword stand-in for the LLM)

    EVITIME_DEMO_PW=<choose a password> python scripts/seed_portal.py --db portal_data/portal.db
    python scripts/dev_portal.py                # http://127.0.0.1:8000

Design: `docs/superpowers/specs/2026-11-30-report-portal-design.md`; plan: `docs/superpowers/plans/2026-11-30-report-portal.md`.

## Report portal on Ada (real model, OCR, Kamineni files; data stays on the cluster)

The cluster scripts expect the repository clone at `~/evitime` (override with `EVITIME_HOME`) and its virtual environment at
`~/evitime/.venv` (override with `EVITIME_PY=/path/to/python`); they change into `~/evitime/gui` themselves.

    cd ~/evitime/gui
    EVITIME_DEMO_PW=... bash scripts/start_portal.sh                 # prints the ssh tunnel command for your laptop
    sbatch scripts/llm_extract.sbatch <hf_model_snapshot_path> 30   # rule vs LLM extraction (conda env codemix-llm-aug)
    sbatch scripts/inspect_kamineni.sbatch medium                    # hospital data inventory + ASR

Submit the `sbatch` jobs from `~/evitime/gui` so their logs go to `gui/logs/`. Kamineni files are read from `gui/data/kamineni`
(move or symlink the existing `~/evitime/data` folder: `ln -s ~/evitime/data ~/evitime/gui/data`).

The model server is `evitime.portal.llm_server` (transformers, fp16): Ada's GTX 1080 Ti GPUs are not supported by vLLM 0.8.
Default model Qwen2.5-3B-Instruct; set `EVITIME_MODEL_PATH` for another.

| Environment variable | Meaning |
|---|---|
| `EVITIME_DEMO_PW` | password of the seeded demo accounts (never stored in the repository) |
| `EVITIME_SECRET` | session-cookie signing key; set a long random value for any shared deployment (default: random per start) |
| `EVITIME_PORTAL_DATA` | folder for the database and uploads (default `portal_data`) |
| `EVITIME_LLM_URL`, `EVITIME_LLM_MODEL` | OpenAI-compatible model server; without it a keyword stand-in is used |
| `EVITIME_OCR` | `1` to OCR scans and photos (needs `python-doctr`) |
| `EVITIME_HOST`, `EVITIME_PORT` | bind address (default 127.0.0.1:8000) |
| `EVITIME_MODEL_PATH` | model snapshot for the Ada model server |
| `EVITIME_HOME`, `EVITIME_PY` | repository clone and Python used by the cluster scripts |

## Layout
- `src/evitime/schema.py` event tuple e=(t,gamma,y,x,delta,v,s,p); `lexicon.py` toy concept lexicon
- `extract.py` segmentation, dedup, day-first date parsing, temporal normalization, episode linking
- `llm_extract.py` LLM event extractor for the synthetic benchmark
- `retrieve.py` BM25 + dense/TF-IDF + recency + episode hybrid score
- `generate.py` template generator and claim-evidence verifier (baselines)
- `pipeline.py` B0, B1, B2, full EviTime and ablations; `metrics.py`; `synth.py` synthetic records
- `portal/` web app: reading + OCR, classifier, extraction, linking, strict verifier, Q&A, pipeline, evaluation
- `scripts/` command-line entry points and the Ada (Slurm) job scripts; `tests/` the 83 tests; `docs/` design, plan, annotation guide

## Data
Hospital data (Kamineni) and MIMIC are never committed: they live under `data/` on the cluster and are git-ignored.
The Kamineni files are not de-identified; do not send them to external APIs or copy them off the cluster.

## Status
Pipeline and portal run end to end on synthetic data (83 tests). Qwen2.5-3B extraction on synthetic notes:
event F1 0.90, date accuracy 0.62 (`results/llm_extract.json`). Live run on Kamineni data pending.
