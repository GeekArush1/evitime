# %% [markdown]
# # EviTime pipeline (v1.3.0): real MIMIC-IV-Note v2.2, with model-size comparison, LoRA fine-tuning and LLM-judge inputs
#
# This file is the same code as EviTime_MIMIC_Notebook.ipynb in percent format: `# %%` starts a code cell and
# `# %% [markdown]` a text cell. Run it top to bottom as a script (`python evitime_pipeline.py`) or open it in VS Code /
# Jupyter (Jupytext) to run it cell by cell. Companion files:
#   evitime_llm_judge.py          LLM-as-judge (separate script; run after this pipeline)
#   evitime_manual_references.py  hand-written reference cases (synthetic, for judge calibration) + format for real references
# Before running: read §2 (data-use preflight) and set MIMIC_PROCESSING_AUTHORIZED / APPROVAL_BASIS in §1.

# %% [markdown]
# # EviTime on real MIMIC-IV-Note v2.2: implementation and demonstration (evaluation deferred)
#
# **Project 7I · Longitudinal Patient Record & Clinical Timeline AI · NLP for Healthcare, IIIT Hyderabad · Team SOS: Arush Sachdeva, Swarang Joshi**
#
# This notebook turns a patient's real discharge summaries and radiology reports into:
# * **Task 2 — a longitudinal, searchable patient history**: atomic clinical facts with evidence spans, medication/lab metadata with explicit missingness, normalised times with precision, consolidated events, an episode graph, a filterable event store and hybrid evidence retrieval, and a timeline;
# * **Task 1 — evidence-grounded summaries**: a doctor-facing and a patient-facing summary generated from the same retrieved facts, every claim cited and passed through automated claim checking (a prototype, not clinical verification), with one controlled repair pass.
#
# **Phase.** Implementation, demonstration and the first evaluation experiments: a model-size comparison (§28), LoRA fine-tuning with a before/after comparison (§29), and inputs for a separate LLM-as-judge script (§27, `evitime_llm_judge.py`). Accuracy (precision/recall/F1) is computed **only** from human gold annotations when the gold files exist; otherwise the experiments report label-free quality metrics and say so. It does run internal validation that does not need gold labels: schema validation, evidence-span grounding with quarantine of unverifiable or contradicted facts, value grounding, citation checks, patient-isolation and mention-level cutoff assertions (as-of views), temporal consistency checks and software tests. Formal evaluation is the next phase; §19 exports the annotation package it needs.
#
# **Training.** §1–§27 are inference only. §29 (optional, `RUN_FINETUNING`) trains a LoRA adapter on the training split; its optimizer, learning rate, batch size and loss are listed in §29.
#
# | Part | Sections |
# |---|---|
# | Setup | 0 execution guide · 1 configuration · 2 data-use preflight · 3 environment · 4 utilities and checkpoint store |
# | Data | 5 cohort (reuse `notes_df` or reproduce it) · 6 encounters · 7 preprocessing (sections, sentences, copy-forward, lab tables, chunks) |
# | Facts | 8 schema · 9 clinical lexicon · 10 extraction prompt · 11 local LLM runtime · 12 deterministic extractors · 13 extraction run + validation · 14 temporal normalisation · 15 events, episodes and graph |
# | Use | 16 event store and hybrid retrieval · 17 timeline · 18 doctor/patient summaries + verification + repair |
# | Report | 19 software tests · processing summary · demonstration · model/configuration table · implementation status · annotation package · safe export · limitations |
# | Evaluation | 27 judge inputs · 28 model-size comparison · 29 fine-tuning · 30 final export |

# %% [markdown]
# ## 0. Execution guide
#
# **Where to run.** Run this only in an environment approved under the PhysioNet Credentialed Health Data Use Agreement and your institution's rules (see §2). The intended target is your own CUDA workstation. The notebook also runs on Kaggle only if you set the explicit Kaggle override.
#
# **Hardware.** One CUDA GPU with ≥ 15 GB (T4/P100) runs Qwen2.5-3B-Instruct in fp16. ≥ 22 GB (A10/L4/A100) selects Qwen2.5-7B-Instruct in bf16. 16 GB of system RAM is enough for the 40-patient cohort; building a new cohort from scratch streams the 3.4 GB `discharge.csv` and 2.7 GB `radiology.csv` in chunks.
#
# **Network.** The first run downloads three models from the Hugging Face Hub (none is gated): `Qwen/Qwen2.5-3B-Instruct` (≈ 6 GB) or `Qwen/Qwen2.5-7B-Instruct` (≈ 15 GB), `BAAI/bge-base-en-v1.5` (≈ 0.4 GB) and `BAAI/bge-reranker-base` (≈ 1.1 GB). Offline: download them once and put local paths in `CONFIG`. **No clinical text is ever sent over the network**; all models run locally.
#
# **Run.**
# 1. If `notes_df` from your loader is already in this kernel, the notebook reuses it (no reload). Otherwise §5 reproduces the same cohort from the CSVs (same seed, same selection rules), finding them under `MIMIC_DATA_ROOT` or `/kaggle/input`.
# 2. Set `MODE`: `"smoke"` (2 patients, for debugging), `"pilot"` (the 40-patient cohort, default) or `"full"` (a larger cohort from `CONFIG["cohort"]`).
# 3. Run All. Each step writes its outputs to `RUN_DIR/<step>/` and is **reloaded instead of recomputed** on the next run when its inputs, settings and code are unchanged. LLM calls are cached **after every batch**.
#
# **Resume after an interruption.** Re-run all cells: finished steps load from checkpoint, and extraction and summarisation continue from the last saved batch. Chunks that failed (malformed output or errors) are listed by note ID; with `retry_failed=True` they are retried on the next run. On Kaggle, `/kaggle/working` is cleared between sessions, so download or attach `RUN_DIR` and set `CONFIG["resume_from"]`.
#
# **GPU out-of-memory.** Generation batches halve automatically down to 1; then the generation budget drops to 256 tokens; failures are recorded, not hidden. You can also set `gen_batch_size` (e.g. 2), lower `chunk_max_chars`, force the 3B model, or set `llm_load_in_4bit=True` (needs `bitsandbytes`).
#
# **Larger cohorts later.** Set `MODE="full"` and edit `CONFIG["cohort"]`: `n_patients`, `max_notes_per_patient=None` (no cap; complete histories), `min_distinct_admissions`. Extraction time grows linearly with the number of chunks; the processing summary reports seconds per chunk so you can budget.
#
# **Evaluation sections (§27–§30).** `RUN_MODEL_COMPARISON` runs the same extraction, timeline and summary generation with Qwen2.5 0.5B/1.5B/3B/7B on the test split (default 400 chunks; each model is loaded, run and unloaded in turn, cached per batch). `RUN_FINETUNING` trains a LoRA adapter for Qwen2.5-1.5B on the training split and compares it with the base model and the teacher on the same test chunks. Budget several extra GPU hours for both; switch either off at the top of §1. Human gold annotations (optional, strongly recommended) go in `restricted/gold/`; templates are written there. Then run `python evitime_llm_judge.py --run-dir <RUN_DIR>` for the LLM-as-judge evaluation.
#
# **What is shown on screen.** `DISPLAY_LEVEL="structured"` (default) shows identifiers, categories, dates, attributes and verification outcomes, but **no source quotes or generated summary text**. `"full"` shows evidence quotes and summary text; use it only for private, local viewing and never publish those outputs. `"aggregate"` shows counts only.

# %%
# ============================== 1. CONFIGURATION ==============================
import os, sys, json, math, time, re, random, hashlib, shutil, gc, copy, platform, warnings, zipfile, importlib, traceback
from pathlib import Path
from datetime import date, datetime, timedelta
from collections import Counter

MODE = "pilot"                  # "smoke" | "pilot" (the 40-patient cohort) | "full" (cohort settings below)
RUN_MODEL_COMPARISON = True     # §28: the same extraction + timeline (+ summaries) with several model sizes (needs a GPU; hours)
RUN_FINETUNING = True           # §29: LoRA/QLoRA fine-tuning of a small model for extraction, then before/after evaluation
DISPLAY_LEVEL = "structured"    # "aggregate" | "structured" (no clinical free text) | "full" (local private viewing only)

# --- data-use authorisation (see §2). A flag is not permission by itself: state the approval basis. ---
MIMIC_PROCESSING_AUTHORIZED = False
APPROVAL_BASIS = ""             # e.g. "Local workstation; every user individually credentialed on PhysioNet; institution approved"
ALLOW_MIMIC_ON_KAGGLE = False   # Kaggle is an online platform under PhysioNet guidance; set True only with written approval

_ON_KAGGLE = Path("/kaggle/working").exists()
_DEFAULT_OUT = "/kaggle/working/evitime_mimic_runs" if _ON_KAGGLE else str(Path.cwd() / "evitime_mimic_runs")

CONFIG = {
    "mode": MODE,
    "seed": 2026,                               # retrieval/visual tie-breaks; the cohort keeps the loader's seed (42)
    "output_root": os.environ.get("EVITIME_OUT", _DEFAULT_OUT),
    "resume": True, "resume_from": None, "force_steps": [],
    "auto_install_missing": True,               # installs only MISSING packages; never upgrades torch/transformers/numpy/pandas
    # ---- cohort: identical to the loader that produced notes_df ----
    "reuse_notes_df": True,                     # use notes_df already in this kernel if present and valid
    "mimic_data_root": os.environ.get("MIMIC_DATA_ROOT") or ("/kaggle/input" if Path("/kaggle/input").exists() else str(Path.cwd())),
    "cohort": {"seed": 42, "n_patients": 40, "max_notes_per_patient": 8, "min_distinct_admissions": 2,
               "csv_chunksize_metadata": 50_000, "csv_chunksize_text": 2_000, "split_ratios": (0.6, 0.2)},
    "smoke_patients": 2,
    "persist_note_text": False,                 # do not copy raw notes into RUN_DIR; they stay in notes_df / the source CSVs
    # ---- preprocessing ----
    "chunk_max_chars": 1400,                    # ≈350 input tokens per chunk keeps each JSON answer under the generation cap
    "skip_sections_for_llm": ["ADMIN", "FOLLOWUP", "TECHNIQUE", "COMPARISON"],
    "labs_via_regex": True,                     # MIMIC lab tables ("Hgb-9.4*") are parsed deterministically, not by the LLM
    # ---- models ----
    "extractor": "auto",                        # "auto" (LLM on GPU, else stop with a message) | "llm" | "rule" (CPU debugging only)
    "llm_model_id": "auto",                     # auto: Qwen2.5-7B-Instruct if one GPU ≥22 GB, else Qwen2.5-3B-Instruct
    "llm_load_in_4bit": "auto",
    "embed_model_id": "BAAI/bge-base-en-v1.5",
    "embed_query_instruction": "Represent this sentence for searching relevant passages: ",
    "embed_max_length": 512, "embed_batch_size": 64,
    "rerank_model_id": "BAAI/bge-reranker-base", "rerank_max_length": 512, "rerank_batch_size": 32,
    # ---- extraction / generation ----
    "extract_max_new_tokens": 1536, "gen_batch_size": "auto", "json_retries": 1, "retry_failed": True,
    "summary_evidence_token_budget": 3072, "doctor_max_new_tokens": 640, "patient_max_new_tokens": 512,
    "summary_patients": "test",                 # "demo" | "test" (held-out split, for the next evaluation phase) | "all"
    "summary_cutoff": "last_admission",         # history available before the last admission | "none" (all notes)
    "summary_query_uses_chief_complaint": True, # the index admission's chief complaint (known at presentation) is used ONLY as the
                                                # retrieval query, never as evidence; set False for a query with no index-admission text
    "enable_llm_verifier": True, "enable_repair": True,
    # ---- §28 model comparison: one family, several sizes, identical prompt/decoding/validation ----
    "model_comparison": {
        "models": [{"id": "Qwen/Qwen2.5-0.5B-Instruct", "label": "Qwen2.5-0.5B"},
                   {"id": "Qwen/Qwen2.5-1.5B-Instruct", "label": "Qwen2.5-1.5B"},
                   {"id": "Qwen/Qwen2.5-3B-Instruct", "label": "Qwen2.5-3B"},
                   {"id": "Qwen/Qwen2.5-7B-Instruct", "label": "Qwen2.5-7B"}],
        "load_in_4bit": "auto",                 # auto: only models whose 16-bit weights do not fit (7B on a 16 GB GPU)
        "eval_split": "test", "max_eval_chunks": 400, "summaries": True, "bootstrap": 1000, "seed": 2026,
    },
    # ---- §29 fine-tuning (LoRA; QLoRA = 4-bit base on CUDA) ----
    "finetune": {
        "student": "Qwen/Qwen2.5-1.5B-Instruct",
        "targets": "auto",                      # auto: human gold for training chunks if present, else validated teacher output
        "train_split": "dev", "val_split": "val", "max_train_examples": 1500, "max_val_examples": 150, "max_seq_len": 2048,
        "epochs": 2, "lr": 2e-4, "batch_size": 1, "grad_accum": 8, "warmup_ratio": 0.03, "weight_decay": 0.0, "max_grad_norm": 1.0,
        "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
        "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "load_in_4bit": "auto",                 # auto: QLoRA on CUDA, plain LoRA on CPU
        "eval_every_steps": 100, "seed": 2026, "empty_target_fraction_max": 0.15,
    },
    "gold_template_chunks": 60,                 # chunks written to the (restricted) gold-annotation template
    # ---- retrieval ----
    "bm25_k1": 1.2, "bm25_b": 0.75, "rrf_k": 60, "fusion_depth": 30, "recency_weight": 0.3,
    "rerank_depth": 40, "final_k": 10, "graph_max_extra": 10, "graph_decay": 0.5, "episode_gap_days": 365,
}
if MODE == "full":
    CONFIG["cohort"].update({"n_patients": 150, "max_notes_per_patient": None})
CODE_VERSION = "evitime-mimic-1.3.0"

RUN_DIR = Path(CONFIG["output_root"]) / f"mimic_{MODE}"
RESULTS_DIR = RUN_DIR / "results"          # aggregate, shareable outputs only
RESTRICTED_DIR = RUN_DIR / "restricted"    # anything containing clinical text; never exported
for _d in (RUN_DIR, RESULTS_DIR, RESTRICTED_DIR):
    _d.mkdir(parents=True, exist_ok=True)
if CONFIG["resume_from"] and Path(CONFIG["resume_from"]).exists() and Path(CONFIG["resume_from"]).resolve() != RUN_DIR.resolve():
    shutil.copytree(CONFIG["resume_from"], RUN_DIR, dirs_exist_ok=True)
print(f"MODE={MODE}  DISPLAY_LEVEL={DISPLAY_LEVEL}  RUN_DIR={RUN_DIR}")

# %% [markdown]
# ## 2. Data-use preflight
#
# * The PhysioNet Credentialed Health Data License states that the licensee "will not share access to PhysioNet restricted data with anyone else" and must keep it physically and electronically secure. PhysioNet's FAQ adds that every team member needs their own credentialed access.
# * PhysioNet's guidance on LLMs and online services (24 Sept 2025) says the DUA prohibits sharing access with third parties, "including sending it through APIs or using it on online platforms", and strongly recommends locally deployed models.
# * A Kaggle dataset, even a private one, is stored by a third party; saved notebook versions keep cell outputs and `/kaggle/working` files.
#
# This cell refuses to continue unless `MIMIC_PROCESSING_AUTHORIZED=True` **and** `APPROVAL_BASIS` states why this environment is permitted; on Kaggle it also needs `ALLOW_MIMIC_ON_KAGGLE=True`. The approval basis is written to the run manifest. These flags record *your* decision; the notebook cannot verify it.

# %%
def data_use_preflight():
    if not MIMIC_PROCESSING_AUTHORIZED:
        raise PermissionError("MIMIC_PROCESSING_AUTHORIZED is False. Read §2 and set it only in an approved environment.")
    if len(APPROVAL_BASIS.strip()) < 15:
        raise PermissionError("State APPROVAL_BASIS (who approved this environment and why); a flag alone is not permission.")
    if _ON_KAGGLE and not ALLOW_MIMIC_ON_KAGGLE:
        raise PermissionError("Running on Kaggle (an online platform under PhysioNet guidance). Run on an approved local CUDA "
                              "machine, or set ALLOW_MIMIC_ON_KAGGLE=True only with written approval.")
    return {"authorized_flag": True, "approval_basis": APPROVAL_BASIS.strip(), "on_kaggle": _ON_KAGGLE,
            "external_api_calls": "none (all models run locally)", "display_level": DISPLAY_LEVEL,
            "checked_at": datetime.now().isoformat(timespec="seconds")}

PREFLIGHT = data_use_preflight()
(RUN_DIR / "preflight.json").write_text(json.dumps(PREFLIGHT, indent=1))
print(json.dumps(PREFLIGHT, indent=1))

# %%
# ============================== 3. ENVIRONMENT AND DEPENDENCIES ==============================
# Version strategy: never upgrade the platform's torch/transformers/numpy/pandas (built against its CUDA); install only
# missing packages with the installed core versions pinned; version-tolerant code where transformers' API changed.
import subprocess

def _version(mod_name):
    try:
        m = importlib.import_module(mod_name)
        return getattr(m, "__version__", "installed")
    except Exception:
        return None

CORE = ["numpy", "pandas", "torch", "transformers", "matplotlib"]
OPTIONAL = ["accelerate", "networkx", "pyarrow", "tqdm", "psutil", "safetensors", "huggingface_hub", "bitsandbytes"]
missing_core = [m for m in CORE if _version(m) is None]
if missing_core:
    raise ImportError(f"Missing core packages {missing_core}. Install a CUDA build of torch for your platform "
                      f"(https://pytorch.org/get-started/locally/), then `pip install transformers pandas matplotlib`.")

def pip_install_missing(packages):
    if not packages or not CONFIG["auto_install_missing"]:
        return
    cons = RUN_DIR / "constraints.txt"
    pins = [f"{m}=={_version(m).split('+')[0]}" for m in ["torch", "transformers", "numpy", "pandas", "tokenizers"]
            if _version(m) not in (None, "installed")]
    cons.write_text("\n".join(pins) + "\n")
    print("pip install (missing only):", packages)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", str(cons)] + packages, capture_output=True, text=True)
    if r.returncode != 0:
        print("pip failed for", packages, "\n", r.stderr[-1500:])

pip_install_missing([m for m in ["accelerate", "networkx", "pyarrow", "tqdm", "psutil", "safetensors", "huggingface_hub"] if _version(m) is None])
if RUN_FINETUNING and _version("peft") is None:
    pip_install_missing(["peft"])
importlib.invalidate_caches()

import numpy as np
import pandas as pd
import torch
import transformers
try:                                  # run as a plain script (python evitime_pipeline.py): plots go to files, never block
    get_ipython  # noqa: F821
except NameError:
    import matplotlib
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x, **k):
        return x
try:
    import networkx as nx
except Exception:
    nx = None

TF_VERSION = tuple(int(x) for x in re.findall(r"\d+", transformers.__version__)[:2])
if TF_VERSION < (4, 40):
    raise ImportError(f"transformers {transformers.__version__} is too old for Qwen2.5 (need ≥ 4.40): "
                      f"pip install 'transformers>=4.43,<5' matching your torch, then restart the kernel.")

def gpu_info():
    info = {"cuda_available": torch.cuda.is_available(), "devices": []}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            info["devices"].append({"index": i, "name": p.name, "vram_gb": round(p.total_memory / 1024**3, 2), "capability": f"{p.major}.{p.minor}"})
        info["bf16_native"] = bool(torch.cuda.get_device_capability(0)[0] >= 8)
        info["cuda_version"] = torch.version.cuda
    return info

def ram_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().total / 1024**3, 2)
    except Exception:
        try:
            return round(int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1]) / 1024**2, 2)
        except Exception:
            return None

ENV = {"python": sys.version.split()[0], "platform": platform.platform(), "on_kaggle": _ON_KAGGLE, "ram_gb": ram_gb(),
       "gpu": gpu_info(), "versions": {m: _version(m) for m in CORE + OPTIONAL}, "code_version": CODE_VERSION,
       "timestamp": datetime.now().isoformat(timespec="seconds")}
(RUN_DIR / "environment.json").write_text(json.dumps(ENV, indent=1))
print(json.dumps(ENV, indent=1))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_VRAM = max([d["vram_gb"] for d in ENV["gpu"]["devices"]], default=0.0)

def bf16_ok():
    """bf16 only with native support (compute capability ≥ 8); torch may report emulated bf16 on a T4."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8

if CONFIG["extractor"] == "auto":
    if torch.cuda.is_available():
        CONFIG["extractor"] = "llm"
    else:
        raise RuntimeError("No CUDA GPU detected. LLM extraction needs a GPU. For CPU debugging only, set "
                           "CONFIG['extractor']='rule' (deterministic extractor; summaries are then skipped).")
USE_LLM = CONFIG["extractor"] == "llm"

# %%
# ============================== 4. UTILITIES, REPRODUCIBILITY, CHECKPOINT STORE ==============================
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(CONFIG["seed"])
warnings.filterwarnings("ignore", category=FutureWarning)

def sha(obj, n=16):
    s = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:n]

def log(*a):
    msg = " ".join(str(x) for x in a)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")
    with open(RUN_DIR / "run.log", "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")

def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def _atomic_write_text(path, text):
    tmp = Path(str(path) + ".tmp"); tmp.write_text(text, encoding="utf-8"); os.replace(tmp, path)

class Store:
    """Per-step output store. Steps containing clinical text are written under RUN_DIR/restricted/."""
    def __init__(self, root):
        self.root = Path(root); self.mpath = self.root / "manifest.json"
        self.manifest = json.loads(self.mpath.read_text()) if self.mpath.exists() else {}
    def step_dir(self, step):
        d = RESTRICTED_DIR / step; d.mkdir(parents=True, exist_ok=True); return d
    def fingerprint(self, step, params, upstream):
        # downstream steps depend on the upstream *outputs* (output_hash), so a re-run that changes results invalidates them
        ups = [self.manifest.get(u, {}).get("output_hash") or self.manifest.get(u, {}).get("fingerprint", "missing") for u in upstream]
        return sha({"step": step, "params": params, "upstream": ups, "code": CODE_VERSION})
    def is_done(self, step, fp):
        m = self.manifest.get(step)
        return bool(m and m.get("status") == "done" and m.get("fingerprint") == fp
                    and all((RESTRICTED_DIR / step / f).exists() for f in m.get("files", {})))
    def save_obj(self, step, name, obj):
        d = self.step_dir(step)
        if isinstance(obj, pd.DataFrame):
            try:
                obj.to_parquet(d / f"{name}.parquet", index=False); return f"{name}.parquet", "df"
            except Exception:
                obj.to_pickle(d / f"{name}.pkl"); return f"{name}.pkl", "df"
        if isinstance(obj, np.ndarray):
            np.save(d / f"{name}.npy", obj); return f"{name}.npy", "npy"
        if isinstance(obj, list) and (len(obj) == 0 or isinstance(obj[0], dict)):
            with open(d / f"{name}.jsonl.tmp", "w", encoding="utf-8") as fh:
                for r in obj:
                    fh.write(json.dumps(r, default=str) + "\n")
            os.replace(d / f"{name}.jsonl.tmp", d / f"{name}.jsonl"); return f"{name}.jsonl", "records"
        _atomic_write_text(d / f"{name}.json", json.dumps(obj, indent=1, default=str)); return f"{name}.json", "json"
    def load_obj(self, step, fname, kind):
        p = RESTRICTED_DIR / step / fname
        if kind == "df":
            return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_pickle(p)
        if kind == "npy":
            return np.load(p, allow_pickle=False)
        if kind == "records":
            return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        return json.loads(p.read_text(encoding="utf-8"))
    def output_hash(self, step, files):
        h = hashlib.sha256()
        for f in sorted(files):
            with open(RESTRICTED_DIR / step / f, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
        return h.hexdigest()[:16]
    def mark(self, step, fp, files, seconds):
        self.manifest[step] = {"status": "done", "fingerprint": fp, "files": files, "seconds": round(seconds, 1),
                               "output_hash": self.output_hash(step, files) if files else fp,
                               "finished": datetime.now().isoformat(timespec="seconds")}
        _atomic_write_text(self.mpath, json.dumps(self.manifest, indent=1))
    def load_step(self, step):
        return {Path(f).stem.replace(".jsonl", ""): self.load_obj(step, f, k) for f, k in self.manifest[step]["files"].items()}

STORE = Store(RUN_DIR)

def _fn_source(fn):
    try:
        import inspect
        return inspect.getsource(fn)
    except Exception:
        return getattr(fn, "__name__", "")

def run_step(step, params, upstream, fn, retry_if=None):
    """Run fn() -> dict(name -> object) once and persist it; reload on resume. The fingerprint covers parameters, upstream
    outputs, CODE_VERSION and the step function's source (edits to shared helpers: bump CODE_VERSION or use force_steps).
    retry_if(out) -> True means the output still contains failed items: the step is re-run once immediately, and again on
    the next run (its LLM cache makes finished items free), instead of being treated as finished."""
    fp = STORE.fingerprint(step, {"params": params, "src": sha(_fn_source(fn), 12)}, upstream)
    if CONFIG["resume"] and step not in CONFIG["force_steps"] and STORE.is_done(step, fp):
        out = STORE.load_step(step)
        if retry_if is None or not retry_if(out):
            log(f"✓ {step}: loaded from checkpoint"); return out
        log(f"↻ {step}: checkpoint has failed items; re-running to retry them")
    for attempt in range(2 if retry_if else 1):
        log(f"▶ {step}: running" + (" (retry of failed items)" if attempt else "")); t0 = time.time()
        out = fn()
        files = {}
        for name, obj in out.items():
            f, kind = STORE.save_obj(step, name, obj); files[f] = kind
        STORE.mark(step, fp, files, time.time() - t0)
        log(f"✓ {step}: done in {time.time() - t0:.1f}s")
        out = STORE.load_step(step)
        if retry_if is None or not retry_if(out):
            break
    return out

class JsonlCache:
    """Append-only per-item cache for LLM calls; survives crashes between batches."""
    def __init__(self, path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True); self.data = {}
        if self.path.exists():
            for line in open(self.path, encoding="utf-8"):
                try:
                    r = json.loads(line); self.data[r["key"]] = r["value"]
                except Exception:
                    continue
    def __contains__(self, k):
        return k in self.data
    def get(self, k, default=None):
        return self.data.get(k, default)
    def put_many(self, items):
        with open(self.path, "a", encoding="utf-8") as fh:
            for k, v in items:
                self.data[k] = v; fh.write(json.dumps({"key": k, "value": v}, default=str) + "\n")
            fh.flush(); os.fsync(fh.fileno())

def approx_tokens(text):
    return max(1, len(text) // 4)

def show(df, text_cols=(), max_rows=40):
    """Display respecting DISPLAY_LEVEL: free-text columns are masked unless DISPLAY_LEVEL == 'full'."""
    if DISPLAY_LEVEL == "aggregate":
        print(f"(aggregate display: {len(df)} rows, columns {list(df.columns)})"); return
    d = df.head(max_rows).copy()
    if DISPLAY_LEVEL != "full":
        for c in text_cols:
            if c in d:
                d[c] = d[c].map(lambda x: f"[hidden: {len(str(x))} chars]" if isinstance(x, str) and x else x)
    print(d.to_string(index=False))

log(f"Run started: {CODE_VERSION}")

# %% [markdown]
# ## 5. Cohort: reuse the loaded `notes_df`, or reproduce it from the MIMIC-IV-Note CSVs
#
# **Reuse.** If `notes_df` (from your loader) is already in this kernel with the expected columns, it is used directly; nothing is reloaded.
#
# **Reproduce.** Otherwise the loader below repeats your cohort selection exactly: discharge metadata read in 50,000-row chunks without text; patients with ≥ 2 distinct `hadm_id`s are eligible; 40 are drawn with `numpy.random.default_rng(42)`; per patient all discharge notes (if more than the cap, the first half and last half of the cap), then the latest radiology reports up to the cap; text is streamed in 2,000-row chunks only for the selected note IDs; `available_at = storetime`, or `charttime + 1 day` when storetime is missing; a patient-disjoint 60/20/20 split with the same seed. Set `max_notes_per_patient=None` for complete histories.
#
# **What MIMIC-IV-Note is and is not.** Only discharge summaries and radiology reports. It is not a complete record of outpatient visits, prescriptions or progress notes. De-identification replaces names and most dates with `___`, and admission dates are not in the note tables. So a "longitudinal history" here means *the discharge and radiology documentation that exists*, and many event dates can only be bounded, not fixed.
#
# Nothing in this section prints note text. A manifest of IDs, timestamps and text hashes (no text) is saved for reproducibility; the raw text is **not** copied into `RUN_DIR` (`persist_note_text=False`).

# %%
TABLES = ("discharge", "discharge_detail", "radiology", "radiology_detail")
EXPECTED_COUNTS = {"discharge": 331_794, "radiology": 2_321_355}
REQUIRED_NOTES_DF_COLS = {"patient_id", "subject_id", "hadm_id", "note_id", "note_type", "charttime", "available_at", "text", "split"}

def discover_files(root):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    cands = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        for t in TABLES:
            if path.name.lower() in (f"{t}.csv", f"{t}.csv.gz"):
                ctx = str(path.parent).lower().replace("\\", "/")
                cands.setdefault(t, []).append((int("mimic-iv-note" in ctx) + int("/2.2/" in ctx), path))
    found = {t: sorted(cands[t], key=lambda z: (-z[0], str(z[1])))[0][1] for t in TABLES if cands.get(t)}
    missing = set(TABLES) - set(found)
    if missing:
        raise FileNotFoundError(f"Missing MIMIC-IV-Note tables: {sorted(missing)} under {root}. Set MIMIC_DATA_ROOT.")
    return found

def _read_metadata(path, chunksize):
    cols = pd.read_csv(path, nrows=0).columns
    wanted = [x for x in ("note_id", "subject_id", "hadm_id", "charttime", "storetime") if x in cols]
    return pd.concat(pd.read_csv(path, usecols=wanted, dtype="string", chunksize=chunksize), ignore_index=True)

def select_cohort(files, C):
    ds = _read_metadata(files["discharge"], C["csv_chunksize_metadata"])
    adm = ds.dropna(subset=["subject_id", "hadm_id"]).groupby("subject_id")["hadm_id"].nunique()
    eligible = adm[adm >= C["min_distinct_admissions"]].index.to_numpy()
    if len(eligible) == 0:
        raise ValueError("No patients with the requested number of distinct admissions.")
    rng = np.random.default_rng(C["seed"])
    chosen = rng.choice(eligible, size=min(C["n_patients"], len(eligible)), replace=False)
    subjects = set(map(str, chosen))
    ds = ds[ds.subject_id.isin(subjects)].copy(); ds["note_type"] = "DS"
    rpath = files["radiology"]; rcols = pd.read_csv(rpath, nrows=0).columns
    ruse = [x for x in ("note_id", "subject_id", "hadm_id", "charttime", "storetime") if x in rcols]
    parts = [ch[ch.subject_id.isin(subjects)].copy() for ch in pd.read_csv(rpath, usecols=ruse, dtype="string", chunksize=C["csv_chunksize_metadata"])]
    parts = [p for p in parts if not p.empty]
    notes = pd.concat([ds] + ([pd.concat(parts, ignore_index=True).assign(note_type="RR")] if parts else []), ignore_index=True)
    notes["charttime"] = pd.to_datetime(notes["charttime"], errors="coerce")
    if "storetime" not in notes:
        notes["storetime"] = pd.NaT
    notes["storetime"] = pd.to_datetime(notes["storetime"], errors="coerce")
    notes = notes.dropna(subset=["subject_id", "note_id", "charttime"]).sort_values(["subject_id", "charttime", "note_id"])
    cap = C["max_notes_per_patient"]
    sel = []
    for pid, g in notes.groupby("subject_id", sort=True):
        dsg = g[g.note_type == "DS"]
        if cap is not None and len(dsg) > cap:
            n_first = cap // 2
            dsg = pd.concat([dsg.head(n_first), dsg.tail(cap - n_first)])
        rrg = g[g.note_type == "RR"]
        if cap is not None:
            rrg = rrg.tail(max(0, cap - len(dsg)))
        sel.append(pd.concat([dsg, rrg]))
    chosen_notes = pd.concat(sel, ignore_index=True).sort_values(["subject_id", "charttime", "note_id"]).reset_index(drop=True)
    assert not chosen_notes.note_id.duplicated().any(), "duplicate note_id in selection"
    return chosen_notes, len(eligible)

def _load_text(path, wanted, chunksize):
    out = {}
    for ch in pd.read_csv(path, usecols=["note_id", "text"], dtype="string", chunksize=chunksize):
        for nid, tx in ch[ch.note_id.isin(wanted)][["note_id", "text"]].itertuples(index=False, name=None):
            assert nid not in out, "duplicate note_id in text source"
            out[str(nid)] = "" if pd.isna(tx) else str(tx)
    return out

def _load_details(path, wanted, chunksize):
    parts = [ch[ch.note_id.isin(wanted)].copy() for ch in pd.read_csv(path, dtype="string", chunksize=chunksize)]
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(pd.read_csv(path, nrows=0).columns))

def load_mimic_cohort(root, C):
    files = discover_files(root)
    chosen, n_eligible = select_cohort(files, C)
    texts = {}
    for t, typ in (("discharge", "DS"), ("radiology", "RR")):
        ids = set(chosen.loc[chosen.note_type == typ, "note_id"].astype(str))
        if ids:
            texts.update(_load_text(files[t], ids, C["csv_chunksize_text"]))
    chosen["text"] = chosen.note_id.astype(str).map(texts).fillna("")
    n_missing = int((chosen.text.str.len() == 0).sum())
    chosen = chosen[chosen.text.str.len() > 0].copy()
    chosen["available_at"] = chosen["storetime"].where(chosen["storetime"].notna(), chosen["charttime"] + pd.Timedelta(days=1))
    df = pd.DataFrame({"patient_id": chosen.subject_id.astype(str), "subject_id": chosen.subject_id.astype(str),
                       "hadm_id": chosen.hadm_id.astype("string"), "admit_date": None, "note_id": chosen.note_id.astype(str),
                       "note_type": chosen.note_type.astype(str), "charttime": chosen.charttime, "storetime": chosen.storetime,
                       "available_at": chosen.available_at, "text": chosen.text.astype(str), "source": "mimic-iv-note-v2.2"}).reset_index(drop=True)
    pats = np.array(sorted(df.patient_id.unique()))
    np.random.default_rng(C["seed"]).shuffle(pats)
    n = len(pats); n_dev, n_val = int(n * C["split_ratios"][0]), int(n * C["split_ratios"][1])
    split = {**{p: "dev" for p in pats[:n_dev]}, **{p: "val" for p in pats[n_dev:n_dev + n_val]}, **{p: "test" for p in pats[n_dev + n_val:]}}
    df["split"] = df.patient_id.map(split)
    rd = _load_details(files["radiology_detail"], set(df.loc[df.note_type == "RR", "note_id"]), C["csv_chunksize_metadata"])
    summary = {"eligible_patients_with_multiple_admissions": int(n_eligible), "selected_patients": int(df.patient_id.nunique()),
               "loaded_notes": len(df), "discharge_notes": int((df.note_type == "DS").sum()), "radiology_notes": int((df.note_type == "RR").sum()),
               "missing_text_rows_excluded": n_missing, "radiology_detail_rows": len(rd)}
    return df, rd, summary, {k: str(v) for k, v in files.items()}

def validate_notes_df(df):
    missing = REQUIRED_NOTES_DF_COLS - set(df.columns)
    if missing:
        raise ValueError(f"notes_df is missing columns {sorted(missing)}")
    assert df.note_id.is_unique, "note_id values are not unique"
    assert (df.text.astype(str).str.len() > 0).all(), "empty note text present"
    assert df.groupby("patient_id").split.nunique().max() == 1, "a patient appears in more than one split"
    assert set(df.note_type.unique()) <= {"DS", "RR"}, "unexpected note_type"
    return True

_existing = globals().get("notes_df")
RADIOLOGY_DETAIL = globals().get("radiology_detail_df")
if CONFIG["reuse_notes_df"] and isinstance(_existing, pd.DataFrame) and REQUIRED_NOTES_DF_COLS <= set(_existing.columns):
    validate_notes_df(_existing)
    NOTES_SRC = _existing.copy()
    COHORT_SOURCE = "reused notes_df from this kernel"
    COHORT_SUMMARY = globals().get("cohort_summary", {})
else:
    log("notes_df not found in this kernel: reproducing the cohort from the MIMIC-IV-Note CSVs")
    _C = dict(CONFIG["cohort"])
    NOTES_SRC, RADIOLOGY_DETAIL, COHORT_SUMMARY, MIMIC_FILES = load_mimic_cohort(CONFIG["mimic_data_root"], _C)
    validate_notes_df(NOTES_SRC)
    COHORT_SOURCE = f"reproduced from CSVs under {CONFIG['mimic_data_root']}"
print("cohort source:", COHORT_SOURCE)

# ---- standardise types (strings for ids and ISO timestamps; None for missing hadm_id) ----
def _ts(x):
    return None if pd.isna(x) else pd.Timestamp(x).strftime("%Y-%m-%d %H:%M:%S")

NOTES = pd.DataFrame({
    "patient_id": NOTES_SRC.patient_id.astype(str), "note_id": NOTES_SRC.note_id.astype(str),
    "hadm_id": pd.Series([None if pd.isna(x) or str(x).strip().lower() in ("", "nan", "none", "<na>") else str(x).split(".")[0]
                          for x in NOTES_SRC.hadm_id], dtype=object),
    "note_type": NOTES_SRC.note_type.astype(str), "charttime": NOTES_SRC.charttime.map(_ts),
    "available_at": NOTES_SRC.available_at.map(_ts), "text": NOTES_SRC.text.astype(str), "split": NOTES_SRC.split.astype(str)})
if MODE == "smoke":
    multi = NOTES[NOTES.note_type == "DS"].groupby("patient_id").size()
    keep = sorted(multi[multi >= 2].index)[: CONFIG["smoke_patients"]] or sorted(NOTES.patient_id.unique())[: CONFIG["smoke_patients"]]
    NOTES = NOTES[NOTES.patient_id.isin(keep)]
NOTES = NOTES.sort_values(["patient_id", "charttime", "note_id"]).reset_index(drop=True)
assert NOTES.charttime.notna().all() and NOTES.available_at.notna().all(), "missing timestamps after standardisation"
if RADIOLOGY_DETAIL is not None and len(RADIOLOGY_DETAIL):
    _ex = RADIOLOGY_DETAIL[RADIOLOGY_DETAIL.field_name == "exam_name"].drop_duplicates("note_id").set_index("note_id").field_value
    NOTES["exam_name"] = NOTES.note_id.map(_ex).where(NOTES.note_type == "RR")
else:
    NOTES["exam_name"] = None

NOTE_TEXT = dict(zip(NOTES.note_id, NOTES.text))
NOTE_AVAIL = dict(zip(NOTES.note_id, NOTES.available_at))
NOTE_CHART = dict(zip(NOTES.note_id, NOTES.charttime))
NOTE_TYPE = dict(zip(NOTES.note_id, NOTES.note_type))
NOTE_PATIENT = dict(zip(NOTES.note_id, NOTES.patient_id))

COHORT_MANIFEST = NOTES.drop(columns=["text"]).assign(text_sha256=NOTES.text.map(lambda t: hashlib.sha256(t.encode()).hexdigest()),
                                                      n_chars=NOTES.text.str.len())
DATA_FP = sha(COHORT_MANIFEST[["note_id", "text_sha256", "charttime", "available_at", "split"]].to_dict("records"))
_f, _k = STORE.save_obj("05_cohort", "cohort_manifest_no_text", COHORT_MANIFEST)
STORE.mark("05_cohort", DATA_FP, {_f: _k}, 0.0)
if CONFIG["persist_note_text"]:
    STORE.save_obj("05_cohort", "notes_with_text", NOTES)
COHORT_STATS = {"source": COHORT_SOURCE, "mode": MODE, "patients": int(NOTES.patient_id.nunique()), "notes": len(NOTES),
                "by_type": NOTES.note_type.value_counts().to_dict(),
                "split_patients": NOTES.drop_duplicates("patient_id").split.value_counts().to_dict(),
                "notes_per_patient": NOTES.groupby("patient_id").size().describe().round(1).to_dict(),
                "chars_per_note_by_type": NOTES.assign(n=NOTES.text.str.len()).groupby("note_type").n.describe().round(0).to_dict(),
                "notes_without_hadm_id": int(NOTES.hadm_id.isna().sum()), "loader_summary": COHORT_SUMMARY}
(RESULTS_DIR / "cohort_stats.json").write_text(json.dumps(COHORT_STATS, indent=1, default=str))
print(json.dumps(COHORT_STATS, indent=1, default=str))

# %% [markdown]
# ## 6. Encounters
#
# An encounter is a `hadm_id` within a patient. Notes without a `hadm_id` (common for radiology outside an admission) become their own single-note encounter, so they are never merged into an admission they do not belong to. The admission start time is **not** available from MIMIC-IV-Note; for each encounter we store the earliest and latest note times and the discharge-summary time. The earliest note time is an upper bound on the admission start, not the admission start itself.

# %%
def encounter_id(pid, hadm, nid):
    return f"{pid}:N{nid}" if (hadm is None or pd.isna(hadm)) else f"{pid}:H{hadm}"

NOTES["encounter_id"] = [encounter_id(p, h, n) for p, h, n in zip(NOTES.patient_id, NOTES.hadm_id, NOTES.note_id)]
NOTE_ENC = dict(zip(NOTES.note_id, NOTES.encounter_id))
_g = NOTES.groupby("encounter_id")
ENCOUNTERS = pd.DataFrame({
    "patient_id": _g.patient_id.first(), "hadm_id": _g.hadm_id.first(), "n_notes": _g.size(),
    "n_discharge": _g.note_type.apply(lambda s: int((s == "DS").sum())), "first_note_time": _g.charttime.min(),
    "last_note_time": _g.charttime.max(),
    "discharge_time": NOTES[NOTES.note_type == "DS"].groupby("encounter_id").charttime.max(),
    "discharge_note_id": NOTES[NOTES.note_type == "DS"].sort_values("charttime").groupby("encounter_id").note_id.last(),
}).reset_index().sort_values(["patient_id", "first_note_time"]).reset_index(drop=True)
ENCOUNTERS["encounter_index"] = ENCOUNTERS.groupby("patient_id").cumcount()
ENC_INFO = {k: {kk: (None if not isinstance(vv, str) and pd.isna(vv) else vv) for kk, vv in v.items()}
            for k, v in ENCOUNTERS.set_index("encounter_id").to_dict("index").items()}
assert ENCOUNTERS.encounter_id.str.contains(r":Hnan$|:HNone$").sum() == 0, "missing hadm_id turned into an encounter"
assert (NOTES.groupby("encounter_id").patient_id.nunique() == 1).all(), "an encounter spans two patients"
print(f"{len(ENCOUNTERS)} encounters ({int((ENCOUNTERS.n_discharge > 0).sum())} with a discharge summary, "
      f"{int(ENCOUNTERS.hadm_id.isna().sum())} note-only encounters without hadm_id); "
      f"admissions per patient: {ENCOUNTERS[ENCOUNTERS.n_discharge > 0].groupby('patient_id').size().describe().round(1).to_dict()}")

# %% [markdown]
# ## 7. Preprocessing: sections, sentences with offsets, copy-forward links, lab tables, extraction chunks
#
# * **Sections.** Known discharge headers (Chief Complaint, History of Present Illness, Past Medical History, Medications on Admission, Brief Hospital Course, Discharge Medications, Discharge Diagnosis, ...) and radiology headers (EXAMINATION, INDICATION, TECHNIQUE, COMPARISON, FINDINGS, IMPRESSION) are recognised from a whitelist. Other "Word:" lines (e.g. "Mental Status:") do not start a new section, which avoids fragmenting the note.
# * **Sentences.** Split on line breaks and sentence-final punctuation (not on decimals), each with exact character offsets into the immutable note text. Over-long lines are split at commas or spaces.
# * **Copy-forward.** A sentence whose normalised text appeared in an earlier note of the same patient is linked to that first note. It is **kept** (mentions are evidence), and duplicates are grouped later at the event level.
# * **Lab tables.** MIMIC "Pertinent Results" lines such as `07:20AM BLOOD WBC-12.3* Hgb-9.4* ...` are detected and parsed by a deterministic parser (§12). They are not sent to the LLM: the parser is exact, and the tables would otherwise dominate generation cost.
# * **Chunks.** Consecutive extractable sentences are packed up to `chunk_max_chars`; a chunk never spans a skipped section or lab line, so every chunk is a contiguous slice of the source note. Administrative headers, follow-up appointments, radiology technique and comparison sections are skipped.

# %%
SECTION_RULES = [
    ("ADMIN", r"^(name|unit no|admission date|discharge date|date of birth|sex|service|attending|facility|discharge disposition|completed by|notification)$"),
    ("CC", r"^chief complaint"), ("PROCEDURES", r"^major surgical|invasive procedure|^procedures?$"),
    ("HPI", r"^history of (the )?present illness|^hpi$"),
    ("PMH", r"^past medical history|^pmh$|^past surgical history|^psh$|^past history"),
    ("SOCIAL", r"^social history"), ("FAMILY", r"^family history"), ("ALLERGIES", r"^allergies"),
    ("EXAM", r"physical exam|^admission exam|^discharge exam"), ("LABS", r"^pertinent results|^labs?$|^laboratory"),
    ("COURSE", r"hospital course|^course$"),
    ("MEDS_ADMISSION", r"^medications on admission|^admission medications|^home medications|^preadmission medication"),
    ("MEDS_DISCHARGE", r"^discharge medications|^medications on discharge"),
    ("DIAGNOSES", r"^discharge diagnos|^diagnos|^primary diagnos|^secondary diagnos"),
    ("CONDITION", r"^discharge condition"), ("INSTRUCTIONS", r"^discharge instructions"),
    ("FOLLOWUP", r"^followup instructions|^follow-?up"),
    ("RAD_EXAM", r"^examination$"), ("INDICATION", r"^indication|^clinical (history|indication)|^reason for (exam|examination)|^history$"),
    ("TECHNIQUE", r"^technique|^dose$"), ("COMPARISON", r"^comparisons?$"), ("FINDINGS", r"^findings"),
    ("IMPRESSION", r"^impression|^conclusions?$"),
]
HEADER_RE = re.compile(r"^[ \t]*([A-Za-z][A-Za-z /&\-\(\)#,']{1,60}):", re.M)

def canon_section(title):
    t = re.sub(r"\s+", " ", title.lower().strip())
    for name, pat in SECTION_RULES:
        if re.search(pat, t):
            return name
    return None

def segment_sections(text):
    heads = [(m.start(), canon_section(m.group(1))) for m in HEADER_RE.finditer(text)]
    heads = [(s, n) for s, n in heads if n is not None]
    if not heads:
        return [(0, len(text), "BODY")]
    out = [(0, heads[0][0], "HEADER")] if heads[0][0] > 0 else []
    for i, (s, name) in enumerate(heads):
        out.append((s, heads[i + 1][0] if i + 1 < len(heads) else len(text), name))
    return out

def split_sentences(text, start, end, max_len=600):
    out, pos = [], 0
    seg = text[start:end]
    for line in seg.split("\n"):
        i = 0
        for p in re.split(r"(?<=[.;?!])\s+(?=[A-Z0-9#\[(])", line):
            j = line.find(p, i)
            ps = p.strip()
            if ps:
                a = start + pos + j + (len(p) - len(p.lstrip()))
                if len(ps) <= max_len:
                    out.append((a, a + len(ps), ps))
                else:   # over-long line: cut at commas/spaces, keeping exact offsets
                    k = 0
                    while k < len(ps):
                        cut = min(len(ps), k + max_len)
                        if cut < len(ps):
                            sp = max(ps.rfind(", ", k, cut), ps.rfind(" ", k, cut))
                            cut = sp + 1 if sp > k else cut
                        piece = ps[k:cut].strip()
                        if piece:
                            off = ps.find(piece, k)
                            out.append((a + off, a + off + len(piece), piece))
                        k = cut
            i = j + len(p)
        pos += len(line) + 1
    return out

LAB_LINE_RE = re.compile(r"\b(BLOOD|URINE|ASCITES|PLEURAL|CSF|JOINT FLUID|STOOL|OTHER BODY FLUID)\b")
LAB_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z%][A-Za-z0-9%#]*(?:\s?[A-Za-z][A-Za-z0-9]*)?)-([<>]?\d+(?:\.\d+)?)(\*?)")

def is_lab_line(s):
    return bool(LAB_LINE_RE.search(s)) and len(LAB_TOKEN_RE.findall(s)) >= 2

def norm_sentence(s):
    s = re.sub(r"^(history of|h/o)\s+", "", s.lower())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()

SECTION_SPANS = {nid: segment_sections(tx) for nid, tx in NOTE_TEXT.items()}

def section_at(note_id, offset):
    for (s0, s1, name) in SECTION_SPANS.get(note_id, []):
        if s0 <= offset < s1:
            return name
    return "BODY"

def preprocess(notes):
    sents, chunks, first_seen = [], [], {}
    for r in notes.itertuples(index=False):
        text = r.text
        note_sents = []
        for (s0, s1, sec) in SECTION_SPANS[r.note_id]:
            for (a, b, st) in split_sentences(text, s0, s1):
                key = (r.patient_id, norm_sentence(st))
                cf = first_seen.get(key)
                if cf is None and key[1]:
                    first_seen[key] = r.note_id
                lab = sec in ("LABS", "BODY", "COURSE") and is_lab_line(st)
                skip = sec in CONFIG["skip_sections_for_llm"] or (lab and CONFIG["labs_via_regex"]) or re.fullmatch(r"[_\W\d]*", st) is not None
                note_sents.append({"sent_id": f"{r.note_id}:s{len(note_sents)}", "patient_id": r.patient_id, "note_id": r.note_id,
                                   "section": sec, "start": a, "end": b, "copied_from": cf if cf and cf != r.note_id else None,
                                   "lab_line": lab, "skip_llm": bool(skip), "n_chars": b - a})
        sents += note_sents
        cur = []
        def flush():
            if cur:
                a, b = cur[0]["start"], cur[-1]["end"]
                secs = list(dict.fromkeys(x["section"] for x in cur))
                chunks.append({"chunk_id": f"{r.note_id}:k{a}", "patient_id": r.patient_id, "note_id": r.note_id, "note_type": r.note_type,
                               "encounter_id": r.encounter_id, "section": secs[0] if len(secs) == 1 else "MULTI", "sections": "|".join(secs),
                               "start": a, "end": b, "doc_time": r.charttime, "split": r.split,
                               "copied_fraction": float(np.mean([x["copied_from"] is not None for x in cur]))})
        for s in note_sents:
            if s["skip_llm"]:
                flush(); cur = []; continue
            if cur and (s["end"] - cur[0]["start"]) > CONFIG["chunk_max_chars"]:
                flush(); cur = []
            cur.append(s)
        flush()
    return pd.DataFrame(sents), pd.DataFrame(chunks)

def _prep_step():
    s, c = preprocess(NOTES)
    return {"sentences": s, "chunks": c}

_p = run_step("07_preprocess", {"data": DATA_FP, **{k: CONFIG[k] for k in ["chunk_max_chars", "skip_sections_for_llm", "labs_via_regex"]}},
              ["05_cohort"], _prep_step)
SENTS, CHUNKS = _p["sentences"], _p["chunks"]
assert (CHUNKS.groupby("chunk_id").patient_id.nunique() == 1).all()
for ch in CHUNKS.head(200).itertuples():   # every chunk is an exact slice of one note
    assert 0 <= ch.start < ch.end <= len(NOTE_TEXT[ch.note_id])
PREP_STATS = {"sentences": len(SENTS), "copied_forward_fraction": round(float(SENTS.copied_from.notna().mean()), 3),
              "lab_lines": int(SENTS.lab_line.sum()), "sentences_skipped_for_llm": int(SENTS.skip_llm.sum()),
              "chunks_for_llm": len(CHUNKS), "chunks_per_note_mean": round(len(CHUNKS) / max(1, NOTES.note_id.nunique()), 2),
              "chunk_chars_mean": round(float((CHUNKS.end - CHUNKS.start).mean()), 0) if len(CHUNKS) else 0,
              "section_frequency": SENTS.groupby("section").size().sort_values(ascending=False).to_dict()}
(RESULTS_DIR / "preprocessing_stats.json").write_text(json.dumps(PREP_STATS, indent=1))
print(json.dumps(PREP_STATS, indent=1))

# %% [markdown]
# ## 8. Atomic fact schema and missingness semantics
#
# A **mention** is one extracted fact with an exact evidence span. An **event** (§15) groups mentions of the same clinical occurrence, e.g. a copied-forward history line, and keeps every source pointer.
#
# | Field | Values |
# |---|---|
# | `event_type` | PROBLEM, SYMPTOM, FINDING, MEDICATION, INVESTIGATION, PROCEDURE, TREATMENT, OUTCOME, ALLERGY |
# | `assertion` | AFFIRMED, NEGATED, POSSIBLE, HISTORICAL, FAMILY_HISTORY, CONDITIONAL |
# | `experiencer` | PATIENT, FAMILY, OTHER |
# | `action` | DIAGNOSED, OBSERVED, ORDERED, RESULTED, PRESCRIBED, STARTED, CONTINUED, CHANGED, STOPPED, HELD, RESTARTED, RESOLVED, IMPROVED, WORSENED, PERFORMED, OTHER |
# | medication attributes | `strength`, `dose`, `frequency`, `route`, `duration`, `indication` |
# | investigation attributes | `value`, `unit` (+ `flags`, e.g. abnormal) |
# | attribute status | **DOCUMENTED** · **NOT_DOCUMENTED** (absent from the source) · **EXPLICIT_UNKNOWN** (source says unknown) · **AMBIGUOUS** · **CONFLICTING** (mentions disagree) · **REDACTED** (de-identification placeholder `___`) · **NOT_APPLICABLE** · EXTRACTION_FAILURE (the model gave a value that is not in the source; the value is discarded and kept only as `raw_value` for audit) |
# | time | `time_expression` (quoted), `event_start`, `event_end`, `time_lb`, `time_ub`, `time_precision` ∈ DAY, APPROXIMATE, MONTH, YEAR, ENCOUNTER, BOUNDED, UNKNOWN; `time_basis` ∈ EXPLICIT_DATE, NOTE_TIMESTAMP, COMPUTED_FROM_TIMESTAMP, ENCOUNTER_INTERVAL, CONSERVATIVE_BOUND, DOCUMENTED_AS_PRESENT, UNKNOWN (§14); `time_anchor`, `document_time`, `available_at` |
# | provenance | `patient_id`, `note_id`, `encounter_id`, `fact_id`, `span_start`, `span_end`, `span_status`, `section`, `extraction_method`, `review_flags`, `quarantine` (reasons a fact failed a hard source check; such facts are held out of the pipeline) |
#
# **Strength vs dose convention.** The amount written with the drug name is recorded as **strength** ("Paracetamol 750 mg was prescribed" → strength 750 mg, dose NOT_DOCUMENTED). Dose is recorded only when a per-administration amount is stated ("take 2 tablets", "20 units"). MIMIC medication lists such as "Furosemide 40 mg PO DAILY" are therefore stored as strength 40 mg with dose not separately stated. This is a deliberate conservative convention: it never claims more than the text says.

# %%
EVENT_TYPES = ["PROBLEM", "SYMPTOM", "FINDING", "MEDICATION", "INVESTIGATION", "PROCEDURE", "TREATMENT", "OUTCOME", "ALLERGY"]
ASSERTIONS = ["AFFIRMED", "NEGATED", "POSSIBLE", "HISTORICAL", "FAMILY_HISTORY", "CONDITIONAL"]
EXPERIENCERS = ["PATIENT", "FAMILY", "OTHER"]
ACTIONS = ["DIAGNOSED", "OBSERVED", "ORDERED", "RESULTED", "PRESCRIBED", "STARTED", "CONTINUED", "CHANGED", "STOPPED", "HELD",
           "RESTARTED", "RESOLVED", "IMPROVED", "WORSENED", "PERFORMED", "OTHER"]
STATUS = ["DOCUMENTED", "NOT_DOCUMENTED", "EXPLICIT_UNKNOWN", "AMBIGUOUS", "CONFLICTING", "REDACTED", "NOT_APPLICABLE", "EXTRACTION_FAILURE"]
MISSING_LIKE = {"NOT_DOCUMENTED", "EXPLICIT_UNKNOWN", "EXTRACTION_FAILURE", "REDACTED"}
ATTR_SLOTS_MED = ["strength", "dose", "frequency", "route", "duration", "indication"]
ATTR_SLOTS_LAB = ["value", "unit"]
TYPE_ALIASES = {"DIAGNOSIS": "PROBLEM", "CONDITION": "PROBLEM", "DISEASE": "PROBLEM", "DRUG": "MEDICATION", "MED": "MEDICATION",
                "LAB": "INVESTIGATION", "TEST": "INVESTIGATION", "IMAGING": "INVESTIGATION", "SIGN": "FINDING", "SURGERY": "PROCEDURE",
                "THERAPY": "TREATMENT", "INTERVENTION": "TREATMENT"}
ASSERT_ALIASES = {"PRESENT": "AFFIRMED", "POSITIVE": "AFFIRMED", "ABSENT": "NEGATED", "NEGATIVE": "NEGATED", "UNCERTAIN": "POSSIBLE",
                  "SUSPECTED": "POSSIBLE", "HYPOTHETICAL": "CONDITIONAL", "FAMILY": "FAMILY_HISTORY", "HISTORY": "HISTORICAL", "PAST": "HISTORICAL"}
STATUS_ALIASES = {"PRESENT": "DOCUMENTED", "MISSING": "NOT_DOCUMENTED", "ABSENT": "NOT_DOCUMENTED", "NOT_STATED": "NOT_DOCUMENTED",
                  "NULL": "NOT_DOCUMENTED", "NONE": "NOT_DOCUMENTED", "UNKNOWN": "EXPLICIT_UNKNOWN", "CONFLICT": "CONFLICTING", "NA": "NOT_APPLICABLE"}
ACTION_ALIASES = {"INITIATED": "STARTED", "DISCONTINUED": "STOPPED", "RESUMED": "RESTARTED", "INCREASED": "CHANGED",
                  "DECREASED": "CHANGED", "TITRATED": "CHANGED", "MEASURED": "RESULTED", "GIVEN": "STARTED", "ADMINISTERED": "STARTED"}

FACT_JSON_SCHEMA = {
    "type": "object", "required": ["evidence", "event_type", "concept", "assertion", "action"],
    "properties": {"evidence": {"type": "string"}, "event_type": {"enum": EVENT_TYPES}, "concept": {"type": "string"},
                   "assertion": {"enum": ASSERTIONS}, "experiencer": {"enum": EXPERIENCERS}, "action": {"enum": ACTIONS},
                   "time_expression": {"type": ["string", "null"]}, "reason": {"type": ["string", "null"]},
                   "attributes": {"type": "object", "additionalProperties": {"anyOf": [{"type": ["string", "null"]},
                                  {"type": "object", "properties": {"value": {"type": ["string", "null"]}, "status": {"enum": STATUS}}}]}}}}
_ = (RESULTS_DIR / "fact_json_schema.json").write_text(json.dumps(FACT_JSON_SCHEMA, indent=1))

# %% [markdown]
# ## 9. Clinical lexicon for normalisation
#
# A compact abbreviation/synonym lexicon (common MIMIC abbreviations, brand → generic drug names, lab analyte codes) maps surface forms to a canonical concept, e.g. "HTN" → hypertension, "Lasix" → furosemide, "Hgb" → hemoglobin. Unknown concepts are kept as cleaned text: normalisation never invents a concept. This is a stand-in for UMLS/RxNorm/SNOMED normalisation, which needs separate licensing.

# %%
CLINICAL_LEXICON = {
    # problems
    "hypertension": ("PROBLEM", ["htn", "high blood pressure"]), "hyperlipidemia": ("PROBLEM", ["hld", "dyslipidemia", "high cholesterol"]),
    "type 2 diabetes mellitus": ("PROBLEM", ["dm2", "t2dm", "dmii", "niddm", "type 2 diabetes", "diabetes mellitus type 2", "diabetes mellitus", "diabetes", "dm"]),
    "type 1 diabetes mellitus": ("PROBLEM", ["dm1", "t1dm", "iddm", "type 1 diabetes"]),
    "coronary artery disease": ("PROBLEM", ["cad"]), "heart failure": ("PROBLEM", ["chf", "congestive heart failure", "hfref", "hfpef", "systolic heart failure", "diastolic heart failure"]),
    "atrial fibrillation": ("PROBLEM", ["af", "afib", "a-fib", "a fib", "atrial fib", "paroxysmal atrial fibrillation"]),
    "chronic kidney disease": ("PROBLEM", ["ckd"]), "end-stage renal disease": ("PROBLEM", ["esrd"]), "acute kidney injury": ("PROBLEM", ["aki", "arf", "acute renal failure"]),
    "chronic obstructive pulmonary disease": ("PROBLEM", ["copd"]), "asthma": ("PROBLEM", []), "pneumonia": ("PROBLEM", ["pna", "cap", "hap"]),
    "urinary tract infection": ("PROBLEM", ["uti"]), "deep vein thrombosis": ("PROBLEM", ["dvt"]), "pulmonary embolism": ("PROBLEM", ["pe"]),
    "myocardial infarction": ("PROBLEM", ["mi", "nstemi", "stemi", "heart attack"]), "stroke": ("PROBLEM", ["cva", "cerebrovascular accident"]),
    "transient ischemic attack": ("PROBLEM", ["tia"]), "obstructive sleep apnea": ("PROBLEM", ["osa"]),
    "gastroesophageal reflux disease": ("PROBLEM", ["gerd", "reflux"]),
    "gastrointestinal bleed": ("PROBLEM", ["gi bleed", "gib", "ugib", "lgib", "upper gi bleed", "lower gi bleed", "gastrointestinal bleeding"]),
    "cirrhosis": ("PROBLEM", []), "hepatitis c": ("PROBLEM", ["hcv"]), "sepsis": ("PROBLEM", []), "cellulitis": ("PROBLEM", []),
    "anemia": ("PROBLEM", []), "hypothyroidism": ("PROBLEM", []), "depression": ("PROBLEM", ["mdd"]), "anxiety": ("PROBLEM", []),
    "dementia": ("PROBLEM", []), "seizure": ("PROBLEM", ["seizures"]), "delirium": ("PROBLEM", []), "hyponatremia": ("PROBLEM", []),
    "hyperkalemia": ("PROBLEM", []), "encephalopathy": ("PROBLEM", []), "pleural effusion": ("FINDING", ["effusion"]),
    "atelectasis": ("FINDING", []), "pulmonary edema": ("FINDING", []), "benign prostatic hyperplasia": ("PROBLEM", ["bph"]),
    "osteoarthritis": ("PROBLEM", ["oa"]), "alcohol use disorder": ("PROBLEM", ["etoh abuse", "alcohol abuse"]),
    # symptoms
    "chest pain": ("SYMPTOM", ["cp"]), "shortness of breath": ("SYMPTOM", ["sob", "dyspnea", "doe", "dyspnea on exertion"]),
    "fever": ("SYMPTOM", ["fevers", "febrile"]), "nausea": ("SYMPTOM", []), "vomiting": ("SYMPTOM", ["emesis"]),
    "abdominal pain": ("SYMPTOM", []), "diarrhea": ("SYMPTOM", []), "cough": ("SYMPTOM", []), "headache": ("SYMPTOM", []),
    "dizziness": ("SYMPTOM", []), "syncope": ("SYMPTOM", []), "edema": ("SYMPTOM", ["leg swelling", "lower extremity edema", "le edema"]),
    "fatigue": ("SYMPTOM", []), "weakness": ("SYMPTOM", []), "confusion": ("SYMPTOM", ["altered mental status", "ams"]),
    "melena": ("SYMPTOM", ["black stools"]), "hematochezia": ("SYMPTOM", ["brbpr"]), "hematemesis": ("SYMPTOM", []), "palpitations": ("SYMPTOM", []),
    # medications (generic <- brand/abbreviation)
    "aspirin": ("MEDICATION", ["asa"]), "atorvastatin": ("MEDICATION", ["lipitor"]), "simvastatin": ("MEDICATION", ["zocor"]),
    "metoprolol": ("MEDICATION", ["metoprolol tartrate", "metoprolol succinate", "metoprolol succinate xl", "lopressor", "toprol", "toprol xl"]),
    "carvedilol": ("MEDICATION", ["coreg"]), "lisinopril": ("MEDICATION", []), "losartan": ("MEDICATION", ["cozaar"]),
    "amlodipine": ("MEDICATION", ["norvasc"]), "furosemide": ("MEDICATION", ["lasix"]), "hydrochlorothiazide": ("MEDICATION", ["hctz"]),
    "spironolactone": ("MEDICATION", []), "warfarin": ("MEDICATION", ["coumadin"]), "apixaban": ("MEDICATION", ["eliquis"]),
    "rivaroxaban": ("MEDICATION", ["xarelto"]), "heparin": ("MEDICATION", []), "enoxaparin": ("MEDICATION", ["lovenox"]),
    "clopidogrel": ("MEDICATION", ["plavix"]), "insulin glargine": ("MEDICATION", ["glargine", "lantus"]),
    "insulin lispro": ("MEDICATION", ["lispro", "humalog"]), "insulin": ("MEDICATION", []), "metformin": ("MEDICATION", ["glucophage"]),
    "levothyroxine": ("MEDICATION", ["synthroid", "levothyroxine sodium"]), "omeprazole": ("MEDICATION", ["prilosec"]), "pantoprazole": ("MEDICATION", ["protonix"]),
    "acetaminophen": ("MEDICATION", ["paracetamol", "tylenol", "apap"]), "oxycodone": ("MEDICATION", []), "morphine": ("MEDICATION", []),
    "hydromorphone": ("MEDICATION", ["dilaudid"]), "gabapentin": ("MEDICATION", ["neurontin"]), "prednisone": ("MEDICATION", []),
    "albuterol": ("MEDICATION", []), "vancomycin": ("MEDICATION", ["vanc"]), "piperacillin-tazobactam": ("MEDICATION", ["zosyn", "pip-tazo"]),
    "ceftriaxone": ("MEDICATION", ["rocephin"]), "cefepime": ("MEDICATION", []), "ciprofloxacin": ("MEDICATION", ["cipro"]),
    "levofloxacin": ("MEDICATION", ["levaquin"]), "azithromycin": ("MEDICATION", ["zithromax"]), "metronidazole": ("MEDICATION", ["flagyl"]),
    "docusate": ("MEDICATION", ["colace"]), "senna": ("MEDICATION", []), "polyethylene glycol": ("MEDICATION", ["miralax"]),
    "ondansetron": ("MEDICATION", ["zofran"]), "lorazepam": ("MEDICATION", ["ativan"]), "quetiapine": ("MEDICATION", ["seroquel"]),
    "sertraline": ("MEDICATION", ["zoloft"]), "tamsulosin": ("MEDICATION", ["flomax"]), "potassium chloride": ("MEDICATION", ["kcl"]),
    "nitroglycerin": ("MEDICATION", ["ntg"]), "digoxin": ("MEDICATION", []), "amiodarone": ("MEDICATION", []), "diltiazem": ("MEDICATION", []),
    "hydralazine": ("MEDICATION", []),
    # investigations (incl. MIMIC lab codes)
    "hemoglobin": ("INVESTIGATION", ["hgb", "hb"]), "hematocrit": ("INVESTIGATION", ["hct"]), "white blood cell count": ("INVESTIGATION", ["wbc"]),
    "platelet count": ("INVESTIGATION", ["plt", "plt ct", "platelets"]), "creatinine": ("INVESTIGATION", ["cr", "creat"]),
    "blood urea nitrogen": ("INVESTIGATION", ["bun", "urean"]), "sodium": ("INVESTIGATION", ["na"]), "potassium": ("INVESTIGATION", ["k"]),
    "chloride": ("INVESTIGATION", ["cl"]), "bicarbonate": ("INVESTIGATION", ["hco3"]), "anion gap": ("INVESTIGATION", ["angap"]),
    "glucose": ("INVESTIGATION", []), "troponin t": ("INVESTIGATION", ["ctropnt", "trop", "troponin"]), "lactate": ("INVESTIGATION", []),
    "inr": ("INVESTIGATION", ["inr(pt)"]), "nt-probnp": ("INVESTIGATION", ["probnp", "ntprobnp", "bnp"]),
    "hemoglobin a1c": ("INVESTIGATION", ["hba1c", "a1c"]), "albumin": ("INVESTIGATION", []), "total bilirubin": ("INVESTIGATION", ["totbili", "tbili"]),
    "alt": ("INVESTIGATION", []), "ast": ("INVESTIGATION", []), "alkaline phosphatase": ("INVESTIGATION", ["alkphos"]),
    "lipase": ("INVESTIGATION", []), "tsh": ("INVESTIGATION", []), "magnesium": ("INVESTIGATION", ["mg"]), "phosphate": ("INVESTIGATION", ["phos"]),
    "calcium": ("INVESTIGATION", ["ca", "calcium total"]), "ejection fraction": ("INVESTIGATION", ["ef", "lvef"]),
    "chest x-ray": ("INVESTIGATION", ["cxr", "chest radiograph"]), "ct": ("INVESTIGATION", ["ct scan", "cat scan"]),
    "mri": ("INVESTIGATION", []), "echocardiogram": ("INVESTIGATION", ["echo", "tte", "tee"]), "electrocardiogram": ("INVESTIGATION", ["ekg", "ecg"]),
    "ultrasound": ("INVESTIGATION", ["us"]), "urinalysis": ("INVESTIGATION", ["ua"]), "blood culture": ("INVESTIGATION", ["blood cultures", "bcx"]),
    "urine culture": ("INVESTIGATION", ["ucx"]),
    # procedures / treatments
    "colonoscopy": ("PROCEDURE", []), "upper endoscopy": ("PROCEDURE", ["egd", "esophagogastroduodenoscopy"]),
    "cardiac catheterization": ("PROCEDURE", ["cardiac cath", "cath", "left heart catheterization"]), "pci": ("PROCEDURE", ["percutaneous coronary intervention"]),
    "cabg": ("PROCEDURE", ["coronary artery bypass graft"]), "intubation": ("PROCEDURE", []), "thoracentesis": ("PROCEDURE", []),
    "paracentesis": ("PROCEDURE", []), "hemodialysis": ("TREATMENT", ["hd", "dialysis"]), "blood transfusion": ("TREATMENT", ["transfusion", "prbc"]),
}
SYN2CANON = {}
for _c, (_t, _syns) in CLINICAL_LEXICON.items():
    SYN2CANON[_c] = _c
    for _s in _syns:
        SYN2CANON.setdefault(_s, _c)
ABBREV_RENDER = {"hb": "Hb", "hgb": "Hgb", "cr": "Cr", "na": "Na", "k": "K", "mg": "Mg", "ca": "Ca", "cl": "Cl", "hct": "Hct", "plt": "Plt"}

def _syn_patterns():
    pats = []
    for alias, canon in SYN2CANON.items():
        if len(alias) <= 3:   # short abbreviations: case-sensitive (HTN, Hb), never inside a unit like K/uL or mg
            if alias in ("mg", "ca", "us", "k", "pe", "cap", "cp", "ua", "hd", "dm", "oa", "ef", "cl", "na"):
                forms = re.escape(alias.upper()) if alias not in ABBREV_RENDER else "|".join({re.escape(alias.upper()), re.escape(ABBREV_RENDER[alias])})
            else:
                forms = "|".join(sorted({re.escape(alias.upper()), re.escape(alias.capitalize()), re.escape(ABBREV_RENDER.get(alias, alias.upper()))}))
            pats.append((alias, canon, re.compile(r"(?<![A-Za-z])(?:" + forms + r")(?![A-Za-z0-9/])")))   # "HD1" is hospital day 1, not dialysis
        else:
            pats.append((alias, canon, re.compile(r"(?<![A-Za-z])" + re.escape(alias) + r"(?![A-Za-z])", re.I)))
    return sorted(pats, key=lambda x: -len(x[0]))
SYN_PATTERNS = _syn_patterns()

def normalize_concept(text):
    if not text:
        return ""
    t = re.sub(r"\s+", " ", str(text).lower().strip(" .,:;()"))
    t = re.sub(r"\b(\d+(\.\d+)?\s*(mg|mcg|g|units?|ml|%)).*$", "", t).strip()
    t = re.sub(r"\b(xl|er|sr|cr|dr|hcl)\b\.?$", "", t).strip() or t
    if t in SYN2CANON:
        return SYN2CANON[t]
    import difflib
    best = difflib.get_close_matches(t, [k for k in SYN2CANON if len(k) > 4], n=1, cutoff=0.9)
    return SYN2CANON[best[0]] if best else t

def concept_type(c):
    return CLINICAL_LEXICON.get(c, (None, []))[0]

FREQ_MAP = {"bid": "bid", "twice daily": "bid", "twice a day": "bid", "b.i.d.": "bid", "tid": "tid", "three times daily": "tid", "t.i.d.": "tid",
            "qid": "qid", "four times daily": "qid", "daily": "daily", "once daily": "daily", "qd": "daily", "once a day": "daily",
            "every day": "daily", "qam": "qam", "qpm": "qpm", "at bedtime": "qhs", "qhs": "qhs", "nightly": "qhs", "prn": "prn",
            "as needed": "prn", "weekly": "weekly", "once": "once"}
ROUTE_MAP = {"po": "po", "by mouth": "po", "oral": "po", "orally": "po", "iv": "iv", "intravenous": "iv", "intravenously": "iv",
             "sc": "sc", "sq": "sc", "subq": "sc", "subcutaneous": "sc", "subcutaneously": "sc", "im": "im", "intramuscular": "im",
             "inh": "inh", "inhaled": "inh", "neb": "inh", "nebulized": "inh", "td": "td", "transdermal": "td", "patch": "td",
             "topical": "top", "tp": "top", "pr": "pr", "sl": "sl", "ng": "ng", "pv": "pv"}

def norm_value(slot, v):
    if v is None:
        return None
    s = str(v).strip().lower().strip(".,;")
    if not s:
        return None
    if slot == "frequency":
        m = re.search(r"q\s?(\d+)\s?h", s)
        if m:
            return f"q{m.group(1)}h"
        for k in sorted(FREQ_MAP, key=len, reverse=True):
            if re.search(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])", s):
                return FREQ_MAP[k]
        return s
    if slot == "route":
        for k in sorted(ROUTE_MAP, key=len, reverse=True):
            if re.search(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])", s):
                return ROUTE_MAP[k]
        return s
    if slot == "indication":
        return normalize_concept(s)
    return re.sub(r"\b(tablet|capsule|unit|puff|vial|pen|cap|tab)s\b", r"\1", s).replace(" ", "")

def value_in_text(slot, v, text):
    """Value grounding: the attribute value must be written in the source text."""
    if v is None:
        return False
    low = text.lower(); nv = norm_value(slot, v)
    if slot == "frequency":
        if re.fullmatch(r"q\d+h", nv or ""):
            return bool(re.search(r"q\s?" + nv[1:-1] + r"\s?h", low))
        aliases = [k for k, x in FREQ_MAP.items() if x == nv] + [nv]
        return any(re.search(r"(?<![a-z])" + re.escape(a) + r"(?![a-z])", low) for a in aliases if a)
    if slot == "route":
        aliases = [k for k, x in ROUTE_MAP.items() if x == nv] + [nv]
        return any(re.search(r"(?<![a-z])" + re.escape(a) + r"(?![a-z])", low) for a in aliases if a)
    if slot == "indication":
        c = normalize_concept(v)
        aliases = [c, str(v).lower()] + CLINICAL_LEXICON.get(c, (None, []))[1]
        return any(a and re.search(r"(?<![a-z])" + re.escape(a.lower()) + r"(?![a-z])", low) for a in aliases)
    compact = re.sub(r"(tablet|capsule|unit|puff|vial|pen|cap|tab)s", r"\1", re.sub(r"\s+", "", low))
    return bool(nv) and nv in compact

def _norm_enum(v, allowed, aliases, default):
    if v is None:
        return default, False
    s = str(v).strip().upper().replace(" ", "_").replace("-", "_")
    if s in allowed:
        return s, True
    return (aliases[s], True) if s in aliases else (default, False)

def ground_span(evidence, chunk_text, chunk_start):
    """Exact offsets of the quoted evidence in the note; never invents a quote."""
    if not evidence or not isinstance(evidence, str):
        return None, "NO_EVIDENCE"
    ev = evidence.strip().strip('"')
    i = chunk_text.find(ev)
    if i >= 0:
        return (chunk_start + i, chunk_start + i + len(ev)), "EXACT"
    i = chunk_text.lower().find(ev.lower())
    if i >= 0:
        return (chunk_start + i, chunk_start + i + len(ev)), "CASE_INSENSITIVE"
    toks = re.findall(r"\S+", ev)
    if toks:
        m = re.search(r"\s+".join(re.escape(t) for t in toks), chunk_text, re.I)
        if m:
            return (chunk_start + m.start(), chunk_start + m.end()), "WHITESPACE"
    return None, "UNGROUNDED"

def sentence_around(note_text, a, b):
    """The sentence (or list line) containing [a, b). A span that already ends with '.' ends the sentence there."""
    s = max(note_text.rfind("\n", 0, a), note_text.rfind(". ", 0, a)); s = 0 if s < 0 else s + 1
    ends = [x for x in (note_text.find("\n", b), note_text.find(". ", max(a, b - 1))) if x >= 0]
    e = min(ends) + 1 if ends else len(note_text)
    return note_text[s:e].strip()

# ---- source-level checks of the model's assertion / action / experiencer (deterministic; conservative) ----
NEG_RE = re.compile(r"\b(no|not|denies|denied|deny|denying|without|negative for|ruled out|rules out|free of|absence of|never|neither|nor)\b", re.I)
NEG_POST_RE = re.compile(r"^\W{0,3}(?:\w+\W+){0,4}?(was|is|were|are)?\s*(ruled out|negative|absent|not seen|not identified|unlikely)\b", re.I)
HEDGE_RE_SRC = re.compile(r"\b(possible|possibly|probable|probably|suspected|suspect|suspicion|likely|unlikely|cannot be excluded|can't be excluded|"
                          r"cannot rule out|concern for|concerning for|versus|vs\.?|questionable|query|\?|may|might|could|presumed|presumptive|"
                          r"differential|r/o|rule out|eval for|evaluate for|assess for)\b", re.I)
FAMILY_RE_SRC = re.compile(r"\b(mother|father|mom|dad|sister|brother|sibling|son|daughter|aunt|uncle|grandmother|grandfather|cousin|"
                           r"family history|fhx|fh|maternal|paternal|parents?)\b", re.I)
ACTION_CUE_RE = {
    "STARTED": r"start(ed|ing)?|initiat(ed|ing)|begun|began|commenced|given|received|administered|load(ed)?|placed on|put on|treated with|new(ly)? on|added",
    "STOPPED": r"stop(ped|ping)?|discontinu(ed|e|ing)|d/c'?d?|dc'?d|ceased|no longer|withdrawn|off\b|self-discontinued",
    "HELD": r"held|hold(ing)?|paused",
    "RESTARTED": r"restart(ed|ing)?|resum(ed|e|ing)|re-?started|re-?initiated|back on",
    "CHANGED": r"increas(ed|e|ing)|decreas(ed|e|ing)|reduc(ed|e|ing)|up-?titrated|down-?titrated|titrat(ed|ing)|chang(ed|e)|switch(ed)?|adjust(ed)?|taper(ed|ing)?|doubl(ed|e)|halv(ed|e)|lower(ed)?",
    "PRESCRIBED": r"prescri(bed|be|ption)|discharged on|rx|to take|will take|take\b",
}
ACTION_CUE_RE = {k: re.compile(r"\b(" + v + r")", re.I) for k, v in ACTION_CUE_RE.items()}
STOPLIKE = ("STOPPED", "HELD")
CLAUSE_SPLIT_RE = re.compile(r";|\.\s|\.$|,\s|\band\b|\bbut\b|\bthen\b|\bwhile\b|\bhowever\b", re.I)

def concept_aliases(concept, normalized):
    al = {concept.lower(), normalized.lower()} | {s.lower() for s in CLINICAL_LEXICON.get(normalized, (None, []))[1]}
    first = concept.lower().split()[0] if concept.split() else ""
    if len(first) >= 5:
        al.add(first)                       # "Metoprolol" for "Metoprolol Succinate XL"
    return {a for a in al if len(a) >= 2}

def find_concept(text, concept, normalized):
    """Earliest position of the concept (or a lexicon alias) in text; (-1, -1) if absent."""
    best = (-1, -1)
    for a in sorted(concept_aliases(concept, normalized), key=len, reverse=True):
        pat = (r"(?<![A-Za-z])" + re.escape(a) + r"(?![A-Za-z])")
        m = re.search(pat, text, 0 if len(a) <= 3 else re.I)
        if m is None and len(a) <= 3:
            m = re.search(pat, text, re.I) if a.upper() == a or a.lower() == a else None
        if m and (best[0] < 0 or m.start() < best[0]):
            best = (m.start(), m.end())
    return best

def _clauses(sent):
    """Clause boundaries as (start, end) offsets."""
    cuts = [0] + [m.end() for m in CLAUSE_SPLIT_RE.finditer(sent)] + [len(sent)]
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]

def _surface_spans(sent, surfaces):
    out = []
    for x in surfaces:
        x = str(x or "").strip()
        if len(x) >= 3:
            out += [(m.start(), m.end(), normalize_concept(x)) for m in re.finditer(r"(?<![A-Za-z])" + re.escape(x) + r"(?![A-Za-z])", sent, re.I)]
    return out

def concept_mentions(sent, etype=None, siblings=()):
    """(start, end, canonical concept) of clinical concept mentions in a sentence: lexicon concepts (of one type, or any type)
    plus the surface strings of the other facts the model extracted from the same chunk (so drugs or tests missing from the
    lexicon still count)."""
    spans = []
    for _, c, p in SYN_PATTERNS:
        if etype is None or concept_type(c) == etype:
            spans += [(m.start(), m.end(), c) for m in p.finditer(sent)]
    return sorted(set(spans + _surface_spans(sent, siblings)))

def _others(spans, pos, end, canonical=None):
    """Mentions of OTHER concepts: drops the mention itself, overlapping aliases, and other mentions of the same concept
    (a brand name in brackets, 'Metformin (Glucophage) 500 mg', is the same drug, not a boundary)."""
    return [(a, b) for a, b, c in spans if not (a < end and b > pos) and not (canonical and c == canonical)]

def attribute_segment(sent, pos, end, etype, siblings=(), canonical=None):
    """(start, end) of the stretch of the sentence that can hold this mention's attributes: from its clause start, but not before
    the previous mention of the same type, up to the next mention of the same type. 'Lisinopril was stopped, and amlodipine 5 mg
    was started' -> '5 mg' lies only in amlodipine's segment."""
    others = _others(concept_mentions(sent, etype, siblings), pos, end, canonical)
    nxt = min([a for a, b in others if a >= end], default=len(sent))
    prv = max([b for a, b in others if b <= pos], default=0)
    cl_start = next((a for a, b in _clauses(sent) if a <= pos < b), 0)
    return max(prv, cl_start), nxt

def time_window(sent, pos, end, siblings=(), canonical=None):
    """(start, end) of the text a time phrase may come from to belong to this mention: its own clause, extended to the previous
    and/or next clause only if that clause names no other clinical concept ('Two days prior to admission, he developed chest
    pain' attaches; 'Lisinopril was stopped 2 weeks ago, and amlodipine was started' does not attach to amlodipine)."""
    cl = _clauses(sent)
    i = next((k for k, (a, b) in enumerate(cl) if a <= pos < b), 0)
    a, b = cl[i]
    others = _others(concept_mentions(sent, None, siblings), pos, end, canonical)
    free = lambda x, y: not any(p < y and q > x for p, q in others)
    if i + 1 < len(cl) and free(*cl[i + 1]):
        b = cl[i + 1][1]
    if i > 0 and free(*cl[i - 1]):
        a = cl[i - 1][0]
    return a, b

def find_phrase(text, phrase):
    """All (start, end) occurrences of a phrase, case- and whitespace-insensitive."""
    toks = re.findall(r"\S+", str(phrase or "").strip().strip('"'))
    if not toks:
        return []
    return [(m.start(), m.end()) for m in re.finditer(r"(?<![A-Za-z0-9])" + r"\s+".join(re.escape(t) for t in toks) + r"(?![A-Za-z0-9])", text, re.I)]

def action_window(sent, pos, end):
    """The concept's clause plus the following clause (subjects are often elided: 'held given melena, restarted at discharge'),
    stopping before a clause that names another medication."""
    cl = _clauses(sent)
    i = next((k for k, (a, b) in enumerate(cl) if a <= pos < b), 0)
    a, b = cl[i]
    if i + 1 < len(cl):
        nxt = sent[cl[i + 1][0]:cl[i + 1][1]]
        if not any(concept_type(c) == "MEDICATION" and p.search(nxt) for _, c, p in SYN_PATTERNS):
            b = cl[i + 1][1]
    return sent[a:b]

def negation_window(sent, pos):
    """Text before the concept back to the last sentence/semicolon/contrast boundary (commas do not end negation scope:
    'denies fever, chills or cough')."""
    pre = sent[:pos]
    cut = max([m.end() for m in re.finditer(r";|\.\s|:\s|\bbut\b|\bhowever\b|\bexcept\b|\bwith\b(?!out)|\bpresents? with\b|\breports?\b|\bnotable for\b", pre, re.I)] + [0])
    return re.sub(r"\bno longer\b|\bnot only\b|\bno change\b|\bnot been\b", " ", pre[cut:], flags=re.I)

def check_semantics(fact, sent, sec):
    """Hard contradictions between the extracted fact and its own evidence sentence -> quarantine reasons.
    Weaker mismatches -> review flags. Deterministic and deliberately conservative; not a clinical NLP model."""
    q, flags = [], []
    pos, end = find_concept(sent, fact["concept"], fact["normalized_concept"])
    if pos < 0:
        return ["concept_not_in_evidence"], flags
    neg_pre = negation_window(sent, pos)
    negated_in_src = bool(NEG_RE.search(neg_pre)) or bool(NEG_POST_RE.search(sent[end:end + 60]))
    hedged_in_src = bool(HEDGE_RE_SRC.search(neg_pre[-60:])) or bool(re.search(
        r"^\W{0,3}(?:\w+\W+){0,3}?(versus|vs\.?|cannot be excluded|can't be excluded|not excluded|is (?:possible|likely|suspected)|likely|\?)", sent[end:end + 40], re.I))
    family_in_src = bool(FAMILY_RE_SRC.search(sent)) or sec == "FAMILY"
    a, act, et = fact["assertion"], fact["action"], fact["event_type"]
    if a == "NEGATED" and not negated_in_src:
        q.append("negation_not_in_source")
    if a in ("AFFIRMED", "HISTORICAL") and negated_in_src and not (et == "MEDICATION" and act in STOPLIKE):
        q.append("source_negates_fact")
    if a == "AFFIRMED" and hedged_in_src and et in ("PROBLEM", "FINDING", "SYMPTOM"):
        q.append("source_hedges_fact")
    if a == "POSSIBLE" and not hedged_in_src:
        flags.append("uncertainty_cue_absent")
    if a == "FAMILY_HISTORY" and not family_in_src:
        q.append("family_history_not_in_source")
    if a != "FAMILY_HISTORY" and sec == "FAMILY":
        q.append("family_section_fact_attributed_to_patient")
    if et == "MEDICATION":
        win = action_window(sent, pos, end)
        cues = {k for k, rx in ACTION_CUE_RE.items() if rx.search(win)}
        if act in ("STARTED", "STOPPED", "HELD", "RESTARTED", "CHANGED", "PRESCRIBED") and act not in cues:
            if act == "STOPPED" and "HELD" in cues or act == "HELD" and "STOPPED" in cues:
                flags.append("stopped_vs_held_ambiguous")
            elif act == "PRESCRIBED" and sec in ("MEDS_DISCHARGE", "INSTRUCTIONS"):
                pass                                    # a discharge list line is a prescription without a verb
            else:
                q.append(f"action_{act.lower()}_not_supported" + (f"_source_says_{'_'.join(sorted(cues)).lower()}" if cues else ""))
        if act in ("CONTINUED", "OTHER") and cues & set(STOPLIKE) and not cues & {"RESTARTED", "STARTED"}:
            q.append("source_says_stopped_or_held")
    return q, flags

def validate_fact(raw, chunk, method, siblings=()):
    """Schema + source validation of one raw fact. Returns (fact or None, issues). A returned fact carries
    fact["quarantine"]: a non-empty list means it failed a hard check and must NOT enter the event graph or retrieval
    index; it is kept, with its reasons, for human review. `siblings`: concepts of the other facts extracted from the same chunk,
    used as mention boundaries for attribute and time-phrase attachment."""
    issues = []
    if not isinstance(raw, dict):
        return None, ["not_an_object"]
    et, _ = _norm_enum(raw.get("event_type"), EVENT_TYPES, TYPE_ALIASES, None)
    if et is None:
        return None, ["bad_event_type"]
    concept = str(raw.get("concept") or "").strip()
    if not concept or "___" == concept.strip():
        return None, ["empty_or_redacted_concept"]
    assertion, ok = _norm_enum(raw.get("assertion"), ASSERTIONS, ASSERT_ALIASES, "AFFIRMED")
    if not ok:
        issues.append("assertion_defaulted")
    exp, _ = _norm_enum(raw.get("experiencer"), EXPERIENCERS, {"PT": "PATIENT", "SELF": "PATIENT", "RELATIVE": "FAMILY"}, "PATIENT")
    if assertion == "FAMILY_HISTORY":
        exp = "FAMILY"
    action, _ = _norm_enum(raw.get("action"), ACTIONS, ACTION_ALIASES, "OTHER")
    note_text = NOTE_TEXT[chunk["note_id"]]
    ctext = note_text[int(chunk["start"]):int(chunk["end"])]
    span, span_status = ground_span(raw.get("evidence"), ctext, int(chunk["start"]))
    quarantine = []
    if span is None:
        quarantine.append("evidence_quote_not_in_source")      # no substitution with another sentence: unverifiable -> review
    context = sentence_around(note_text, *span) if span else ""
    sec = section_at(chunk["note_id"], span[0]) if span else chunk["section"]
    normalized = normalize_concept(concept)
    if span is not None and method != "regex_lab":
        q, fl = check_semantics({"concept": concept, "normalized_concept": normalized, "assertion": assertion, "action": action,
                                 "event_type": et}, context, sec)
        quarantine += q; issues += fl
    own = {a.lower() for a in concept_aliases(concept, normalized)}
    siblings = [x for x in siblings if str(x or "").strip().lower() not in own]
    cpos, cend = find_concept(context, concept, normalized) if span is not None else (-1, -1)
    # attribute scope: this mention's own segment of the sentence (not the whole sentence)
    if cpos >= 0 and et in ("MEDICATION", "INVESTIGATION") and method != "regex_lab":
        sa, sb = attribute_segment(context, cpos, cend, et, siblings, normalized)
        seg_text = context[sa:sb]
    else:
        seg_text = context
    slots = ATTR_SLOTS_MED if et == "MEDICATION" else (ATTR_SLOTS_LAB if et == "INVESTIGATION" else [])
    raw_attrs = raw.get("attributes") if isinstance(raw.get("attributes"), dict) else {}
    attrs = {}
    for s in slots:
        rv = raw_attrs.get(s)
        val, st = (rv.get("value"), rv.get("status")) if isinstance(rv, dict) else (rv, None)
        val = None if val in ("", "null", "None", "N/A", "n/a") else (str(val) if isinstance(val, (int, float)) else val)
        status, _ = _norm_enum(st, STATUS, STATUS_ALIASES, None)
        if val is not None and "___" in str(val):
            attrs[s] = {"value": None, "status": "REDACTED"}; continue
        if status is None:
            status = "DOCUMENTED" if val is not None else "NOT_DOCUMENTED"
        if status == "DOCUMENTED" and val is None:
            status = "NOT_DOCUMENTED"; issues.append(f"{s}:documented_without_value")
        if val is not None and status in ("NOT_DOCUMENTED", "EXPLICIT_UNKNOWN"):
            status = "DOCUMENTED"
        if status == "DOCUMENTED" and not value_in_text(s, val, seg_text):
            why = "value_belongs_to_other_mention" if value_in_text(s, val, context) else "value_not_in_source"
            issues.append(f"{s}:{why}")
            attrs[s] = {"value": None, "raw_value": val, "status": "EXTRACTION_FAILURE", "rejected_because": why}; continue
        attrs[s] = {"value": val if status in ("DOCUMENTED", "AMBIGUOUS", "CONFLICTING") else None, "status": status}
    # time phrase: must be written in the evidence sentence AND attached to this mention; otherwise it is removed (never normalised)
    texpr, tspan, trej = raw.get("time_expression") or None, None, None
    if texpr is not None:
        texpr = str(texpr).strip()
        hits = find_phrase(context, texpr) if context else []
        if not hits:
            trej, texpr = {"phrase": texpr, "why": "time_expression_not_in_source"}, None
        elif cpos >= 0:
            wa, wb = time_window(context, cpos, cend, siblings, normalized)
            att = [h for h in hits if h[0] >= wa and h[1] <= wb]
            if att:
                tspan = [att[0][0], att[0][1]]; texpr = context[att[0][0]:att[0][1]]
            else:
                trej, texpr = {"phrase": texpr, "why": "time_expression_not_attached_to_this_fact"}, None
        if trej:
            issues.append(trej["why"])
    fact = {"fact_id": None, "patient_id": chunk["patient_id"], "note_id": chunk["note_id"], "encounter_id": chunk["encounter_id"],
            "chunk_id": chunk["chunk_id"], "section": sec, "note_type": chunk["note_type"], "event_type": et, "concept": concept,
            "normalized_concept": normalized, "assertion": assertion, "experiencer": exp, "action": action,
            "attributes": attrs, "flags": raw.get("flags") or [], "time_expression": texpr, "time_expression_rejected": trej,
            "llm_event_date": raw.get("event_date") or None, "reason": raw.get("reason") or None,
            "evidence": raw.get("evidence"), "span_start": span[0] if span else None, "span_end": span[1] if span else None,
            "span_status": span_status, "document_time": chunk["doc_time"], "available_at": NOTE_AVAIL[chunk["note_id"]],
            "extraction_method": method, "review_flags": [i for i in issues if i != "assertion_defaulted"], "quarantine": quarantine}
    if fact["reason"]:
        fact["normalized_reason"] = normalize_concept(fact["reason"])
        scope = (seg_text + " " + action_window(context, cpos, cend)) if (et == "MEDICATION" and cpos >= 0) else context
        if span is not None and not find_concept(scope, fact["reason"], fact["normalized_reason"])[0] >= 0:
            fact["review_flags"].append("reason_not_in_this_mentions_scope"); fact["reason"] = None; fact.pop("normalized_reason")
    return fact, issues + [f"quarantine:{x.split('_source_says')[0]}" for x in quarantine]

# %% [markdown]
# ## 10. Extraction prompt (schema-guided, missingness-aware, MIMIC-style examples)
#
# The system prompt defines every field, the strength-vs-dose rule, negation/uncertainty/history/family rules and the attribute statuses. **Compact attribute form:** the model writes only attributes that are documented, plus explicit statuses (EXPLICIT_UNKNOWN, AMBIGUOUS, REDACTED); every attribute it omits is stored as NOT_DOCUMENTED by the validator. This halves output length for medication lists without changing the stored semantics. Three few-shot conversations use **invented** MIMIC-style text (numbered discharge medication lists, `___` redactions, an HPI with relative times, a radiology impression). They are not copied from MIMIC. The prompt's SHA-256 hash is recorded.

# %%
SYSTEM_PROMPT = """You are a clinical information extraction system. Extract every atomic clinical fact stated in the NOTE TEXT.
Use only the text. Never add knowledge that is not written. Return JSON only: {"facts": [ ... ]}.

Each fact has these keys:
- "evidence": the shortest exact quote from the text that states the fact (copy characters exactly; at most one sentence or list line).
- "event_type": PROBLEM | SYMPTOM | FINDING | MEDICATION | INVESTIGATION | PROCEDURE | TREATMENT | OUTCOME | ALLERGY.
  FINDING = examination or imaging finding. OUTCOME = a change in an existing problem (resolved, improved, worsened).
- "concept": the clinical concept as written (drug, disease, symptom, finding, test, procedure). No dose inside the concept.
- "assertion": AFFIRMED | NEGATED | POSSIBLE | HISTORICAL | FAMILY_HISTORY | CONDITIONAL.
  "no", "denies", "negative for", "without", "ruled out" -> NEGATED. "possible", "likely", "suspected", "concern for", "versus" -> POSSIBLE.
  Past medical/surgical history, "h/o", "s/p" -> HISTORICAL. A relative's condition -> FAMILY_HISTORY (never the patient's diagnosis).
  A clinical question in a radiology INDICATION ("eval for pneumonia") -> CONDITIONAL.
- "experiencer": PATIENT | FAMILY | OTHER.
- "action": DIAGNOSED | OBSERVED | ORDERED | RESULTED | PRESCRIBED | STARTED | CONTINUED | CHANGED | STOPPED | HELD | RESTARTED |
  RESOLVED | IMPROVED | WORSENED | PERFORMED | OTHER. A medication list line without a verb -> CONTINUED.
- "time_expression": exact quote of the time phrase attached to this fact ("3 days prior to admission", "on HD2", "2 weeks ago",
  "in ___"), or null if none is written. Do not compute dates.
- "attributes": MEDICATION: strength, dose, frequency, route, duration, indication. INVESTIGATION: value, unit. Other types: omit.
  Write ONLY the attributes that are written in the text, as plain strings, e.g. {"strength": "40 mg", "route": "PO", "frequency": "DAILY"}.
  Omitted attributes are recorded as NOT_DOCUMENTED. Never guess a dose, route, frequency or indication.
  * strength = the amount written with the drug name ("750 mg", "100 unit/mL"). dose = an amount per administration stated separately
    ("1 tab", "2 puffs", "20 units", "take 2 tablets"). "Paracetamol 750 mg was prescribed" -> {"strength": "750 mg"} only.
  * If the text says the dose is unknown -> "dose": {"status": "EXPLICIT_UNKNOWN"}. A value shown as ___ -> {"status": "REDACTED"}.
  * indication only if the text states what the drug is for ("for afib", "for pain").
- "reason": the stated reason for a STOPPED, HELD or CHANGED medication ("held given melena" -> "melena"), else null.

Rules: one fact per concept mention; a line may contain several facts. A medication's indication or stop reason is recorded inside
that medication fact, not as a separate fact. Skip names, ___ placeholders, section headers, vital-sign tables and pure dates.
If the text contains no clinical fact, return {"facts": []}."""

FEWSHOT = [
    ("NOTE TYPE: discharge summary\nSECTION: Discharge Medications\nNOTE DATE: 2180-04-12\nTEXT:\n<<<\n"
     "1. Aspirin 81 mg PO DAILY \n2. Metoprolol Succinate XL 50 mg PO DAILY \n3. Paracetamol 750 mg \n4. Lisinopril ___ mg PO DAILY \n"
     "5. Insulin Glargine 100 unit/mL 20 units SC at bedtime\n6. Warfarin (dose unknown) PO DAILY\n>>>",
     {"facts": [
         {"evidence": "Aspirin 81 mg PO DAILY", "event_type": "MEDICATION", "concept": "Aspirin", "assertion": "AFFIRMED", "action": "CONTINUED",
          "time_expression": None, "attributes": {"strength": "81 mg", "route": "PO", "frequency": "DAILY"}, "reason": None},
         {"evidence": "Metoprolol Succinate XL 50 mg PO DAILY", "event_type": "MEDICATION", "concept": "Metoprolol Succinate XL", "assertion": "AFFIRMED",
          "action": "CONTINUED", "time_expression": None, "attributes": {"strength": "50 mg", "route": "PO", "frequency": "DAILY"}, "reason": None},
         {"evidence": "Paracetamol 750 mg", "event_type": "MEDICATION", "concept": "Paracetamol", "assertion": "AFFIRMED", "action": "CONTINUED",
          "time_expression": None, "attributes": {"strength": "750 mg"}, "reason": None},
         {"evidence": "Lisinopril ___ mg PO DAILY", "event_type": "MEDICATION", "concept": "Lisinopril", "assertion": "AFFIRMED", "action": "CONTINUED",
          "time_expression": None, "attributes": {"strength": {"status": "REDACTED"}, "route": "PO", "frequency": "DAILY"}, "reason": None},
         {"evidence": "Insulin Glargine 100 unit/mL 20 units SC at bedtime", "event_type": "MEDICATION", "concept": "Insulin Glargine",
          "assertion": "AFFIRMED", "action": "CONTINUED", "time_expression": None,
          "attributes": {"strength": "100 unit/mL", "dose": "20 units", "route": "SC", "frequency": "at bedtime"}, "reason": None},
         {"evidence": "Warfarin (dose unknown) PO DAILY", "event_type": "MEDICATION", "concept": "Warfarin", "assertion": "AFFIRMED", "action": "CONTINUED",
          "time_expression": None, "attributes": {"dose": {"status": "EXPLICIT_UNKNOWN"}, "route": "PO", "frequency": "DAILY"}, "reason": None}]}),
    ("NOTE TYPE: discharge summary\nSECTION: History of Present Illness\nNOTE DATE: 2181-09-03\nTEXT:\n<<<\n"
     "Mr. ___ is a ___ year old man with h/o CAD s/p CABG, HFrEF (EF 30%), and AFib on apixaban who presents with 3 days of "
     "worsening dyspnea. He denies chest pain. Lasix was increased to 80 mg daily 1 week prior to admission. Mother with breast cancer.\n>>>",
     {"facts": [
         {"evidence": "h/o CAD", "event_type": "PROBLEM", "concept": "CAD", "assertion": "HISTORICAL", "action": "OBSERVED", "time_expression": None, "reason": None},
         {"evidence": "s/p CABG", "event_type": "PROCEDURE", "concept": "CABG", "assertion": "HISTORICAL", "action": "PERFORMED", "time_expression": None, "reason": None},
         {"evidence": "HFrEF (EF 30%)", "event_type": "PROBLEM", "concept": "HFrEF", "assertion": "HISTORICAL", "action": "OBSERVED", "time_expression": None, "reason": None},
         {"evidence": "EF 30%", "event_type": "INVESTIGATION", "concept": "EF", "assertion": "HISTORICAL", "action": "RESULTED", "time_expression": None,
          "attributes": {"value": "30", "unit": "%"}, "reason": None},
         {"evidence": "AFib on apixaban", "event_type": "PROBLEM", "concept": "AFib", "assertion": "HISTORICAL", "action": "OBSERVED", "time_expression": None, "reason": None},
         {"evidence": "AFib on apixaban", "event_type": "MEDICATION", "concept": "apixaban", "assertion": "AFFIRMED", "action": "CONTINUED",
          "time_expression": None, "attributes": {}, "reason": None},
         {"evidence": "presents with 3 days of worsening dyspnea", "event_type": "SYMPTOM", "concept": "dyspnea", "assertion": "AFFIRMED",
          "action": "WORSENED", "time_expression": "3 days", "reason": None},
         {"evidence": "He denies chest pain", "event_type": "SYMPTOM", "concept": "chest pain", "assertion": "NEGATED", "action": "OBSERVED",
          "time_expression": None, "reason": None},
         {"evidence": "Lasix was increased to 80 mg daily 1 week prior to admission", "event_type": "MEDICATION", "concept": "Lasix",
          "assertion": "AFFIRMED", "action": "CHANGED", "time_expression": "1 week prior to admission",
          "attributes": {"strength": "80 mg", "frequency": "daily"}, "reason": None},
         {"evidence": "Mother with breast cancer", "event_type": "PROBLEM", "concept": "breast cancer", "assertion": "FAMILY_HISTORY",
          "experiencer": "FAMILY", "action": "OBSERVED", "time_expression": None, "reason": None}]}),
    ("NOTE TYPE: radiology report\nSECTION: see headers in the text\nNOTE DATE: 2182-01-15\nTEXT:\n<<<\n"
     "INDICATION: ___ year old woman with fever and cough // eval for pneumonia\nIMPRESSION:\n1. No evidence of pneumonia.\n"
     "2. Small left pleural effusion with adjacent atelectasis versus consolidation.\n>>>",
     {"facts": [
         {"evidence": "woman with fever and cough", "event_type": "SYMPTOM", "concept": "fever", "assertion": "AFFIRMED", "action": "OBSERVED", "time_expression": None, "reason": None},
         {"evidence": "woman with fever and cough", "event_type": "SYMPTOM", "concept": "cough", "assertion": "AFFIRMED", "action": "OBSERVED", "time_expression": None, "reason": None},
         {"evidence": "eval for pneumonia", "event_type": "PROBLEM", "concept": "pneumonia", "assertion": "CONDITIONAL", "action": "ORDERED", "time_expression": None, "reason": None},
         {"evidence": "No evidence of pneumonia", "event_type": "PROBLEM", "concept": "pneumonia", "assertion": "NEGATED", "action": "OBSERVED", "time_expression": None, "reason": None},
         {"evidence": "Small left pleural effusion", "event_type": "FINDING", "concept": "pleural effusion", "assertion": "AFFIRMED", "action": "OBSERVED", "time_expression": None, "reason": None},
         {"evidence": "adjacent atelectasis versus consolidation", "event_type": "FINDING", "concept": "atelectasis", "assertion": "POSSIBLE", "action": "OBSERVED", "time_expression": None, "reason": None},
         {"evidence": "adjacent atelectasis versus consolidation", "event_type": "FINDING", "concept": "consolidation", "assertion": "POSSIBLE", "action": "OBSERVED", "time_expression": None, "reason": None}]}),
]

def chunk_user_message(ch):
    kind = {"DS": "discharge summary", "RR": "radiology report"}.get(ch["note_type"], str(ch["note_type"]))
    title = "see headers in the text" if ch["section"] == "MULTI" else ch["section"].replace("_", " ").title()
    return (f"NOTE TYPE: {kind}\nSECTION: {title}\nNOTE DATE: {str(ch['doc_time'])[:10]}\nTEXT:\n<<<\n"
            f"{NOTE_TEXT[ch['note_id']][int(ch['start']):int(ch['end'])]}\n>>>")

def build_messages(ch):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for u, a in FEWSHOT:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": json.dumps(a)}]
    msgs.append({"role": "user", "content": chunk_user_message(ch)})
    return msgs

PROMPT_HASH = sha(json.dumps([SYSTEM_PROMPT, FEWSHOT], default=str), 64)
_ = (RESULTS_DIR / "prompt_hash.json").write_text(json.dumps({"extraction_prompt_sha256": PROMPT_HASH}, indent=1))

# %% [markdown]
# ## 11. Local LLM runtime
#
# * **Model choice (measured on this machine).** One GPU with ≥ 22 GB → `Qwen/Qwen2.5-7B-Instruct` in bf16 (≈ 15.2 GB of weights). Otherwise → `Qwen/Qwen2.5-3B-Instruct` in fp16/bf16 (≈ 6.2 GB), which leaves room for batching on a 16 GB T4/P100. Running 7B on a T4 would need 4-bit quantisation (`llm_load_in_4bit=True`), which is slower and changes the model's numerics; it is not the default.
# * **Tokenizer.** The model's own Qwen2 BPE tokenizer and chat template; left padding for batched generation.
# * **Decoding.** Greedy (`do_sample=False`, `num_beams=1`, `repetition_penalty=1.0`, so exact quoting is not penalised). Under greedy decoding the sampling temperature is irrelevant.
# * **Batching.** Prompts sorted by length; batch size from VRAM (T4: 6 for 3B; A100-40GB: 16). A batch that runs out of memory is split in half recursively; a single prompt then retries with a 256-token budget. Other errors are caught per batch and recorded against each chunk.
# * **Version tolerance.** The chat template is rendered to text (`tokenize=False`) and tokenised separately; only `input_ids`/`attention_mask` reach `generate`; `dtype=` from transformers 4.56, `torch_dtype=` before.

# %%
def choose_llm():
    if CONFIG["llm_model_id"] != "auto":
        return CONFIG["llm_model_id"]
    return "Qwen/Qwen2.5-7B-Instruct" if MAX_VRAM >= 22 else "Qwen/Qwen2.5-3B-Instruct"

def _dtype_kwargs(dtype):
    return {"dtype": dtype} if TF_VERSION >= (4, 56) else {"torch_dtype": dtype}

def peft_compat():
    """Recent peft releases reference torch.distributed.tensor without importing it; transformers >= 5 imports it as a side
    effect, older transformers do not (AttributeError: module 'torch.distributed' has no attribute 'tensor')."""
    try:
        import torch.distributed.tensor  # noqa: F401
    except Exception:
        pass

def model_size_billion(model_id):
    """Nominal size from the model name ('Qwen2.5-7B-Instruct' -> 7.0); None if the name has no size."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*[Bb](?![a-zA-Z])", str(model_id).split("/")[-1])
    return float(m.group(1)) if m else None

def needs_4bit(model_id):
    """4-bit only when 16-bit weights (+20% working memory) would not fit in 90% of the GPU."""
    b = model_size_billion(model_id)
    return bool(torch.cuda.is_available() and b and 2 * b * 1.2 > 0.9 * MAX_VRAM)

class LocalLLM:
    def __init__(self, model_id, adapter_path=None, load_in_4bit=None, role="fact extraction, summary generation, claim judging/repair"):
        """model_id: HF id or local path. adapter_path: a LoRA adapter to apply (fine-tuned model). load_in_4bit: True/False/'auto'
        (None = CONFIG['llm_load_in_4bit'])."""
        from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
        self.GenerationConfig, self.model_id, self.adapter_path = GenerationConfig, model_id, adapter_path
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        cuda = torch.cuda.is_available()
        self.dtype = (torch.bfloat16 if bf16_ok() else torch.float16) if cuda else torch.float32
        kwargs = _dtype_kwargs(self.dtype)
        want4 = CONFIG["llm_load_in_4bit"] if load_in_4bit is None else load_in_4bit
        want4 = needs_4bit(model_id) if want4 == "auto" else (bool(want4) and cuda)
        self.quantized = False
        if want4:
            if _version("bitsandbytes") is None:
                pip_install_missing(["bitsandbytes"])
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=self.dtype)
            self.quantized = True
        self.device_map = None
        if cuda and _version("accelerate"):
            self.device_map = {"": 0} if (self.quantized or not needs_4bit(model_id)) else "auto"
            kwargs["device_map"] = self.device_map
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        if self.device_map is None:
            self.model.to(DEVICE)
        n_params = self.model.num_parameters() if hasattr(self.model, "num_parameters") else sum(p.numel() for p in self.model.parameters())
        if adapter_path:
            peft_compat()
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter_path))
        self.model.eval()
        self.input_device = next(self.model.parameters()).device
        self.eos = getattr(self.model.generation_config, "eos_token_id", None) or self.tok.eos_token_id
        cfg = self.model.config
        self.info = {"model_id": model_id, "role": role, "adapter": str(adapter_path) if adapter_path else None,
                     "parameters_billion": round(n_params / 1e9, 3),
                     "architecture": (cfg.architectures or [type(self.model).__name__])[0], "tokenizer": type(self.tok).__name__,
                     "tokenizer_vocab_size": len(self.tok), "max_position_embeddings": getattr(cfg, "max_position_embeddings", None),
                     "dtype": str(self.dtype).replace("torch.", ""), "quantization": "4-bit NF4 (double quant)" if self.quantized else "none",
                     "device_map": str(self.device_map), "transformers": transformers.__version__, "torch": torch.__version__,
                     "decoding": "greedy; do_sample=False; num_beams=1; repetition_penalty=1.0"}
        if torch.cuda.is_available():
            self.info["gpu_memory_after_load_gb"] = round(torch.cuda.memory_allocated() / 1024**3, 2)
        log(f"LLM loaded: {json.dumps(self.info)}")

    def render(self, messages):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def n_tokens(self, text):
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    @torch.inference_mode()
    def _gen_batch(self, prompts, max_new_tokens):
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(self.input_device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        gc_ = self.GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, repetition_penalty=1.0,
                                    pad_token_id=self.tok.pad_token_id, eos_token_id=self.eos)
        out = self.model.generate(**enc, generation_config=gc_)
        return self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def _safe(self, batch, max_new_tokens):
        try:
            return self._gen_batch(batch, max_new_tokens)
        except Exception as e:
            if "out of memory" not in str(e).lower():
                raise
            free_gpu()
            if len(batch) > 1:
                h = len(batch) // 2; log(f"OOM with batch {len(batch)}; splitting")
                return self._safe(batch[:h], max_new_tokens) + self._safe(batch[h:], max_new_tokens)
            if max_new_tokens > 256:
                log("OOM on one prompt; retrying with max_new_tokens=256"); return self._safe(batch, 256)
            raise

    def generate(self, prompts, max_new_tokens, batch_size):
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        res = [None] * len(prompts)
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            for j, o in zip(idx, self._safe([prompts[k] for k in idx], max_new_tokens)):
                res[j] = o
        return res

def auto_batch_size(model_id):
    if CONFIG["gen_batch_size"] != "auto":
        return int(CONFIG["gen_batch_size"])
    if not torch.cuda.is_available():
        return 1
    big = "7B" in model_id
    for vram, (b7, b3) in [(70, (16, 24)), (38, (8, 16)), (22, (4, 8))]:
        if MAX_VRAM >= vram:
            return b7 if big else b3
    return 2 if big else 6

_LLM = None
def get_llm():
    global _LLM
    if _LLM is None:
        _LLM = LocalLLM(choose_llm())
    return _LLM

def unload_llm():
    global _LLM
    _LLM = None; free_gpu()

def parse_json_obj(s):
    if not s:
        return None
    t = re.sub(r"```$", "", re.sub(r"^```(?:json)?", "", s.strip()).strip()).strip()
    cands = []
    i, j = t.find("{"), t.rfind("}")
    if i >= 0 and j > i:
        cands.append(t[i:j + 1])
    k, l = t.find("["), t.rfind("]")
    if k >= 0 and l > k:
        cands.append(t[k:l + 1])
    for c in cands:
        for attempt in (c, re.sub(r",\s*([}\]])", r"\1", c)):
            try:
                obj = json.loads(attempt)
                return {"facts": obj} if isinstance(obj, list) else obj
            except Exception:
                continue
    return None

REPAIR_SYSTEM = "You repair malformed JSON. Return only valid JSON with the same content and keys. Do not add new content."

def llm_json_batch(llm, message_lists, max_new_tokens, batch_size, retries):
    raw = llm.generate([llm.render(m) for m in message_lists], max_new_tokens, batch_size)
    parsed = [parse_json_obj(r) for r in raw]
    for _ in range(retries):
        bad = [i for i, p in enumerate(parsed) if p is None]
        if not bad:
            break
        fixed = llm.generate([llm.render([{"role": "system", "content": REPAIR_SYSTEM}, {"role": "user", "content": raw[i][:6000]}]) for i in bad],
                             max_new_tokens, batch_size)
        for i, f in zip(bad, fixed):
            parsed[i] = parse_json_obj(f); raw[i] = raw[i] + "\n<<REPAIR>>\n" + f
    return raw, parsed

# %% [markdown]
# ## 12. Deterministic extractors: MIMIC lab tables (always) and a rule extractor (CPU debugging only)
#
# **Lab-table parser.** In MIMIC "Pertinent Results", lab panels are written as `analyte-value` tokens, with `*` marking an abnormal value. The parser records one INVESTIGATION fact per token with the exact character span, the value as written (including `<`/`>`), `unit` = NOT_DOCUMENTED (units are not printed in these tables), and an `abnormal` flag. Dates on these lines are redacted, so they are timed to the admission (ENCOUNTER). This is exact and cheap, so the LLM is spent on narrative text.
#
# **Rule extractor.** Lexicon + regex extraction (negation/uncertainty/history/family cues, medication slot regexes). It exists for CPU smoke tests (`extractor="rule"`) and is **not** the EviTime extractor; its recall is limited to the lexicon.

# %%
LAB_PARSE_RE = re.compile(r"(?<![A-Za-z0-9])(Plt Ct|[A-Za-z%#][A-Za-z0-9%#()]*)-([<>]?\d+(?:\.\d+)?)(\*?)")
NON_LAB_TOKENS = {"am", "pm", "blood", "urine", "x", "s", "c"}

def parse_lab_line(note_id, a, b):
    text = NOTE_TEXT[note_id][a:b]
    out = []
    for m in LAB_PARSE_RE.finditer(text):
        name, val, star = m.group(1), m.group(2), m.group(3)
        if name.lower() in NON_LAB_TOKENS or re.fullmatch(r"\d+", name):
            continue
        out.append({"evidence": m.group(0), "event_type": "INVESTIGATION", "concept": name, "assertion": "AFFIRMED", "experiencer": "PATIENT",
                    "action": "RESULTED", "time_expression": None, "attributes": {"value": val, "unit": None},
                    "flags": ["abnormal"] if star else [], "reason": None, "_span": (a + m.start(), a + m.end())})
    return out

def lab_facts_for_notes(note_ids):
    facts = []
    labs = SENTS[(SENTS.lab_line) & (SENTS.note_id.isin(note_ids))]
    for r in labs.itertuples(index=False):
        ch = {"note_id": r.note_id, "patient_id": r.patient_id, "encounter_id": NOTE_ENC[r.note_id], "chunk_id": f"{r.note_id}:lab{r.start}",
              "section": r.section, "note_type": NOTE_TYPE[r.note_id], "start": r.start, "end": r.end, "doc_time": NOTE_CHART[r.note_id]}
        for raw in parse_lab_line(r.note_id, r.start, r.end):
            f, _ = validate_fact(raw, ch, "regex_lab")
            if f and not f["quarantine"]:
                f["span_start"], f["span_end"], f["span_status"] = raw["_span"][0], raw["_span"][1], "EXACT"
                facts.append(f)
    return facts

NEG_CUES = re.compile(r"\b(no evidence of|negative for|denies|denied|no|without|ruled out|free of)\b", re.I)
POSS_CUES = re.compile(r"\b(possible|possibly|suspected|likely|probable|cannot be excluded|concern for|versus|vs\.?|questionable)\b", re.I)
FAM_CUES = re.compile(r"\b(mother|father|sister|brother|family history|maternal|paternal)\b", re.I)
HIST_CUES = re.compile(r"\b(history of|h/o|s/p|past history)\b", re.I)
ACTION_CUES = [("RESTARTED", r"restarted|resumed"), ("HELD", r"held|holding"), ("STOPPED", r"stopped|discontinued|d/c'?d"),
               ("CHANGED", r"increased|decreased|uptitrated|titrated|changed to"), ("PRESCRIBED", r"prescribed"),
               ("STARTED", r"started|initiated|begun|given|received"), ("DIAGNOSED", r"diagnosed|found to have|new diagnosis"),
               ("RESOLVED", r"resolved|resolution"), ("IMPROVED", r"improved|improving"), ("WORSENED", r"worsen|worse"),
               ("PERFORMED", r"underwent|performed|s/p")]
STRENGTH_RE = re.compile(r"(\d+(?:\.\d+)?\s?(?:mg|mcg|g|unit/mL|units/mL|mEq)(?![a-zA-Z/]))")
FREQ_RE = re.compile(r"\b(BID|TID|QID|DAILY|daily|once daily|twice daily|Q\s?\d+\s?H|q\s?\d+\s?h|at bedtime|QHS|qhs|QAM|QPM|PRN|prn|as needed|nightly|weekly)\b")
ROUTE_RE = re.compile(r"\b(PO|IV|IM|SC|SQ|SL|PR|INH|NG|TD|subcutaneous(?:ly)?|intravenous(?:ly)?|by mouth|oral(?:ly)?|inhaled|topical)\b")
TIME_RE = re.compile(r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(day|week|month|year)s?\s+(prior to admission|before admission|before presentation|ago|of)\b|"
                     r"\b(on HD\s?#?\s?\d+|hospital day\s+\d+|POD\s?#?\s?\d+|postoperative day\s+\d+|yesterday|today|this morning|overnight|"
                     r"on admission|at admission|upon admission|on discharge|at discharge|in ___|in \d{4})\b", re.I)

def rule_extract_chunk(ch):
    facts, note_text = [], NOTE_TEXT[ch["note_id"]]
    for (a, b, sent) in split_sentences(note_text, int(ch["start"]), int(ch["end"])):
        taken, found = [], []
        for alias, canon, pat in SYN_PATTERNS:
            for m in pat.finditer(sent):
                if any(not (m.end() <= s or m.start() >= e) for s, e in taken):
                    continue
                taken.append((m.start(), m.end())); found.append((m.start(), m.end(), canon, m.group(0)))
        found.sort()
        meds = [f for f in found if concept_type(f[2]) == "MEDICATION"]
        tm = TIME_RE.search(sent)
        sec = section_at(ch["note_id"], a)
        for (s, e, canon, surf) in found:
            etype = concept_type(canon) or "PROBLEM"
            pre = sent[:s]
            if etype != "MEDICATION" and meds and re.search(r"\b(for|given|due to|because of|secondary to)\b", pre[-30:], re.I):
                continue
            assertion, exp = "AFFIRMED", "PATIENT"
            if FAM_CUES.search(sent) or sec == "FAMILY":
                assertion, exp = "FAMILY_HISTORY", "FAMILY"
            elif re.search(r"\b(eval(uate)? for|r/o|rule out|assess for)\s*$", pre, re.I):
                assertion = "CONDITIONAL"
            elif NEG_CUES.search(pre) or re.search(r"\bruled out\b", sent[e:], re.I):
                assertion = "NEGATED"
            elif POSS_CUES.search(sent):
                assertion = "POSSIBLE"
            elif HIST_CUES.search(pre) or sec == "PMH":
                assertion = "HISTORICAL"
            scope = action_window(sent, s, e) if etype == "MEDICATION" else sent     # each drug's own clause
            action = next((act for act, pat in ACTION_CUES if re.search(r"\b(" + pat + r")", scope, re.I)), "OBSERVED")
            if etype in ("PROBLEM", "SYMPTOM", "FINDING") and action not in ("DIAGNOSED", "RESOLVED", "IMPROVED", "WORSENED"):
                action = "OBSERVED"
            attrs = {}
            if etype == "MEDICATION":
                tail = sent[s:]
                sm = STRENGTH_RE.search(tail[:50]); fm = FREQ_RE.search(tail); rm = ROUTE_RE.search(tail)
                attrs = {"strength": sm.group(1) if sm else None, "frequency": fm.group(1) if fm else None, "route": rm.group(1) if rm else None}
                if not sm and re.match(r"\s*(?:[A-Za-z]+\s){0,3}___", tail[len(surf):]):
                    attrs["strength"] = {"status": "REDACTED"}
                if re.search(r"dose (unknown|not known)", sent, re.I):
                    attrs["dose"] = {"status": "EXPLICIT_UNKNOWN"}
                if action in ("OBSERVED", "DIAGNOSED", "RESOLVED", "IMPROVED", "WORSENED", "PERFORMED"):
                    action = "CONTINUED"
            elif etype == "INVESTIGATION":
                action = "RESULTED"
                lm = re.match(r"\s*(?:was|of|at|:|=|-)?\s*([<>]?\d+(?:\.\d+)?)\s*(%|g/dL|mg/dL|mmol/L|K/uL|pg/mL)?", sent[e:e + 25])
                if lm:
                    attrs = {"value": lm.group(1), "unit": lm.group(2)}
            elif etype == "PROCEDURE":
                action = "PERFORMED"
            reason = None
            if action in ("STOPPED", "HELD"):
                rm2 = re.search(r"\b(?:due to|because of|secondary to|given)\s+([A-Za-z \-]+)", sent)
                reason = rm2.group(1).strip() if rm2 else None
            facts.append({"evidence": sent, "event_type": etype, "concept": surf, "assertion": assertion, "experiencer": exp, "action": action,
                          "time_expression": tm.group(0) if tm and assertion not in ("HISTORICAL", "FAMILY_HISTORY") else None,
                          "attributes": attrs, "reason": reason})
    return facts

# %% [markdown]
# ## 13. Extraction run (resumable, failures recorded) and internal validation
#
# Every chunk ends in one of: `ok` (valid JSON, possibly zero facts), `json_failed` (still malformed after one repair attempt) or `error` (an exception, recorded with its message). Nothing is skipped silently. Results are cached after every batch; with `retry_failed=True`, non-`ok` chunks are retried once immediately and again on every later run until they succeed (finished chunks come from the cache). Every fact is then validated (§8):
#
# * **Schema** (types, enums, aliases).
# * **Evidence span**: the model's quote must be found in the chunk (exact, case-insensitive, or whitespace-tolerant). If it is not found the fact is **quarantined**; it is never re-anchored to another sentence that merely mentions the same concept.
# * **Concept, assertion, action and experiencer against the quoted sentence** (`check_semantics`): the concept must appear in the evidence sentence; a fact marked NEGATED needs a negation cue in scope, and an affirmed fact must not have one ("denies taking warfarin" can never become an affirmed warfarin start); an affirmed problem must not be hedged in the source ("possible pneumonia"); family history needs a family cue; a medication STARTED/STOPPED/HELD/RESTARTED/CHANGED/PRESCRIBED needs that action's verb in the drug's own clause (plus the next clause if it names no other drug), and a CONTINUED drug whose clause says stopped/held is rejected. Failing any of these quarantines the fact. A stated stop/hold reason must appear in the evidence sentence, or it is dropped.
# * **Attribute values belong to their own mention** (`attribute_segment`). A dose, strength, frequency, route, indication or lab value is accepted only if it is written in *this* mention's segment of the sentence: from the start of its clause (never before the previous drug/test) up to the next drug/test. Mentions are found with the lexicon plus every other concept the model extracted from the same chunk, so drugs missing from the lexicon still act as boundaries. In "Lisinopril was stopped, and amlodipine 5 mg was started", 5 mg can only be amlodipine's; given to lisinopril it becomes EXTRACTION_FAILURE (`rejected_because: value_belongs_to_other_mention`), and the value is kept only for audit. Values not written anywhere: `value_not_in_source`. `___` → REDACTED. A stop/hold reason must be in the drug's own segment or clause.
# * **Time phrases must be grounded and attached** (`time_window`). The model's `time_expression` is kept only if it is written in the evidence sentence and lies in the fact's own clause, or in an adjacent clause that names no other clinical concept. Otherwise it is removed before normalisation (`time_expression_rejected` records the phrase and why) and §14 falls back to the section-based time, which is never more precise than the source supports.
#
# Quarantined facts (`QUARANTINE`) are saved with their reasons for human review (§24) and **never enter the event graph, the retrieval index or the summaries**. These checks are cue-based rules: they catch clear contradictions but are not a clinical NLP model, so they can miss subtle errors and can reject some correct facts; the quarantine rate is reported so this trade-off is visible.

# %%
def run_llm_extraction(chunk_df, llm=None, cache_path=None, build=None, max_new_tokens=None, desc="LLM extraction"):
    """Extract facts for every chunk with one model; results cached after every batch (resumable). Defaults = the main run."""
    llm = llm or get_llm(); bs = auto_batch_size(llm.model_id)
    build = build or build_messages
    max_new_tokens = max_new_tokens or CONFIG["extract_max_new_tokens"]
    cache = JsonlCache(cache_path or RESTRICTED_DIR / "13_extraction_cache" / f"extract_{sha(PROMPT_HASH + llm.model_id, 10)}.jsonl")
    todo = [r for r in chunk_df.to_dict("records")
            if r["chunk_id"] not in cache or (CONFIG["retry_failed"] and cache.get(r["chunk_id"], {}).get("status") != "ok")]
    log(f"extraction: {len(chunk_df) - len(todo)} chunks cached, {len(todo)} to run (batch size {bs}, model {llm.model_id}"
        + (f", adapter {llm.adapter_path}" if llm.adapter_path else "") + ")")
    step = max(bs * 4, 8)
    for i in tqdm(range(0, len(todo), step), desc=desc):
        part = todo[i:i + step]
        t0 = time.time()
        try:
            raw, parsed = llm_json_batch(llm, [build(c) for c in part], max_new_tokens, bs, CONFIG["json_retries"])
            dt = (time.time() - t0) / len(part)
            cache.put_many([(c["chunk_id"], {"status": "ok" if p is not None else "json_failed", "raw": r, "parsed": p, "sec": dt})
                            for c, r, p in zip(part, raw, parsed)])
        except Exception as e:
            log(f"batch error ({type(e).__name__}: {str(e)[:200]}); recorded for {len(part)} chunks")
            cache.put_many([(c["chunk_id"], {"status": "error", "raw": None, "parsed": None, "error": f"{type(e).__name__}: {str(e)[:300]}"}) for c in part])
            free_gpu()
    return cache

def facts_from_outputs(chunk_records, get_out, method):
    """Validate every raw fact of every chunk (§8, §13). Returns accepted facts, quarantined facts, per-chunk status rows and
    issue counts. Used by the main run, the model comparison (§28) and the fine-tuning evaluation (§29)."""
    facts, quarantined, statuses, issues = [], [], [], Counter()
    for c in chunk_records:
        o = get_out(c)
        n_ok = n_q = 0
        if o.get("status") == "ok":
            raws = [r for r in (o["parsed"].get("facts") or []) if isinstance(r, dict)]
            chunk_concepts = [str(r.get("concept") or "") for r in raws]
            for raw in raws:
                f, iss = validate_fact(raw, c, method, siblings=chunk_concepts)
                issues.update(iss)
                if f is None:
                    continue
                if f["quarantine"]:
                    quarantined.append(f); n_q += 1
                else:
                    facts.append(f); n_ok += 1
        statuses.append({"chunk_id": c["chunk_id"], "note_id": c["note_id"], "patient_id": c["patient_id"], "status": o.get("status"),
                         "error": o.get("error"), "n_facts": n_ok, "n_quarantined": n_q, "sec": o.get("sec")})
    return facts, quarantined, statuses, issues

def _extraction_step():
    chunk_records = CHUNKS.to_dict("records")
    if USE_LLM:
        cache = run_llm_extraction(CHUNKS)
        get_out = lambda c: cache.get(c["chunk_id"]) or {"status": "error", "parsed": None, "error": "missing from cache"}
        llm = get_llm()
        prompt_tokens = [llm.n_tokens(llm.render(build_messages(c))) for c in chunk_records[:400]]
        info = dict(llm.info, batch_size=auto_batch_size(llm.model_id), extract_max_new_tokens=CONFIG["extract_max_new_tokens"],
                    prompt_tokens_mean=round(float(np.mean(prompt_tokens)), 1) if prompt_tokens else None,
                    prompt_tokens_max=int(max(prompt_tokens)) if prompt_tokens else None, prompt_sha256=PROMPT_HASH)
    else:
        get_out = lambda c: {"status": "ok", "parsed": {"facts": rule_extract_chunk(c)}, "sec": 0.0}
        info = {"model_id": None, "extractor": "rule (debug)"}
    facts, quarantined, statuses, issues = facts_from_outputs(chunk_records, get_out, "llm" if USE_LLM else "rule")
    lab = lab_facts_for_notes(set(NOTES.note_id)) if CONFIG["labs_via_regex"] else []
    facts += lab
    for i, f in enumerate(facts):
        f["fact_id"] = f"F{i:06d}"
    for i, f in enumerate(quarantined):
        f["fact_id"] = f"Q{i:06d}"
    st = pd.DataFrame(statuses)
    return {"facts": facts, "quarantine": quarantined, "chunk_status": st, "extraction_info": info,
            "validation_issues": dict(issues.most_common(60)), "n_lab_facts": {"n": len(lab)}}

_x = run_step("13_extraction", {"data": DATA_FP, "extractor": CONFIG["extractor"], "model": choose_llm() if USE_LLM else None,
                                "prompt": PROMPT_HASH, "max_new": CONFIG["extract_max_new_tokens"], "labs": CONFIG["labs_via_regex"]},
              ["07_preprocess"], _extraction_step,
              retry_if=lambda o: USE_LLM and CONFIG["retry_failed"] and bool((o["chunk_status"].status != "ok").any()))
FACTS, CHUNK_STATUS, EXTRACTION_INFO = _x["facts"], _x["chunk_status"], _x["extraction_info"]
QUARANTINE = _x["quarantine"]          # failed a hard source check: kept for review, never enters events, graph or retrieval
assert not any(f["quarantine"] for f in FACTS) and all(f["span_start"] is not None for f in FACTS)
VALIDATION_ISSUES = _x["validation_issues"]
FACT_BY_ID = {f["fact_id"]: f for f in FACTS}

# ---- internal validation (no gold labels needed) ----
# accepted facts all have a verified span; quarantined facts are counted separately
note_status = CHUNK_STATUS.groupby("note_id").status.agg(lambda s: "ok" if (s == "ok").all() else ("failed" if (s != "ok").all() else "partial"))
NOTE_PROCESSING = pd.DataFrame({"note_id": NOTES.note_id, "note_type": NOTES.note_type, "patient_id": NOTES.patient_id})
NOTE_PROCESSING["llm_status"] = NOTE_PROCESSING.note_id.map(note_status).fillna("no extractable chunks")
NOTE_PROCESSING["facts"] = NOTE_PROCESSING.note_id.map(Counter(f["note_id"] for f in FACTS)).fillna(0).astype(int)
_exact = [f for f in FACTS if f["span_status"] == "EXACT" and f["span_start"] is not None]
assert all(f["patient_id"] == NOTE_PATIENT[f["note_id"]] for f in FACTS), "fact attached to the wrong patient"
span_mismatch = sum(1 for f in _exact if f["extraction_method"] != "regex_lab" and NOTE_TEXT[f["note_id"]][f["span_start"]:f["span_end"]] != (f["evidence"] or "").strip().strip('"'))
meds = [f for f in FACTS if f["event_type"] == "MEDICATION"]
VALIDATION = {
    "chunks": len(CHUNK_STATUS), "chunk_status": CHUNK_STATUS.status.value_counts().to_dict(),
    "notes_by_llm_status": NOTE_PROCESSING.llm_status.value_counts().to_dict(),
    "failed_or_partial_note_ids": NOTE_PROCESSING[NOTE_PROCESSING.llm_status.isin(["failed", "partial"])].note_id.tolist(),
    "facts_total": len(FACTS), "facts_by_method": dict(Counter(f["extraction_method"] for f in FACTS)),
    "facts_by_type": dict(Counter(f["event_type"] for f in FACTS)), "facts_by_assertion": dict(Counter(f["assertion"] for f in FACTS)),
    "span_status": dict(Counter(f["span_status"] for f in FACTS)), "exact_span_text_mismatches": span_mismatch,
    "medication_facts": len(meds),
    "medication_slot_status": {s: dict(Counter(f["attributes"].get(s, {}).get("status", "NOT_DOCUMENTED") for f in meds)) for s in ATTR_SLOTS_MED},
    "values_rejected_not_in_source": sum(1 for f in FACTS for a in f["attributes"].values() if a.get("rejected_because") == "value_not_in_source"),
    "values_rejected_belong_to_other_mention": sum(1 for f in FACTS for a in f["attributes"].values() if a.get("rejected_because") == "value_belongs_to_other_mention"),
    "time_phrases_kept": sum(1 for f in FACTS if f.get("time_expression")),
    "time_phrases_removed": dict(Counter(f["time_expression_rejected"]["why"] for f in FACTS if f.get("time_expression_rejected"))),
    "facts_quarantined": len(QUARANTINE),
    "quarantine_reasons": dict(Counter(r.split("_source_says")[0] for f in QUARANTINE for r in f["quarantine"]).most_common()),
    "quarantine_rate_llm_facts": round(len(QUARANTINE) / max(1, len(QUARANTINE) + sum(f["extraction_method"] != "regex_lab" for f in FACTS)), 3),
    "validation_issue_counts": VALIDATION_ISSUES,
    "sec_per_chunk_mean": round(float(CHUNK_STATUS.sec.dropna().mean()), 2) if CHUNK_STATUS.sec.notna().any() else None,
}
assert span_mismatch == 0, "an EXACT span does not reproduce its evidence text"
(RESULTS_DIR / "extraction_validation.json").write_text(json.dumps(VALIDATION, indent=1, default=str))
print(json.dumps({k: v for k, v in VALIDATION.items() if k != "failed_or_partial_note_ids"}, indent=1, default=str))
if VALIDATION["failed_or_partial_note_ids"]:
    print(f"WARNING: {len(VALIDATION['failed_or_partial_note_ids'])} notes had failed chunks (listed in results/extraction_validation.json); "
          f"they were retried once and will be retried again on the next run while retry_failed=True.")

# %% [markdown]
# ## 14. Temporal normalisation (LLM-quoted phrase + deterministic rules; uncertainty is kept, never filled in)
#
# The model only *quotes* the time phrase; deterministic rules turn it into a time interval `[time_lb, time_ub]` (either end may be unknown), a precision and a **basis** that says how the time was obtained. MIMIC-IV-Note has no admission dates and redacts most dates in the text, so most times can only be bounded.
#
# **Anchors used, and the assumptions behind them.**
# * Note timestamps: radiology `charttime` = exam time; discharge-summary `charttime` = the discharge date. Assumption: a discharge summary is not charted before its admission began.
# * Admission start is unknown. It is **not** taken from the encounter's earliest note: an ED radiograph can carry the `hadm_id` yet precede the formal admission, so that anchor would not give a valid bound. The only bounds used are: the admission began after the patient's previous discharge (non-overlapping admissions) and no later than this discharge.
# * Relative phrases in weeks/months/years are approximate ("2 months" ≈ 60 days); half a unit of slack is added so bounds stay valid.
#
# | Phrase or situation | Precision | Basis | Interval |
# |---|---|---|---|
# | explicit date / month-year / "in 2150" | DAY / MONTH / YEAR | EXPLICIT_DATE | the stated date or period |
# | radiology finding/impression without a phrase | DAY | NOTE_TIMESTAMP | exam date (observed on this exam) |
# | discharge medication list, "on/at discharge" | DAY | NOTE_TIMESTAMP | discharge date |
# | "N days ago" in a radiology report | DAY | COMPUTED_FROM_TIMESTAMP | exam − N |
# | "N weeks/months/years ago" in a radiology report | APPROXIMATE | COMPUTED_FROM_TIMESTAMP | exam − N ± half a unit |
# | "N days prior to admission", "N days of …", HPI/CC "… ago" | BOUNDED | CONSERVATIVE_BOUND | [previous discharge − N, this discharge − N] (slack for weeks+) |
# | "hospital day N", "POD N", "on admission"; hospital course, exam, labs, procedures without a phrase | ENCOUNTER | ENCOUNTER_INTERVAL | [previous discharge, this discharge] |
# | discharge diagnoses, medications on admission, allergies, chief complaint, condition; radiology indication | BOUNDED | DOCUMENTED_AS_PRESENT | [unknown, note date]: present by then, onset unknown |
# | past/family/social history, HPI without a phrase, redacted phrases ("in ___"), anything else | UNKNOWN | UNKNOWN | no dates (abstain) |
#
# History mentioned inside a radiology report or a hospital course gets no date from the note: HISTORICAL and FAMILY_HISTORY facts are UNKNOWN unless their own phrase gives a date.
#
# **Only grounded, attached phrases are normalised.** The model's phrase reaches this step only if §13 found it in the evidence sentence within the fact's attachment window; an invented phrase ("2 months ago" when the note says nothing of the kind) or a phrase belonging to another event in the sentence was already removed. When the model quoted no phrase, a phrase is taken from the note only from the same attachment window, never from elsewhere in the sentence.

# %%
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "a": 1, "an": 1}
UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}
UNIT_SLACK = {"day": 0, "week": 4, "month": 15, "year": 183}
DATE_ANY_RE = re.compile(r"(\d{4}-\d{2}-\d{2})|(\d{1,2}/\d{1,2}/\d{4})|((?:%s)\s+\d{1,2},\s*\d{4})" % "|".join(MONTHS))
IN_HOSPITAL_SECTIONS = {"COURSE", "EXAM", "LABS", "PROCEDURES"}
PRESENT_BY_SECTIONS = {"DIAGNOSES", "MEDS_ADMISSION", "ALLERGIES", "CC", "CONDITION", "INDICATION"}
RR_OBSERVED_SECTIONS = {"FINDINGS", "IMPRESSION", "RAD_EXAM", "BODY", "HEADER"}

def _d(s):
    try:
        return date.fromisoformat(str(s)[:10]) if s else None
    except Exception:
        return None

def parse_any_date(s):
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%B %d, %Y", "%B %d %Y"):
        try:
            return datetime.strptime(s.strip(), fmt).date()
        except Exception:
            pass
    return None

PREV_DISCHARGE = {}
for pid, g in ENCOUNTERS[ENCOUNTERS.n_discharge > 0].sort_values("discharge_time").groupby("patient_id"):
    prev = None
    for r in g.itertuples():
        PREV_DISCHARGE[r.encounter_id] = prev; prev = str(r.discharge_time)[:10]

def _t(lb, ub, precision, basis, anchor):
    return {"lb": lb, "ub": ub, "precision": precision, "basis": basis, "anchor": anchor}

UNKNOWN_TIME = _t(None, None, "UNKNOWN", "UNKNOWN", None)

def parse_time_expression(expr, section, note_type, doc, prev_discharge):
    """expr: quoted phrase; doc: the note's date (exam date / discharge date); prev_discharge: the patient's previous discharge
    date or None. Returns a time dict, or None when the phrase is not understood."""
    if not expr:
        return None
    e = expr.strip()
    if "___" in e:
        return _t(None, None, "UNKNOWN", "UNKNOWN", "redacted")
    m = DATE_ANY_RE.search(e)
    if m and parse_any_date(m.group(0)):
        d = parse_any_date(m.group(0)); return _t(d, d, "DAY", "EXPLICIT_DATE", "stated date")
    m = re.search(r"\b(%s)\s+(\d{4})\b" % "|".join(MONTHS), e)
    if m:
        y, mo = int(m.group(2)), MONTHS.index(m.group(1)) + 1
        return _t(date(y, mo, 1), date(y + (mo == 12), mo % 12 + 1, 1) - timedelta(days=1), "MONTH", "EXPLICIT_DATE", "stated month")
    m = re.search(r"\bin\s+(\d{4})\b", e)
    if m:
        y = int(m.group(1)); return _t(date(y, 1, 1), date(y, 12, 31), "YEAR", "EXPLICIT_DATE", "stated year")
    if note_type == "DS" and re.search(r"hospital day|HD\s?#?\s?\d|POD\s?#?\s?\d|postoperative day|on admission|at admission|upon admission", e, re.I):
        return _t(prev_discharge, doc, "ENCOUNTER", "ENCOUNTER_INTERVAL", "during this admission (start date unavailable)")
    if re.search(r"\b(on|at) discharge\b", e, re.I) and note_type == "DS":
        return _t(doc, doc, "DAY", "NOTE_TIMESTAMP", "discharge date")
    m = re.search(r"\b(\d+|%s)\s+(day|week|month|year)s?\s*(prior to admission|before admission|before presentation|ago|of)?" % "|".join(WORDNUM), e, re.I)
    rel_word = re.search(r"\b(yesterday|today|this morning|overnight)\b", e, re.I)
    if not (m or rel_word) or doc is None:
        return None
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else WORDNUM[m.group(1).lower()]
        unit = m.group(2).lower(); days = n * UNIT_DAYS[unit]; slack = UNIT_SLACK[unit]; kind = (m.group(3) or "").lower()
    else:
        days = 1 if rel_word.group(1).lower() == "yesterday" else 0; slack = 0; kind = "ago"
    if note_type == "RR":
        c = doc - timedelta(days=days)
        if slack == 0:
            return _t(c, c, "DAY", "COMPUTED_FROM_TIMESTAMP", "relative to exam time")
        return _t(c - timedelta(days=slack), c + timedelta(days=slack), "APPROXIMATE", "COMPUTED_FROM_TIMESTAMP", "relative to exam time (approximate)")
    if "admission" in kind or "presentation" in kind or (section in ("HPI", "CC") and kind in ("ago", "of", "")):
        lb = _d(prev_discharge) - timedelta(days=days + slack) if prev_discharge else None
        return _t(lb, doc - timedelta(days=max(0, days - slack)), "BOUNDED", "CONSERVATIVE_BOUND",
                  "admission start unknown: between previous discharge and this discharge")
    if kind == "ago":
        return _t(None, doc - timedelta(days=max(0, days - slack)), "BOUNDED", "CONSERVATIVE_BOUND", "relative to note date (writing time uncertain)")
    return None

def normalize_fact_time(f):
    doc = _d(f["document_time"]); enc = f["encounter_id"]
    prev = _d(PREV_DISCHARGE.get(enc)) if f["note_type"] == "DS" else None
    historical = f["assertion"] in ("HISTORICAL", "FAMILY_HISTORY")
    expr = f.get("time_expression")
    if (not expr and f.get("span_start") is not None and f["extraction_method"] != "regex_lab" and not historical):
        # fallback: a time phrase the model did not quote, taken ONLY from the fact's own attachment window (never the whole sentence)
        sent = sentence_around(NOTE_TEXT[f["note_id"]], f["span_start"], f["span_end"])
        cpos, cend = find_concept(sent, f["concept"], f["normalized_concept"])
        m = None
        if cpos >= 0:
            wa, wb = time_window(sent, cpos, cend, canonical=f["normalized_concept"])
            m = TIME_RE.search(sent[wa:wb])
        expr = m.group(0) if m else None
    r = parse_time_expression(expr, f["section"], f["note_type"], doc, prev.isoformat() if prev else None) if expr else None
    if r is not None and historical and r["basis"] not in ("EXPLICIT_DATE",) and r["precision"] != "BOUNDED":
        r = None                                   # history only takes a stated date or a bound, never an encounter/note date
    if r is None:
        sec, nt = f["section"], f["note_type"]
        if historical:
            r = UNKNOWN_TIME
        elif nt == "RR" and sec in RR_OBSERVED_SECTIONS:
            r = _t(doc, doc, "DAY", "NOTE_TIMESTAMP", "observed on this exam")
        elif nt == "RR":
            r = _t(None, doc, "BOUNDED", "DOCUMENTED_AS_PRESENT", "documented at exam time; onset unknown")
        elif sec in ("MEDS_DISCHARGE", "INSTRUCTIONS"):
            r = _t(doc, doc, "DAY", "NOTE_TIMESTAMP", "discharge date")
        elif sec in IN_HOSPITAL_SECTIONS:
            r = _t(prev, doc, "ENCOUNTER", "ENCOUNTER_INTERVAL", "during this admission (start date unavailable)")
        elif sec in PRESENT_BY_SECTIONS:
            r = _t(None, doc, "BOUNDED", "DOCUMENTED_AS_PRESENT", "present by this admission; onset unknown")
        else:
            r = UNKNOWN_TIME
    lb, ub = _d(r["lb"]) if isinstance(r["lb"], str) else r["lb"], _d(r["ub"]) if isinstance(r["ub"], str) else r["ub"]
    iso = lambda x: x.isoformat() if x else None
    exact = r["precision"] == "DAY"
    return {"event_start": iso(lb) if exact or r["precision"] in ("MONTH", "YEAR", "APPROXIMATE") else None,
            "event_end": iso(ub) if r["precision"] != "UNKNOWN" else None,
            "time_precision": r["precision"], "time_basis": r["basis"], "time_anchor": r["anchor"],
            "time_lb": iso(lb), "time_ub": iso(ub), "time_expression_used": expr}

def _nn(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x

TIME_COLS = ["fact_id", "event_start", "event_end", "time_precision", "time_basis", "time_anchor", "time_lb", "time_ub", "time_expression_used"]
def _temporal_step():
    rows = [{"fact_id": f["fact_id"], **normalize_fact_time(f)} for f in FACTS]
    return {"times": pd.DataFrame(rows, columns=TIME_COLS)}

TIMES = run_step("14_temporal", {"rules": "mimic-v3"}, ["13_extraction"], _temporal_step)["times"]
for r in TIMES.to_dict("records"):
    FACT_BY_ID[r["fact_id"]].update({k: _nn(v) for k, v in r.items() if k != "fact_id"})
_bad = [f for f in FACTS if f.get("time_precision") == "UNKNOWN" and (f.get("time_lb") or f.get("time_ub"))]
assert not _bad, "an UNKNOWN time was given a date"
assert not [f for f in FACTS if f["assertion"] in ("HISTORICAL", "FAMILY_HISTORY") and f.get("time_basis") in ("NOTE_TIMESTAMP", "ENCOUNTER_INTERVAL")], \
    "history dated from the note"
assert not [f for f in FACTS if f.get("time_lb") and f.get("time_ub") and f["time_lb"] > f["time_ub"]], "inverted time bounds"
_after = sum(1 for f in FACTS if f.get("time_lb") and f["time_lb"] > str(f["available_at"])[:10])
TEMPORAL_STATS = {"precision": TIMES.time_precision.value_counts().to_dict(), "basis": TIMES.time_basis.value_counts().to_dict(),
                  "facts_dated_after_their_note_was_available": _after}
_ = (RESULTS_DIR / "temporal_stats.json").write_text(json.dumps(TEMPORAL_STATS, indent=1))
print(json.dumps(TEMPORAL_STATS, indent=1))

# %% [markdown]
# ## 15. Events, episodes and the temporal patient graph (with as-of-time views)
#
# **Mentions are immutable.** `FACTS` (accepted mentions) is never modified after §14. Everything below is a *view* built from a set of mentions by `build_view(mentions)`.
#
# **Events are encounter-scoped.** Mentions merge into one event only if they share the patient, **the encounter** (one admission, or one note for encounters without a `hadm_id`), normalised concept, type, action, assertion and time key (lab results also key on the value). Repeats inside one admission (the HPI and the hospital course describing the same cough, a copied history line in a second note of the same stay) are one event. The same concept documented at a **different** encounter is always a separate event, even when both are undated: a cough reported in 2021 and again in 2024 stays two events, so recurrences, new episodes and treatment changes are not hidden. Possible continuity is recorded as a `REDOCUMENTED_LATER` relationship (HEURISTIC), never as a merge. An event's ID comes from its earliest-available mention (`E<fact number>`), so the same event keeps the same ID in every view. Attribute values that disagree across an event's mentions become CONFLICTING, with all values kept.
#
# **As-of views prevent future leakage.** The global view below (`EVENTS`) merges all documentation, including mentions written years later; it is used only for whole-record displays with no cutoff. Any time-restricted use (encounter-specific search, summaries "as of" an admission) builds a fresh view from **only the mentions available before the cutoff** (`view_as_of`, §16), so attributes, conflicts, source counts, episodes and relationships can never include later documents. Filtering events by their first-available date would not be enough, because a merged event can carry later mentions.
#
# **Episodes.** Only dated events are grouped: same patient + normalised concept (affirmed or historical, patient's own), split when consecutive dated events are more than 365 days apart. Undated events get no episode (undetermined). This is a heuristic grouping, not documented continuity.
#
# **Relationships are labelled by how they were established (`basis`).**
#
# | Edge | Basis | Meaning |
# |---|---|---|
# | `TREATS`, `STOPPED_DUE_TO` | **DOCUMENTED** | the medication mention states the indication/stop reason, and the target problem is documented in the same note |
# | `TREATS`, `STOPPED_DUE_TO` | **DOCUMENTED_RELATION_INFERRED_TARGET** | the relation is stated, but the problem event it points to was chosen as the latest matching problem available at that time (never a later one) |
# | `BEFORE` | **TEMPORAL_DERIVED** | the time bounds prove the order (`AFTER` = BEFORE read backwards) |
# | `OVERLAPS` | **TEMPORAL_DERIVED** | both events lie in the same admission interval (their known intervals overlap; actual overlap is not established) |
# | `SAME_EPISODE` | **HEURISTIC** | dated events of the same concept within the gap threshold; continuity is not documented |
# | `REDOCUMENTED_LATER` | **HEURISTIC** | the same concept is documented again at a later encounter (a separate event); whether it is the same ongoing problem, a recurrence or a new episode is not determined |
#
# Only DOCUMENTED edges are presented as clinical facts; the others are used for ordering and as retrieval hints. No causal edge is inferred from time order. Structural edges (`HAS_ENCOUNTER`, `DOCUMENTED_IN`, `SUPPORTED_BY` with character spans, `OCCURRED_DURING`) are added in the NetworkX graph.

# %%
def time_key(f):
    p = f.get("time_precision", "UNKNOWN")
    if p in ("DAY", "MONTH", "YEAR", "APPROXIMATE"):
        return f"{p}:{f.get('time_lb')}:{f.get('time_ub')}"
    if p == "ENCOUNTER":
        return f"ENC:{f['encounter_id']}"
    if p == "BOUNDED":
        return f"B:{f.get('time_lb')}:{f.get('time_ub')}"
    return "UNK"

TIME_FIELDS = ("event_start", "event_end", "time_precision", "time_basis", "time_anchor", "time_lb", "time_ub")

def consolidate(facts):
    """Pure function: mentions -> events. Does not modify the mentions."""
    groups = {}
    for f in facts:
        # Identity is encounter-scoped: mentions merge only within ONE encounter (an admission, or a single outpatient note).
        # The same concept documented at a later encounter is a separate event, linked by REDOCUMENTED_LATER (§ below).
        if f["assertion"] == "HISTORICAL" and f.get("time_precision") == "UNKNOWN":
            key = (f["patient_id"], f["encounter_id"], f["normalized_concept"], f["event_type"], "HISTORY")
        else:
            key = (f["patient_id"], f["encounter_id"], f["normalized_concept"], f["event_type"], f["action"], f["assertion"], time_key(f))
            if f["event_type"] == "INVESTIGATION":
                key = key + (norm_value("value", f["attributes"].get("value", {}).get("value")),)
        groups.setdefault(key, []).append(f)
    events = []
    for key, ms in groups.items():
        ms = sorted(ms, key=lambda x: (str(x["available_at"]), x["fact_id"]))
        f0 = ms[0]; pid = f0["patient_id"]; num = int(f0["fact_id"][1:])
        attrs, conflicts = {}, []
        for s in sorted(set().union(*[set(m["attributes"]) for m in ms])):
            vals = [m["attributes"][s] for m in ms if s in m["attributes"]]
            docv = sorted({str(v["value"]) for v in vals if v["status"] == "DOCUMENTED" and v["value"] is not None})
            if len({norm_value(s, v) for v in docv}) > 1:
                attrs[s] = {"value": " | ".join(docv), "status": "CONFLICTING", "values": docv}; conflicts.append(s)
            elif docv:
                attrs[s] = {"value": docv[0], "status": "DOCUMENTED"}
            else:
                sts = [v["status"] for v in vals]
                st = next((x for x in ("EXPLICIT_UNKNOWN", "REDACTED", "AMBIGUOUS", "EXTRACTION_FAILURE") if x in sts), "NOT_DOCUMENTED")
                attrs[s] = {"value": None, "status": st}
        dated = [m for m in ms if m.get("time_precision") != "UNKNOWN"]
        t = dated[0] if dated else f0
        events.append({"ev_id": f"{pid}:E{num}", "short_id": f"E{num}", "patient_id": pid,
                       "event_type": f0["event_type"], "concept": f0["concept"], "normalized_concept": f0["normalized_concept"],
                       "assertion": f0["assertion"], "experiencer": f0["experiencer"], "action": f0["action"],
                       **{k: t.get(k) for k in TIME_FIELDS},
                       "attributes": attrs, "conflicting_attributes": conflicts,
                       "missing_attributes": [s for s, v in attrs.items() if v["status"] in MISSING_LIKE and s not in ("duration", "unit")],
                       "flags": sorted({x for m in ms for x in (m.get("flags") or [])}),
                       "reason": next((m.get("normalized_reason") for m in ms if m.get("normalized_reason")), None),
                       "mention_ids": [m["fact_id"] for m in ms], "note_ids": list(dict.fromkeys(m["note_id"] for m in ms)),
                       "encounter_ids": list(dict.fromkeys(m["encounter_id"] for m in ms)),
                       "spans": [[m["note_id"], m["span_start"], m["span_end"]] for m in ms],
                       "evidence": f0.get("evidence") or "", "first_note_id": f0["note_id"],
                       "available_at": f0["available_at"], "complete_at": max(str(m["available_at"]) for m in ms),
                       "sections": sorted({m["section"] for m in ms}), "methods": sorted({m["extraction_method"] for m in ms}),
                       "review_flags": sorted({x for m in ms for x in m.get("review_flags", [])})})
    return events

def proven_before(a, b):
    """True only when the bounds prove a happened before b."""
    return bool(a.get("time_ub") and b.get("time_lb") and a["time_ub"] <= b["time_lb"] and not
                (a["time_precision"] == b["time_precision"] == "DAY" and a["time_ub"] == b["time_lb"]))

def sort_date(e):
    return e.get("event_start") or e.get("time_ub") or e.get("time_lb") or ""

def _edge(src, dst, typ, basis, note_id):
    return {"src": src, "dst": dst, "type": typ, "basis": basis, "note_id": note_id}

def build_graph(events):
    """Edges between events of one view. Sets episode_id on the (freshly built) events."""
    edges, by_pat = [], {}
    for e in events:
        by_pat.setdefault(e["patient_id"], []).append(e)
    for pid, evs in by_pat.items():
        own = [e for e in evs if e["assertion"] in ("AFFIRMED", "HISTORICAL") and e["experiencer"] == "PATIENT" and e["event_type"] != "INVESTIGATION"]
        by_c = {}
        for e in own:
            by_c.setdefault(e["normalized_concept"], []).append(e)
        for c, es in by_c.items():
            # (1) Possible continuity across encounters is a relationship, never a merge: consecutive events of the same concept
            #     (in documentation order) that belong to different encounters are linked REDOCUMENTED_LATER (HEURISTIC).
            docs = sorted(es, key=lambda x: (str(x["available_at"]), x["ev_id"]))
            for prev, cur in zip(docs, docs[1:]):
                if set(prev["encounter_ids"]).isdisjoint(cur["encounter_ids"]):
                    edges.append(_edge(prev["ev_id"], cur["ev_id"], "REDOCUMENTED_LATER", "HEURISTIC", cur["first_note_id"]))
            # (2) Episodes only between DATED events within the gap threshold; undated events get no episode (undetermined).
            dated = sorted([x for x in es if sort_date(x)], key=lambda x: (sort_date(x), x["ev_id"]))
            ep, last = 0, None
            for e in dated:
                if last is not None:
                    gap = (_d(sort_date(e)) - _d(sort_date(last))).days
                    if gap > CONFIG["episode_gap_days"] and not (e["event_type"] == "MEDICATION" and e["action"] == "RESTARTED"):
                        ep += 1
                e["episode_id"] = f"{pid}:{c}:ep{ep}"
                if last is not None and last.get("episode_id") == e["episode_id"]:
                    edges.append(_edge(last["ev_id"], e["ev_id"], "SAME_EPISODE", "HEURISTIC", e["first_note_id"]))
                    if proven_before(last, e):
                        edges.append(_edge(last["ev_id"], e["ev_id"], "BEFORE", "TEMPORAL_DERIVED", e["first_note_id"]))
                    elif last["time_precision"] == e["time_precision"] == "ENCOUNTER" and set(last["encounter_ids"]) & set(e["encounter_ids"]):
                        edges.append(_edge(last["ev_id"], e["ev_id"], "OVERLAPS", "TEMPORAL_DERIVED", e["first_note_id"]))
                last = e
        problems = [e for e in own if e["event_type"] in ("PROBLEM", "OUTCOME", "SYMPTOM", "FINDING")]
        for e in evs:
            if e["event_type"] != "MEDICATION":
                continue
            targets = []
            ind = e["attributes"].get("indication", {})
            if ind.get("status") == "DOCUMENTED" and ind.get("value"):
                targets.append(("TREATS", normalize_concept(ind["value"])))
            if e["action"] in ("STOPPED", "HELD") and e.get("reason"):
                targets.append(("STOPPED_DUE_TO", e["reason"]))
            for typ, concept in targets:
                cands = [p for p in problems if p["normalized_concept"] == concept]
                same_note = [p for p in cands if e["first_note_id"] in p["note_ids"]]
                if same_note:
                    edges.append(_edge(e["ev_id"], same_note[0]["ev_id"], typ, "DOCUMENTED", e["first_note_id"]))
                    continue
                earlier = [p for p in cands if str(p["available_at"]) <= str(e["available_at"])]   # never point to later documentation
                if earlier:
                    tgt = max(earlier, key=lambda p: (str(p["available_at"]), p["ev_id"]))
                    edges.append(_edge(e["ev_id"], tgt["ev_id"], typ, "DOCUMENTED_RELATION_INFERRED_TARGET", e["first_note_id"]))
    for e in events:
        e.setdefault("episode_id", None)
    return edges

EDGE_COLS = ["src", "dst", "type", "basis", "note_id"]
def build_view(mentions):
    """mentions -> (events, edges DataFrame). Used for the global view and for every as-of view."""
    evs = consolidate(mentions)
    return evs, pd.DataFrame(build_graph(evs), columns=EDGE_COLS)

def build_nx(events, edges):
    if nx is None:
        return None
    G = nx.MultiDiGraph()
    for r in ENCOUNTERS.itertuples():
        G.add_node(r.patient_id, kind="patient"); G.add_node(r.encounter_id, kind="encounter")
        G.add_edge(r.patient_id, r.encounter_id, type="HAS_ENCOUNTER")
    for r in NOTES.itertuples():
        G.add_node(r.note_id, kind="note", note_type=r.note_type); G.add_edge(r.note_id, r.encounter_id, type="DOCUMENTED_IN")
    for e in events:
        G.add_node(e["ev_id"], kind="event", event_type=e["event_type"], concept=e["normalized_concept"])
        for (nid, a, b) in e["spans"]:
            G.add_edge(e["ev_id"], nid, type="SUPPORTED_BY", span=(a, b))
        if e["time_precision"] == "ENCOUNTER":
            for enc in e["encounter_ids"]:
                G.add_edge(e["ev_id"], enc, type="OCCURRED_DURING")
    for x in edges:
        G.add_edge(x["src"], x["dst"], type=x["type"], basis=x["basis"], note_id=x["note_id"])
    return G

def _graph_step():
    evs, edges = build_view(FACTS)
    return {"events": evs, "edges": edges}

_g = run_step("15_events_graph", {"gap": CONFIG["episode_gap_days"], "v": 3}, ["14_temporal"], _graph_step)
EVENTS, EDGES = _g["events"], _g["edges"]
EV_BY_ID = {e["ev_id"]: e for e in EVENTS}
assert len(EV_BY_ID) == len(EVENTS), "event ids are not unique"
GRAPH = build_nx(EVENTS, EDGES.to_dict("records"))
GRAPH_CHECKS = {"events": len(EVENTS), "edges_by_type": EDGES.type.value_counts().to_dict(),
                "edges_by_type_and_basis": {f"{t}/{b}": int(n) for (t, b), n in EDGES.groupby(["type", "basis"]).size().items()},
                "graph_nodes": GRAPH.number_of_nodes() if GRAPH is not None else None, "graph_edges": GRAPH.number_of_edges() if GRAPH is not None else None,
                "events_merging_mentions_from_different_notes": sum(1 for e in EVENTS if len(e["note_ids"]) > 1),
                "events_spanning_more_than_one_encounter": sum(1 for e in EVENTS if len(e["encounter_ids"]) > 1),
                "before_cycles": 0, "events_after_note_available": sum(1 for e in EVENTS if e.get("time_lb") and e["time_lb"] > str(e["available_at"])[:10]),
                "stop_without_recorded_start": 0, "edges_crossing_patients": int(sum(EV_BY_ID[r.src]["patient_id"] != EV_BY_ID[r.dst]["patient_id"] for r in EDGES.itertuples())),
                "relation_edges_pointing_to_later_documentation": int(sum(str(EV_BY_ID[r.dst]["available_at"]) > str(EV_BY_ID[r.src]["available_at"])
                                                                          for r in EDGES.itertuples() if r.type in ("TREATS", "STOPPED_DUE_TO") and r.basis != "DOCUMENTED"))}
if nx is not None:
    B = nx.DiGraph([(r.src, r.dst) for r in EDGES.itertuples() if r.type == "BEFORE"])
    GRAPH_CHECKS["before_cycles"] = sum(1 for _ in nx.simple_cycles(B))
started = {(e["patient_id"], e["normalized_concept"]) for e in EVENTS if e["action"] in ("STARTED", "PRESCRIBED", "CONTINUED", "RESTARTED")}
GRAPH_CHECKS["stop_without_recorded_start"] = sum(1 for e in EVENTS if e["action"] in ("STOPPED", "HELD") and (e["patient_id"], e["normalized_concept"]) not in started)
assert GRAPH_CHECKS["edges_crossing_patients"] == 0 and GRAPH_CHECKS["before_cycles"] == 0
assert GRAPH_CHECKS["relation_edges_pointing_to_later_documentation"] == 0
assert GRAPH_CHECKS["events_spanning_more_than_one_encounter"] == 0, "an event merged mentions from different encounters"
_ = (RESULTS_DIR / "graph_checks.json").write_text(json.dumps(GRAPH_CHECKS, indent=1))
print(json.dumps(GRAPH_CHECKS, indent=1))

# %% [markdown]
# ## 16. Searchable event store and hybrid retrieval
#
# **Data structures.**
# * `EVENT_STORE` — one row per event of the global view (pandas, persisted as Parquet) with flat filter columns: patient, encounters, type, normalised concept, action, assertion, time precision and basis, `time_lb`/`time_ub`, missing and conflicting attributes, flags, `available_at` (first mention) and `complete_at` (last mention).
# * `EventView` — the events of one view with an inverted concept index `(patient, concept) → event ids`, adjacency lists (with edge basis) and cached event texts. `GLOBAL_VIEW` covers all documentation; `view_as_of(pid, cutoff)` rebuilds one patient's events from only the mentions available before the cutoff (cached per patient and cutoff).
# * Dense vectors — one BGE embedding per distinct event text, cached by text hash (exact inner product). As-of events whose text differs from the global view are encoded on demand.
# * BM25 — built per query over the selected patient's candidate events (a few hundred), so it always reflects the view and filters.
#
# **Retrieval pipeline.**
# 1. **Patient restriction and as-of view.** Only the queried patient's events are candidates. With a cutoff (explicit, or the encounter's earliest note time for `encounter:` queries), retrieval runs over `view_as_of(pid, cutoff)`. Every result is asserted to belong to the patient and, for a cutoff, to be built only from mentions available before it (`event_is_before`, checked mention by mention).
# 2. **Metadata filters** parsed from the query (each value is one token or a quoted phrase): `type:`, `concept:`, `encounter:`, `after:`/`before:` (date bounds; events whose bounds cannot satisfy the range are excluded), `status:` (action), `assertion:`, `missing:<slot>`, `conflict:<slot|any>`, `related:<event id>`, `note:<note id>`, `flag:abnormal`.
# 3. **BM25** (k1 = 1.2, b = 0.75) and **dense** (`BAAI/bge-base-en-v1.5`, CLS pooling, normalised, query instruction prefix) rankings, each to depth 30.
# 4. **Temporal relevance**: a third ranking by recency of the upper time bound (undated events are left out of this list, so they are neither rewarded nor penalised).
# 5. **Weighted Reciprocal Rank Fusion**: score = Σ wᵣ / (60 + rank); weights 1 (BM25), 1 (dense), 0.3 (recency). The 0.3 recency weight is an unvalidated default.
# 6. **Cross-encoder reranking** (`BAAI/bge-reranker-base`) of the top 40.
# 7. **Graph expansion**: one hop from the top 5 along SAME_EPISODE / REDOCUMENTED_LATER / TREATS / STOPPED_DUE_TO edges of the same view, at most 10 extra events at half the parent's score. This is a recall hint; heuristic edges are not presented as facts.
# 8. **Evidence selection** for generation is in §18.
#
# If the embedding or reranker model cannot be loaded, retrieval reports which stage is missing and continues with the remaining stages; it never substitutes a different method silently.

# %%
EVENT_STORE = pd.DataFrame([{
    "ev_id": e["ev_id"], "short_id": e["short_id"], "patient_id": e["patient_id"], "encounter_ids": "|".join(e["encounter_ids"]),
    "event_type": e["event_type"], "concept": e["normalized_concept"], "action": e["action"], "assertion": e["assertion"],
    "experiencer": e["experiencer"], "time_precision": e["time_precision"], "time_basis": e["time_basis"], "event_start": e["event_start"],
    "event_end": e["event_end"], "time_lb": e["time_lb"], "time_ub": e["time_ub"], "missing": "|".join(e["missing_attributes"]),
    "conflict": "|".join(e["conflicting_attributes"]), "flags": "|".join(e["flags"]), "n_sources": len(e["note_ids"]),
    "available_at": e["available_at"], "complete_at": e["complete_at"], "episode_id": e["episode_id"], "methods": "|".join(e["methods"])}
    for e in EVENTS])
EVENT_STORE.to_parquet(RESTRICTED_DIR / "event_store.parquet", index=False) if _version("pyarrow") else EVENT_STORE.to_pickle(RESTRICTED_DIR / "event_store.pkl")

FACTS_BY_PATIENT = {}
for _f in FACTS:
    FACTS_BY_PATIENT.setdefault(_f["patient_id"], []).append(_f)

class EventView:
    """Events, relationships and indexes built from one set of mentions (the whole record, or one patient as of a cutoff)."""
    def __init__(self, events, edges, label):
        self.label, self.events, self.edges = label, events, edges
        self.by_id = {e["ev_id"]: e for e in events}
        self.by_patient, self.concept_index, self.adj, self._text = {}, {}, {}, {}
        for e in events:
            self.by_patient.setdefault(e["patient_id"], []).append(e)
            self.concept_index.setdefault((e["patient_id"], e["normalized_concept"]), []).append(e["ev_id"])
        for r in edges.itertuples():
            self.adj.setdefault(r.src, []).append((r.dst, r.type, r.basis)); self.adj.setdefault(r.dst, []).append((r.src, r.type, r.basis))
    def patient_events(self, pid):
        return self.by_patient.get(pid, [])
    def text(self, ev_id):
        if ev_id not in self._text:
            self._text[ev_id] = event_text(self.by_id[ev_id])
        return self._text[ev_id]

GLOBAL_VIEW = None          # built below, after event_text is defined
_VIEW_CACHE = {}

def view_as_of(pid, cutoff):
    """One patient's events rebuilt from ONLY the mentions available before `cutoff` (immutable mentions -> fresh view).
    cutoff=None -> the global view of all documentation."""
    if cutoff is None:
        return GLOBAL_VIEW
    key = (pid, str(cutoff))
    if key not in _VIEW_CACHE:
        evs, edges = build_view([f for f in FACTS_BY_PATIENT.get(pid, []) if str(f["available_at"]) < str(cutoff)])
        _VIEW_CACHE[key] = EventView(evs, edges, f"patient {pid} as of {cutoff}")
    return _VIEW_CACHE[key]

def event_is_before(e, cutoff):
    """Every mention behind the event (not just its first one) must have been available before the cutoff."""
    return all(str(FACT_BY_ID[m]["available_at"]) < str(cutoff) for m in e["mention_ids"])

def event_text(e):
    parts = [e["event_type"].lower(), e["concept"], e["normalized_concept"], e["action"].lower()]
    if e["assertion"] != "AFFIRMED":
        parts.append(e["assertion"].lower().replace("_", " "))
    for s, v in e["attributes"].items():
        if v.get("status") == "DOCUMENTED" and v.get("value"):
            parts.append(f"{s} {v['value']}")
        elif v.get("status") in MISSING_LIKE and s in ("dose", "strength", "frequency", "route"):
            parts.append(f"{s} not documented")
    if e.get("reason"):
        parts.append(f"reason {e['reason']}")
    parts += e["flags"]
    return " | ".join(str(p) for p in parts) + " || " + (e.get("evidence") or "")[:400]

class BM25:
    STOP = set("the a an of and or to in on for with was were is are be by at as from this that patient history review relevant".split())
    def __init__(self, docs, k1, b):
        self.toks = [self.tokenize(d) for d in docs]; self.k1, self.b = k1, b
        self.avg = (sum(map(len, self.toks)) / len(self.toks)) if self.toks else 1.0
        df = Counter(t for d in self.toks for t in set(d)); n = len(self.toks)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(d) for d in self.toks]
    @classmethod
    def tokenize(cls, s):
        return [t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", s.lower()) if t not in cls.STOP]
    def scores(self, query):
        q = self.tokenize(query); out = np.zeros(len(self.toks))
        for i, tf in enumerate(self.tf):
            L = len(self.toks[i])
            for t in q:
                if t in tf:
                    out[i] += self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * L / self.avg))
        return out

class DenseEncoder:
    def __init__(self, model_id):
        from transformers import AutoTokenizer, AutoModel
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModel.from_pretrained(model_id, **_dtype_kwargs(self.dtype)).to(DEVICE).eval()
        self.info = {"model_id": model_id, "role": "dense retrieval embeddings", "parameters_million": round(sum(p.numel() for p in self.model.parameters()) / 1e6, 1),
                     "embedding_dim": self.model.config.hidden_size, "max_length": CONFIG["embed_max_length"], "pooling": "CLS, L2-normalised",
                     "dtype": str(self.dtype).replace("torch.", ""), "batch_size": CONFIG["embed_batch_size"], "query_prefix": CONFIG["embed_query_instruction"]}
    @torch.inference_mode()
    def encode(self, texts):
        out = []
        for i in range(0, len(texts), CONFIG["embed_batch_size"]):
            enc = self.tok(texts[i:i + CONFIG["embed_batch_size"]], padding=True, truncation=True, max_length=CONFIG["embed_max_length"], return_tensors="pt").to(DEVICE)
            out.append(torch.nn.functional.normalize(self.model(**enc).last_hidden_state[:, 0].float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.model.config.hidden_size), dtype=np.float32)

class CrossEncoderReranker:
    def __init__(self, model_id):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id, **_dtype_kwargs(self.dtype)).to(DEVICE).eval()
        self.info = {"model_id": model_id, "role": "cross-encoder reranking", "parameters_million": round(sum(p.numel() for p in self.model.parameters()) / 1e6, 1),
                     "max_length": CONFIG["rerank_max_length"], "dtype": str(self.dtype).replace("torch.", ""), "batch_size": CONFIG["rerank_batch_size"],
                     "rerank_depth": CONFIG["rerank_depth"]}
    @torch.inference_mode()
    def score(self, query, texts):
        out = []
        for i in range(0, len(texts), CONFIG["rerank_batch_size"]):
            b = texts[i:i + CONFIG["rerank_batch_size"]]
            enc = self.tok([query] * len(b), b, padding=True, truncation=True, max_length=CONFIG["rerank_max_length"], return_tensors="pt").to(DEVICE)
            out.append(self.model(**enc).logits.float().view(-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

def try_load(cls, model_id, what):
    try:
        m = cls(model_id); log(f"{what} loaded: {model_id}"); return m
    except Exception as e:
        log(f"{what} NOT available ({model_id}): {type(e).__name__}: {str(e)[:200]}. This retrieval stage is disabled and reported.")
        return None

GLOBAL_VIEW = EventView(EVENTS, EDGES, "all documentation")
EVENT_TEXT = {e["ev_id"]: GLOBAL_VIEW.text(e["ev_id"]) for e in EVENTS}
ENCODER = try_load(DenseEncoder, CONFIG["embed_model_id"], "embedding model")
def _embed_step():
    texts = sorted(set(EVENT_TEXT.values()))
    return {"emb": ENCODER.encode(texts).astype(np.float32), "hashes": {"hashes": [sha(t, 24) for t in texts]}}
if ENCODER is not None:
    _em = run_step("16_embeddings", {"model": CONFIG["embed_model_id"], "n": len(EVENTS), "texts": sha(sorted(set(EVENT_TEXT.values())))},
                   ["15_events_graph"], _embed_step)
    EMB = dict(zip(_em["hashes"]["hashes"], _em["emb"]))     # embedding cache keyed by event-text hash
else:
    EMB = {}

def embed_texts(texts):
    """Embeddings from the cache; texts of as-of events not seen before are encoded on the fly and cached."""
    missing = sorted({t for t in texts if sha(t, 24) not in EMB})
    if missing:
        for t, v in zip(missing, ENCODER.encode(missing).astype(np.float32)):
            EMB[sha(t, 24)] = v
    return np.stack([EMB[sha(t, 24)] for t in texts])
RERANKER = try_load(CrossEncoderReranker, CONFIG["rerank_model_id"], "reranker")
RETRIEVAL_STAGES = {"bm25": True, "dense": ENCODER is not None, "recency": CONFIG["recency_weight"] > 0, "rerank": RERANKER is not None, "graph": True}
print("retrieval stages available:", RETRIEVAL_STAGES)

FACET_KEYS = "type|concept|encounter|after|before|status|assertion|missing|conflict|related|note|flag"
FACET_RE = re.compile(rf"\b({FACET_KEYS}):(\"[^\"]+\"|\S+)")   # one token, or a "quoted phrase" (e.g. concept:"chest pain")

def parse_query(text):
    facets = {k: v.strip().strip('"') for k, v in FACET_RE.findall(text)}
    free = FACET_RE.sub(" ", text).strip()
    return facets, free

def encounter_cutoff(pid, enc_id):
    """History available before an encounter = notes available before the encounter's earliest note."""
    info = ENC_INFO[enc_id]
    assert info["patient_id"] == pid, "encounter belongs to another patient"
    return str(info["first_note_time"])

def apply_filters(evs, facets, pid, view):
    out = evs
    if "type" in facets:
        out = [e for e in out if e["event_type"] == facets["type"].upper()]
    if "concept" in facets:
        ids = set(view.concept_index.get((pid, normalize_concept(facets["concept"])), []))
        out = [e for e in out if e["ev_id"] in ids or facets["concept"].lower() in e["normalized_concept"]]
    if "encounter" in facets:
        out = [e for e in out if any(facets["encounter"] in x for x in e["encounter_ids"])]
    if "after" in facets:
        out = [e for e in out if e.get("time_lb") and e["time_lb"] >= facets["after"]]
    if "before" in facets:
        out = [e for e in out if e.get("time_ub") and e["time_ub"] <= facets["before"]]
    if "status" in facets:
        out = [e for e in out if e["action"] == facets["status"].upper()]
    if "assertion" in facets:
        out = [e for e in out if e["assertion"] == facets["assertion"].upper()]
    if "missing" in facets:
        out = [e for e in out if facets["missing"].lower() in e["missing_attributes"] or (facets["missing"] == "any" and e["missing_attributes"])]
    if "conflict" in facets:
        out = [e for e in out if (facets["conflict"] == "any" and e["conflicting_attributes"]) or facets["conflict"] in e["conflicting_attributes"]]
    if "related" in facets:
        root = facets["related"] if ":" in facets["related"] else f"{pid}:{facets['related']}"
        nb = {x for x, _, _ in view.adj.get(root, [])}
        out = [e for e in out if e["ev_id"] in nb]
    if "note" in facets:
        out = [e for e in out if facets["note"] in e["note_ids"]]
    if "flag" in facets:
        out = [e for e in out if facets["flag"].lower() in e["flags"]]
    return out

def retrieve(pid, query, cutoff=None, k=None, stages=None, return_trace=False):
    """Patient-restricted, cutoff-safe hybrid retrieval. With a cutoff, retrieval runs over an as-of view rebuilt from only the
    mentions available before the cutoff, so no part of a returned event comes from later documentation."""
    k = k or CONFIG["final_k"]
    st = dict(RETRIEVAL_STAGES, **(stages or {}))
    facets, free = parse_query(query)
    if "encounter" in facets and cutoff is None and facets.get("encounter", "").startswith(f"{pid}:"):
        cutoff = encounter_cutoff(pid, facets["encounter"])
    view = view_as_of(pid, cutoff)
    cands = apply_filters(list(view.patient_events(pid)), facets, pid, view)
    trace = {"patient_id": pid, "cutoff": cutoff or "none (all documentation)", "view": view.label, "facets": facets,
             "candidates_after_gate_and_filters": len(cands), "stages": st}
    if not cands:
        return ([], trace) if return_trace else []
    qtext = (free + " " + " ".join(v for kk, v in facets.items() if kk in ("type", "concept", "status", "missing"))).strip() or query
    ids = [e["ev_id"] for e in cands]
    by_id = {e["ev_id"]: e for e in cands}
    texts = {i: view.text(i) for i in ids}
    D = CONFIG["fusion_depth"]
    lists, weights = [], []
    bm = BM25([texts[i] for i in ids], CONFIG["bm25_k1"], CONFIG["bm25_b"]).scores(qtext)
    lists.append([ids[i] for i in np.argsort(-bm, kind="stable")][:D]); weights.append(1.0)
    if st["dense"] and ENCODER is not None:
        qv = ENCODER.encode([CONFIG["embed_query_instruction"] + qtext])[0]
        dn = embed_texts([texts[i] for i in ids]) @ qv
        lists.append([ids[i] for i in np.argsort(-dn, kind="stable")][:D]); weights.append(1.0)
    if st["recency"]:
        dated = sorted([i for i in ids if by_id[i].get("time_ub")], key=lambda i: by_id[i]["time_ub"], reverse=True)
        lists.append(dated[:D]); weights.append(CONFIG["recency_weight"])
    score = {}
    for lst, w in zip(lists, weights):
        for r, uid in enumerate(lst):
            score[uid] = score.get(uid, 0.0) + w / (CONFIG["rrf_k"] + r + 1)
    order = sorted(score, key=lambda x: -score[x]) + [i for i in ids if i not in score]
    if st["rerank"] and RERANKER is not None:
        R = CONFIG["rerank_depth"]; head = order[:R]
        rs = RERANKER.score(qtext, [texts[i] for i in head])
        order = [head[i] for i in np.argsort(-rs, kind="stable")] + order[R:]
    final = {uid: 1.0 / (r + 1) for r, uid in enumerate(order)}
    if st["graph"]:          # expansion is a recall hint only; heuristic edges are never shown as facts
        extra = {}
        for uid in order[:5]:
            for nb, typ, basis in view.adj.get(uid, []):
                if typ in ("SAME_EPISODE", "REDOCUMENTED_LATER", "TREATS", "STOPPED_DUE_TO") and nb in by_id and nb not in order[:k] and len(extra) < CONFIG["graph_max_extra"]:
                    extra[nb] = max(extra.get(nb, 0), CONFIG["graph_decay"] * final[uid])
        for nb, s_ in extra.items():
            final[nb] = max(final.get(nb, 0), s_)
        trace["graph_added"] = len(extra)
        order = sorted(final, key=lambda x: -final[x])
    res = [by_id[i] for i in order[:k]]
    for e in res:   # patient isolation and mention-level cutoff are asserted on every result
        assert e["patient_id"] == pid, "retrieval returned another patient's event"
        assert cutoff is None or event_is_before(e, cutoff), "retrieval returned an event containing later documentation"
    return (res, trace) if return_trace else res

def search(pid, query, cutoff=None, k=10):
    """Natural-language / faceted search over one patient's longitudinal history (display respects DISPLAY_LEVEL)."""
    t0 = time.perf_counter()
    res, tr = retrieve(pid, query, cutoff=cutoff, k=k, return_trace=True)
    ms = (time.perf_counter() - t0) * 1000
    rows = [{"id": e["short_id"], "when": fmt_when(e), "type": e["event_type"], "concept": e["normalized_concept"], "action": e["action"],
             "assertion": e["assertion"], "attributes": fmt_attrs(e), "missing": ",".join(e["missing_attributes"]),
             "sources": len(e["note_ids"]), "evidence": e["evidence"]} for e in res]
    print(f"query on patient {pid}: {len(res)} results in {ms:.0f} ms | cutoff {tr['cutoff']} | facets {tr['facets']} | "
          f"{tr['candidates_after_gate_and_filters']} candidates")
    df = pd.DataFrame(rows)
    if len(df):
        show(df, text_cols=("evidence",))
    return df

def fmt_when(e):
    p, lb, ub = e["time_precision"], e.get("time_lb"), e.get("time_ub")
    if p == "DAY":
        return lb
    if p in ("MONTH", "YEAR"):
        return f"{lb}…{ub}"
    if p == "APPROXIMATE":
        return f"about {lb}…{ub}"
    if p == "ENCOUNTER":
        return f"during admission ending {ub}" + (f" (after {lb})" if lb else "")
    if p == "BOUNDED":
        if e.get("time_basis") == "DOCUMENTED_AS_PRESENT":
            return f"present by {ub} (onset unknown)"
        return f"between {lb} and {ub}" if lb else f"on/before {ub}"
    return "undated"

def fmt_attrs(e):
    out = []
    for s, v in e["attributes"].items():
        if s in ("duration", "unit") and v["status"] == "NOT_DOCUMENTED":
            continue
        out.append(f"{s}={v['value']}" if v["status"] == "DOCUMENTED" else f"{s}:{v['status'].lower()}")
    return "; ".join(out + (["abnormal"] if "abnormal" in e["flags"] else []))

# %% [markdown]
# ## 17. Chronological timeline
#
# Events are ordered by their best-known date (start, else upper bound). Admission-timed events are drawn as a hollow marker at the discharge date (with a bar back to the lower bound only when that bound is within 60 days); bounded events (BOUNDED: "on/before", "between … and …", "present by") as a left-pointing marker at their upper bound; **undated events are listed and drawn in a separate column**, never placed on a fabricated date. Hollow markers = interval or bounded time, filled = exact day, red ring = a missing medication attribute, black ring = conflicting attributes. Lab results are summarised (abnormal values only, unlabelled) to keep the plot readable.

# %%
TYPE_COLORS = {"PROBLEM": "#9B2335", "SYMPTOM": "#B5651D", "FINDING": "#7A5C9E", "MEDICATION": "#2E8B57", "INVESTIGATION": "#1F6FB4",
               "PROCEDURE": "#6A4C93", "TREATMENT": "#3D8B8B", "OUTCOME": "#D08A0A", "ALLERGY": "#555555"}

def timeline_table(pid, cutoff=None, include_labs="abnormal"):
    view = view_as_of(pid, cutoff)
    evs = list(view.patient_events(pid))
    if include_labs == "abnormal":
        evs = [e for e in evs if not ("regex_lab" in e["methods"] and "abnormal" not in e["flags"])]
    rows = []
    for e in evs:
        rel = [f"{t}→{view.by_id[d]['short_id']}" + ("" if b == "DOCUMENTED" else f" ({b.lower()})")
               for d, t, b in view.adj.get(e["ev_id"], []) if t in ("TREATS", "STOPPED_DUE_TO") and view.by_id[d] is not e][:3]
        rows.append({"id": e["short_id"], "when": fmt_when(e), "_sort": sort_date(e) or "9999", "precision": e["time_precision"], "basis": e["time_basis"],
                     "type": e["event_type"], "concept": e["normalized_concept"], "action": e["action"], "assertion": e["assertion"],
                     "attributes": fmt_attrs(e), "missing": ",".join(e["missing_attributes"]), "conflict": ",".join(e["conflicting_attributes"]),
                     "related": ", ".join(rel), "sources": ",".join(e["note_ids"][:3]), "evidence": e["evidence"]})
    df = pd.DataFrame(rows)
    return df.sort_values(["_sort", "type", "id"]).drop(columns="_sort") if len(df) else df

def plot_timeline(pid, path=None):
    evs = [e for e in GLOBAL_VIEW.patient_events(pid) if e["experiencer"] == "PATIENT" and e["assertion"] in ("AFFIRMED", "HISTORICAL", "POSSIBLE")
           and not ("regex_lab" in e["methods"] and "abnormal" not in e["flags"])]
    lanes = ["PROBLEM", "OUTCOME", "SYMPTOM", "FINDING", "MEDICATION", "INVESTIGATION", "PROCEDURE", "TREATMENT"]
    dated = [e for e in evs if sort_date(e)]
    fig, ax = plt.subplots(figsize=(14, 5))
    if dated:
        xs = [pd.Timestamp(sort_date(e)) for e in dated]; xmin, xmax = min(xs), max(xs)
        und_x = xmax + pd.Timedelta(days=int(max((xmax - xmin).days, 30) * 0.12))
    else:
        und_x = pd.Timestamp("2100-01-01")
    rng = np.random.default_rng(0)
    for e in evs:
        y = (lanes.index(e["event_type"]) if e["event_type"] in lanes else len(lanes) - 1) + rng.uniform(-0.25, 0.25)
        c = TYPE_COLORS.get(e["event_type"], "#555")
        p = e["time_precision"]
        if sort_date(e):
            x = pd.Timestamp(sort_date(e))
            if p == "ENCOUNTER" and e.get("time_lb") and (x - pd.Timestamp(e["time_lb"])).days <= 60:
                ax.plot([pd.Timestamp(e["time_lb"]), x], [y, y], color=c, lw=4, alpha=0.25)   # short admissions only; long bounds would mislead
            marker = "<" if p == "BOUNDED" else "o"
            ax.scatter([x], [y], s=55, marker=marker, facecolors=c if p == "DAY" else "white", edgecolors=c, linewidths=1.8, zorder=3)
        else:
            x = und_x; ax.scatter([x], [y], s=55, marker="D", facecolors="white", edgecolors=c, linewidths=1.8, zorder=3)
        if e["event_type"] == "MEDICATION" and e["missing_attributes"]:
            ax.scatter([x], [y], s=160, facecolors="none", edgecolors="#B3261E", linewidths=1.2, zorder=2)
        if e["conflicting_attributes"]:
            ax.scatter([x], [y], s=240, facecolors="none", edgecolors="black", linewidths=1.0, zorder=2)
        if DISPLAY_LEVEL != "aggregate" and e["event_type"] != "INVESTIGATION" and len(evs) <= 120:
            ax.annotate(e["short_id"], (x, y), xytext=(0, 5), textcoords="offset points", fontsize=6, ha="center")
    for r in ENCOUNTERS[(ENCOUNTERS.patient_id == pid) & ENCOUNTERS.discharge_time.notna()].itertuples():
        ax.axvline(pd.Timestamp(r.discharge_time), color="#bbb", lw=0.8, ls="--")
    ax.set_yticks(range(len(lanes))); ax.set_yticklabels(lanes, fontsize=8)
    ax.set_ylim(-0.7, len(lanes) - 0.3)
    ax.text(und_x, len(lanes) - 0.55, "undated", ha="center", fontsize=8, color="#555")
    ax.set_title(f"Patient {pid}: evidence-grounded timeline (dashed lines = discharge summaries; ◁ = bounded; ◇ = undated)", fontsize=9)
    ax.grid(axis="x", alpha=0.25); fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig

# %% [markdown]
# ## 18. Doctor and patient summaries from one evidence set, with verification and controlled repair
#
# **Question and cutoff.** For each selected patient the evidence is restricted to documentation available **before** the last admission (`summary_cutoff="last_admission"`; `"none"` summarises all notes), using the as-of view (§15–16): events are rebuilt from only the mentions available before the cutoff, so no attribute, conflict, source count or relationship from a later note can reach the summary. The question is the last admission's chief complaint, which is known at presentation; it is taken from that admission's discharge summary and used **only as the retrieval query**, never as evidence (`summary_query_uses_chief_complaint=False` removes it).
#
# **Evidence selection** (shared by both audiences), filled in priority order until the 3,072-token budget:
# 1. the top events from hybrid retrieval for the question (§16);
# 2. coverage anchors so the history is not purely query-driven: affirmed/historical problems documented in more than one note or in discharge diagnoses, medication starts/stops/holds/changes/restarts (most recent first), procedures and treatments, outcomes, abnormal lab results (latest per analyte), and medications with conflicting or missing key attributes.
#
# **Generation.** One local model, two audience prompts. A single model keeps the two summaries comparable: the only difference is the audience instruction. Output is JSON `{"claims": [{"text", "evidence_ids"}], "unknowns": [...]}`; greedy decoding; output caps 640 (doctor) and 512 (patient) tokens. The patient prompt asks for plain language with the medical term kept in brackets, and forbids advice, new diagnoses, causal statements not in the evidence, and reassurance that removes documented uncertainty.
#
# **Automated claim checking (a prototype, not a factuality verifier).** A claim passes the deterministic gates only if: it cites ≥ 1 evidence ID that was actually given; every date and number in it appears in the cited evidence; frequency/route terms appear in the cited evidence; it names a cited concept; it does not state a NEGATED fact positively; it keeps the uncertainty of POSSIBLE/CONDITIONAL facts; it does not call a stopped/held medication current; its start/stop wording does not contradict the cited medication action; causal wording is backed by a documented reason. An optional local LLM judge then labels each claim SUPPORTED / CONTRADICTED / INSUFFICIENT against its cited evidence only; its answer is parsed strictly (the first word must be exactly one label, so "UNSUPPORTED" or "NOT SUPPORTED" can never be read as SUPPORTED; anything else counts as INSUFFICIENT).
#
# **What this does and does not establish.** These checks are mostly lexical (are the concepts, numbers, dates and polarity of the claim present in the cited evidence lines?) plus a same-family LLM judgement. They do not establish that a claim is entailed by the original source notes, and the cited evidence lines are themselves extracted facts that can be wrong. "Supported" below therefore means *passed automated claim checking*, not *clinically verified*.
#
# **Repair.** Failed claims get one repair attempt (failure reason + cited evidence); claims that still fail are removed and logged. Finally a cross-summary check flags any concept stated with opposite polarity in the doctor and patient summaries.

# %%
DOCTOR_SYSTEM = """You write an evidence-grounded longitudinal clinical history for a clinician who will review it.
Use ONLY the evidence items. Each claim is one atomic statement and cites the ids of the evidence items that support it.
Keep dates, numbers, units and drug strengths exactly as in the evidence; describe bounded dates as written (e.g. "on or before").
If an attribute is marked not documented or redacted, say so instead of guessing. Keep uncertainty ("possible") as uncertainty.
Do not state causes unless an evidence item states the reason. Do not give advice, recommendations or new diagnoses.
Cover: active and historical problems, disease course, relevant investigations and values, medication history (starts, stops,
changes), procedures and treatments, outcomes, and unresolved or uncertain items.
Return JSON only: {"claims": [{"text": "...", "evidence_ids": ["E1"]}], "unknowns": ["..."]}. Write 6 to 10 claims."""

PATIENT_SYSTEM = """You explain a patient's own medical history to the patient in plain, friendly language (reading age about 12).
Use ONLY the evidence items. Each claim is one short statement citing the ids of the evidence items that support it.
Explain medical words simply and keep the medical term in brackets, e.g. "a blood thinner (apixaban)".
Keep dates and numbers exactly as in the evidence. If something is not documented or uncertain, say so honestly.
Do not give medical advice, do not reassure beyond the evidence, and do not add causes or diagnoses that are not written.
Return JSON only: {"claims": [{"text": "...", "evidence_ids": ["E1"]}], "unknowns": ["..."]}. Write 5 to 8 claims."""

def fmt_evidence_line(e):
    attrs = []
    for s, v in e["attributes"].items():
        if s in ("duration", "unit") and v["status"] == "NOT_DOCUMENTED":
            continue
        attrs.append(f"{s} {v['value']}" if v["status"] == "DOCUMENTED" else (f"{s} CONFLICTING ({v['value']})" if v["status"] == "CONFLICTING"
                     else f"{s} {v['status'].lower().replace('_', ' ')}"))
    if "abnormal" in e["flags"]:
        attrs.append("flagged abnormal")
    head = f"[{e['short_id']}] {fmt_when(e)} | {e['event_type']} | {e['concept']} | {e['action']}"
    if e["assertion"] != "AFFIRMED":
        head += f" | {e['assertion']}"
    if e.get("reason"):
        head += f" | reason: {e['reason']}"
    return head + (" | " + "; ".join(attrs) if attrs else "") + f' | source: "{(e.get("evidence") or "")[:200]}"'

def coverage_anchors(pid, cutoff):
    evs = [e for e in view_as_of(pid, cutoff).patient_events(pid) if e["experiencer"] == "PATIENT"]   # as-of view: no later mentions
    by = lambda pred, key, n: sorted([e for e in evs if pred(e)], key=key, reverse=True)[:n]
    n_docs = Counter(e["normalized_concept"] for e in evs)        # events are encounter-scoped: count documentations per concept
    probs, seen_c = [], set()
    for e in sorted([e for e in evs if e["event_type"] in ("PROBLEM", "OUTCOME") and e["assertion"] in ("AFFIRMED", "HISTORICAL")
                     and (n_docs[e["normalized_concept"]] > 1 or "DIAGNOSES" in e["sections"] or e["event_type"] == "OUTCOME")],
                    key=lambda e: (str(e["available_at"]), e["ev_id"]), reverse=True):
        if e["normalized_concept"] not in seen_c and len(probs) < 8:   # most recent documentation of each problem
            probs.append(e); seen_c.add(e["normalized_concept"])
    meds = by(lambda e: e["event_type"] == "MEDICATION" and e["action"] in ("STARTED", "STOPPED", "HELD", "CHANGED", "RESTARTED", "PRESCRIBED"), sort_date, 10)
    procs = by(lambda e: e["event_type"] in ("PROCEDURE", "TREATMENT") and e["assertion"] in ("AFFIRMED", "HISTORICAL"), sort_date, 6)
    labs, seen = [], set()
    for e in sorted([e for e in evs if "abnormal" in e["flags"]], key=sort_date, reverse=True):
        if e["normalized_concept"] not in seen:
            labs.append(e); seen.add(e["normalized_concept"])
    gaps = by(lambda e: e["event_type"] == "MEDICATION" and (e["conflicting_attributes"] or {"strength", "frequency"} & set(e["missing_attributes"])), sort_date, 4)
    return probs + meds + procs + labs[:6] + gaps

def plan_evidence(pid, question, cutoff):
    retrieved = retrieve(pid, question, cutoff=cutoff, k=30)
    lines, emap, used, seen = [], {}, 0, set()
    for e in retrieved + coverage_anchors(pid, cutoff):
        if e["ev_id"] in seen:
            continue
        line = fmt_evidence_line(e)
        if used + approx_tokens(line) > CONFIG["summary_evidence_token_budget"]:
            break
        seen.add(e["ev_id"]); lines.append(line); used += approx_tokens(line)
        emap[e["short_id"]] = {"text": line, "event": e}
    return lines, emap

def summary_cases():
    sel = CONFIG["summary_patients"]
    multi = ENCOUNTERS[ENCOUNTERS.n_discharge > 0].groupby("patient_id").size()
    multi = multi[multi >= 2]
    pool = sorted(multi.index)
    test = [p for p in pool if NOTES[NOTES.patient_id == p].split.iloc[0] == "test"]
    demo = (max(test or pool, key=lambda p: (multi[p], len(NOTES[NOTES.patient_id == p])), default=None))
    pids = {"demo": [demo] if demo else [], "test": sorted(set(test) | ({demo} if demo else set())), "all": pool}[sel]
    cases = []
    for pid in pids:
        encs = ENCOUNTERS[(ENCOUNTERS.patient_id == pid) & (ENCOUNTERS.n_discharge > 0)].sort_values("first_note_time")
        idx = encs.iloc[-1]
        cutoff = encounter_cutoff(pid, idx.encounter_id) if CONFIG["summary_cutoff"] == "last_admission" else "9999-12-31 23:59:59"
        cc = re.search(r"Chief Complaint:\s*([^\n]+)", NOTE_TEXT[idx.discharge_note_id], re.I) if CONFIG["summary_query_uses_chief_complaint"] else None
        cc_text = cc.group(1).strip() if cc and "___" not in cc.group(1) else ""
        q = (f"{cc_text}. " if cc_text else "") + "Summarise the relevant past history: problems, medications, investigations, procedures and outcomes."
        cases.append({"case_id": f"{pid}:{idx.encounter_id}", "patient_id": pid, "index_encounter": idx.encounter_id, "cutoff": cutoff, "question": q})
    return cases, demo

SUMMARY_CASES, DEMO_PID = summary_cases()
print(f"summary cases: {len(SUMMARY_CASES)} ({CONFIG['summary_patients']}); demo patient: {DEMO_PID}")

def summary_messages(case, lines, audience):
    system = DOCTOR_SYSTEM if audience == "doctor" else PATIENT_SYSTEM
    user = (f"QUESTION: {case['question']}\nRECORDS AVAILABLE BEFORE: {case['cutoff'][:10]}\n\nEVIDENCE ITEMS:\n" + "\n".join(lines))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]

EVIDENCE = {c["case_id"]: plan_evidence(c["patient_id"], c["question"], c["cutoff"]) for c in SUMMARY_CASES}

def _generation_step():
    if not USE_LLM:
        return {"generations": [], "gen_info": {"ran": False, "reason": "extractor='rule' (no LLM in this run)"}}
    llm = get_llm(); bs = auto_batch_size(llm.model_id)
    cache = JsonlCache(RESTRICTED_DIR / "18_generation_cache" / f"gen_{sha(llm.model_id + DOCTOR_SYSTEM + PATIENT_SYSTEM, 10)}.jsonl")
    jobs = [(f"{c['case_id']}|{aud}|{sha(EVIDENCE[c['case_id']][0], 8)}", c, aud) for c in SUMMARY_CASES for aud in ("doctor", "patient")]
    todo = [j for j in jobs if j[0] not in cache or (CONFIG["retry_failed"] and cache.get(j[0], {}).get("status") != "ok")]
    log(f"summaries: {len(jobs) - len(todo)} cached, {len(todo)} to run")
    for i in tqdm(range(0, len(todo), max(bs, 2)), desc="summaries"):
        part = todo[i:i + max(bs, 2)]
        try:
            raw, parsed = llm_json_batch(llm, [summary_messages(c, EVIDENCE[c["case_id"]][0], aud) for _, c, aud in part],
                                         max(CONFIG["doctor_max_new_tokens"], CONFIG["patient_max_new_tokens"]), bs, CONFIG["json_retries"])
            cache.put_many([(k, {"status": "ok" if p else "json_failed", "raw": r, "parsed": p}) for (k, _, _), r, p in zip(part, raw, parsed)])
        except Exception as e:
            log(f"summary batch error: {type(e).__name__}: {str(e)[:200]}")
            cache.put_many([(k, {"status": "error", "raw": None, "parsed": None, "error": str(e)[:300]}) for k, _, _ in part])
    gens = []
    for key, c, aud in jobs:
        o = cache.get(key) or {}
        claims = [x for x in ((o.get("parsed") or {}).get("claims") or []) if isinstance(x, dict) and x.get("text")]
        gens.append({"key": key, "case_id": c["case_id"], "patient_id": c["patient_id"], "audience": aud, "status": o.get("status", "missing"),
                     "claims": [{"text": str(x["text"]), "evidence_ids": [str(i).strip("[] ") for i in (x.get("evidence_ids") or [])]} for x in claims],
                     "unknowns": (o.get("parsed") or {}).get("unknowns") or [], "evidence_ids": list(EVIDENCE[c["case_id"]][1]),
                     "evidence_tokens": sum(approx_tokens(l) for l in EVIDENCE[c["case_id"]][0])})
    return {"generations": gens, "gen_info": {"ran": True, "model": llm.model_id, "cases": len(SUMMARY_CASES)}}

_gen = run_step("18_generation", {"cases": sha([(c["case_id"], c["cutoff"], c["question"]) for c in SUMMARY_CASES]),
                                  "evidence": sha({k: v[0] for k, v in EVIDENCE.items()}), "model": choose_llm() if USE_LLM else None,
                                  "max_new": [CONFIG["doctor_max_new_tokens"], CONFIG["patient_max_new_tokens"]]}, ["16_embeddings" if EMB else "15_events_graph"],
                _generation_step, retry_if=lambda o: USE_LLM and CONFIG["retry_failed"] and any(g["status"] != "ok" for g in o["generations"]))
GENERATIONS, GEN_INFO = _gen["generations"], _gen["gen_info"]
print("generation:", GEN_INFO, "| statuses:", dict(Counter(g["status"] for g in GENERATIONS)))

# %%
CAUSAL_RE = re.compile(r"\b(due to|because|caused|causing|led to|leading to|resulted in|secondary to|as a result)\b", re.I)
NEG_IN_CLAIM = re.compile(r"\b(no|not|without|negative|denied|denies|ruled out|absent|free of)\b", re.I)
HEDGE_RE = re.compile(r"\b(possible|possibly|may|might|suspected|likely|uncertain|could|questionable|not confirmed|query|concern for|evaluate|evaluation)\b", re.I)
CURRENT_RE = re.compile(r"\b(currently|is on|is taking|remains on|continues (on|to take)|still (on|taking))\b", re.I)
NUM_RE = re.compile(r"(?<![A-Za-z#])\d+(?:\.\d+)?")
FREQROUTE_TERMS = ["daily", "bid", "tid", "qid", "qhs", "prn", "twice daily", "at bedtime", "po", "iv", "sc", "subcutaneous", "intravenous", "by mouth"]

def dates_in(text):
    ds = {parse_any_date(m.group(0)).isoformat() for m in DATE_ANY_RE.finditer(text) if parse_any_date(m.group(0))}
    ds |= {f"{m.group(2)}-{MONTHS.index(m.group(1)) + 1:02d}" for m in re.finditer(r"\b(%s)\s+(\d{4})\b" % "|".join(MONTHS), text)}
    return ds

def strip_dates(text):
    return re.sub(r"\b(%s)\s+\d{4}\b" % "|".join(MONTHS), " ", DATE_ANY_RE.sub(" ", text))

def verify_claim(claim, emap):
    cited = [i for i in claim.get("evidence_ids", []) if i in emap]
    if not cited:
        return False, ["no_valid_citation"]
    ev_text = " ".join(emap[i]["text"] for i in cited)
    evs = [emap[i]["event"] for i in cited]
    txt, reasons = claim["text"], []
    edates = dates_in(ev_text)
    for d in dates_in(txt):
        if d not in edates and not (len(d) == 7 and d in {x[:7] for x in edates}):
            reasons.append(f"date_not_in_evidence:{d}")
    enums = {x.rstrip("0").rstrip(".") if "." in x else x for x in NUM_RE.findall(strip_dates(ev_text))}
    for n in NUM_RE.findall(strip_dates(re.sub(r"\[[A-Z]\d+\]", " ", txt))):
        if (n.rstrip("0").rstrip(".") if "." in n else n) not in enums:
            reasons.append(f"number_not_in_evidence:{n}")
    lc, le = txt.lower(), ev_text.lower()
    for term in FREQROUTE_TERMS:
        pat = r"(?<![a-z])" + re.escape(term) + r"(?![a-z])"
        if re.search(pat, lc) and not re.search(pat, le):
            reasons.append(f"medication_attribute_not_in_evidence:{term}")
    names = set()
    for e in evs:
        names |= {e["normalized_concept"].lower(), e["concept"].lower()} | {s.lower() for s in CLINICAL_LEXICON.get(e["normalized_concept"], (None, []))[1]}
    if not any(n and re.search(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", lc) for n in names if len(n) > 1):
        reasons.append("no_cited_concept_named")
    for e in evs:
        nm = [n for n in {e["normalized_concept"], e["concept"].lower()} if n and re.search(r"(?<![a-z])" + re.escape(n) + r"(?![a-z])", lc)]
        if not nm:
            continue
        if e["assertion"] == "NEGATED" and not NEG_IN_CLAIM.search(txt):
            reasons.append("negated_fact_stated_positively")
        if e["assertion"] in ("POSSIBLE", "CONDITIONAL") and not HEDGE_RE.search(txt):
            reasons.append("uncertainty_dropped")
        if e["event_type"] == "MEDICATION" and e["action"] in ("STOPPED", "HELD") and CURRENT_RE.search(txt):
            reasons.append("stopped_medication_stated_as_current")
        if e["event_type"] == "MEDICATION":
            said = {k for k, rx in ACTION_CUE_RE.items() if rx.search(txt)}
            evid = e["action"]
            if said & {"STOPPED", "HELD"} and evid in ("STARTED", "CONTINUED", "RESTARTED", "PRESCRIBED") and not said & {evid}:
                reasons.append("medication_action_contradicts_evidence")
            if said & {"STARTED", "RESTARTED"} and evid in ("STOPPED", "HELD") and not said & {evid}:
                reasons.append("medication_action_contradicts_evidence")
    if CAUSAL_RE.search(txt) and not any(e.get("reason") for e in evs) and not CAUSAL_RE.search(ev_text):
        reasons.append("unsupported_causal_language")
    return len(reasons) == 0, reasons

JUDGE_SYSTEM = "You check whether a claim is supported by the evidence. Use only the evidence. Answer with exactly one word: SUPPORTED, CONTRADICTED or INSUFFICIENT."
REPAIR_CLAIM_SYSTEM = ("You fix one claim of a clinical summary so that it is fully supported by the cited evidence. Use only the evidence. Keep dates "
                       "and numbers exactly. If no supported version exists, return {\"drop\": true}. Otherwise return JSON {\"text\": \"...\", \"evidence_ids\": [\"...\"]}.")

VERIFIER_LABELS = {"SUPPORTED", "CONTRADICTED", "INSUFFICIENT"}

def parse_verifier_label(output):
    """Strict: the answer's first word must be exactly one label ('UNSUPPORTED', 'NOT SUPPORTED', prose -> INSUFFICIENT)."""
    words = re.sub(r"[^A-Z ]", " ", (output or "").upper()).split()
    return words[0] if words and words[0] in VERIFIER_LABELS else "INSUFFICIENT"

def judge(llm, items):
    prompts = [llm.render([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": "EVIDENCE:\n" + "\n".join(
               emap[i]["text"][:800] for i in c["evidence_ids"] if i in emap) + f"\n\nCLAIM: {c['text']}\n\nAnswer:"}]) for c, emap in items]
    outs = llm.generate(prompts, 6, auto_batch_size(llm.model_id) * 2) if prompts else []
    return [parse_verifier_label(o) for o in outs]

VCOLS = ["key", "case_id", "patient_id", "audience", "claim_idx", "stage", "text", "evidence_ids", "det_ok", "det_reasons", "judge", "supported"]

def _verification_step():
    rows = []
    for g in GENERATIONS:
        emap = EVIDENCE[g["case_id"]][1]
        for ci, c in enumerate(g["claims"]):
            ok, rs = verify_claim(c, emap)
            rows.append({"key": g["key"], "case_id": g["case_id"], "patient_id": g["patient_id"], "audience": g["audience"], "claim_idx": ci,
                         "stage": "original", "text": c["text"], "evidence_ids": c["evidence_ids"], "det_ok": ok, "det_reasons": rs, "judge": None})
    llm = get_llm() if (USE_LLM and rows and (CONFIG["enable_llm_verifier"] or CONFIG["enable_repair"])) else None
    if llm is not None and CONFIG["enable_llm_verifier"]:
        idx = [i for i, r in enumerate(rows) if r["det_ok"]]
        for i, lab in zip(idx, judge(llm, [({"text": rows[i]["text"], "evidence_ids": rows[i]["evidence_ids"]}, EVIDENCE[rows[i]["case_id"]][1]) for i in idx])):
            rows[i]["judge"] = lab
    for r in rows:
        r["supported"] = bool(r["det_ok"] and r["judge"] in (None, "SUPPORTED"))
    if llm is not None and CONFIG["enable_repair"]:
        fails = [r for r in rows if not r["supported"]]
        msgs = []
        for r in fails:
            emap = EVIDENCE[r["case_id"]][1]
            ev = "\n".join(emap[i]["text"][:800] for i in r["evidence_ids"] if i in emap) or "(no valid evidence cited)"
            msgs.append([{"role": "system", "content": REPAIR_CLAIM_SYSTEM}, {"role": "user", "content":
                         f"AUDIENCE: {r['audience']}\nCLAIM: {r['text']}\nFAILURE: {', '.join(r['det_reasons']) or 'judge: ' + str(r['judge'])}\n"
                         f"CITED EVIDENCE:\n{ev}\nALLOWED IDS: {', '.join(list(emap)[:60])}"}])
        if msgs:
            _, parsed = llm_json_batch(llm, msgs, 220, auto_batch_size(llm.model_id), 0)
            for r, p in zip(fails, parsed):
                rep = {k: r[k] for k in ("key", "case_id", "patient_id", "audience", "claim_idx")}
                rep.update(stage="repaired", judge=None)
                if not p or p.get("drop") or not p.get("text"):
                    rep.update(text=None, evidence_ids=[], det_ok=False, det_reasons=["dropped_by_repair"], supported=False)
                else:
                    c = {"text": str(p["text"]), "evidence_ids": [str(x).strip("[] ") for x in (p.get("evidence_ids") or r["evidence_ids"])]}
                    ok, rs = verify_claim(c, EVIDENCE[r["case_id"]][1])
                    rep.update(text=c["text"], evidence_ids=c["evidence_ids"], det_ok=ok, det_reasons=rs)
                    if ok and CONFIG["enable_llm_verifier"]:
                        rep["judge"] = judge(llm, [(c, EVIDENCE[r["case_id"]][1])])[0]
                    rep["supported"] = bool(ok and rep["judge"] in (None, "SUPPORTED"))
                rows.append(rep)
    df = pd.DataFrame(rows, columns=VCOLS)
    for col in ("evidence_ids", "det_reasons"):
        df[col] = df[col].map(json.dumps)
    return {"verified": df}

VER = run_step("18_verification", {"judge": CONFIG["enable_llm_verifier"], "repair": CONFIG["enable_repair"], "rules": "mimic-v1"},
               ["18_generation"], _verification_step)["verified"]
for col in ("evidence_ids", "det_reasons"):
    VER[col] = VER[col].map(lambda s: json.loads(s) if isinstance(s, str) else [])

def final_summary(case_id, audience):
    """Delivered claims: originals that passed verification + successful repairs (failed claims are removed and logged)."""
    d = VER[(VER.case_id == case_id) & (VER.audience == audience)]
    keep = pd.concat([d[(d.stage == "original") & d.supported], d[(d.stage == "repaired") & d.supported]]).sort_values("claim_idx")
    return keep

def cross_summary_check(case_id):
    """Flags concepts stated with opposite negation polarity in the doctor vs patient summary."""
    doc, pat = final_summary(case_id, "doctor"), final_summary(case_id, "patient")
    def polarity(df):
        pol = {}
        for t in df.text.dropna():
            for alias, canon, pattern in SYN_PATTERNS:
                if pattern.search(t):
                    pol.setdefault(canon, set()).add(bool(NEG_IN_CLAIM.search(t)))
        return pol
    pd_, pp = polarity(doc), polarity(pat)
    return [c for c in set(pd_) & set(pp) if pd_[c] != pp[c] and len(pd_[c]) == 1 and len(pp[c]) == 1]

VERIFY_STATS = {}
if len(VER):
    o = VER[VER.stage == "original"]
    VERIFY_STATS = {"claims_generated": int(len(o)), "passed_deterministic": int(o.det_ok.sum()),
                    "judge_labels": o.judge.fillna("not judged (failed deterministic gates)").value_counts().to_dict(),
                    "supported_before_repair": int(o.supported.sum()), "repaired_and_supported": int(((VER.stage == "repaired") & VER.supported).sum()),
                    "removed_after_repair": int(((VER.stage == "repaired") & ~VER.supported).sum()),
                    "failure_reasons": dict(Counter(r.split(":")[0] for rs in o.det_reasons for r in rs)),
                    "delivered_claims_by_audience": {a: int(sum(len(final_summary(c["case_id"], a)) for c in SUMMARY_CASES)) for a in ("doctor", "patient")},
                    "cross_summary_polarity_conflicts": {c["case_id"]: cross_summary_check(c["case_id"]) for c in SUMMARY_CASES}}
(RESULTS_DIR / "verification_stats.json").write_text(json.dumps(VERIFY_STATS, indent=1, default=str))
print(json.dumps(VERIFY_STATS, indent=1, default=str))

# %% [markdown]
# ## 19. Software tests (invented strings only; no MIMIC text is printed)
#
# Unit tests of the deterministic components on short **invented** inputs, plus integrity assertions on the real run (patient isolation, cutoff safety, span reproduction, no UNKNOWN time given a date). They test the software, not clinical accuracy.

# %%
TEST_RESULTS = []
def check(name, cond):
    TEST_RESULTS.append({"test": name, "passed": bool(cond)})

_T_ID = "__unit_test_note__"
_T_TEXT = ("Discharge Medications:\n1. Paracetamol 750 mg\n2. Furosemide 40 mg PO DAILY\n3. Lisinopril ___ mg PO DAILY\n"
           "Pertinent Results:\n07:20AM BLOOD WBC-12.3* Hgb-9.4* Plt Ct-210\n"
           "History of Present Illness:\nShe denies chest pain. Possible pneumonia. Apixaban was held given melena 3 days prior to admission. "
           "The patient denies taking warfarin. Lisinopril was stopped and amlodipine started. "
           "Lisinopril was stopped, and amlodipine 5 mg was started. Started 5 mg of amlodipine. "
           "Eplerenone was stopped and Zzzlimab 25 mg was started. Hgb 8.5, Cr 1.2. "
           "Metoprolol was stopped 2 weeks ago, and aspirin 81 mg was started. Two days prior to admission, he developed cough. "
           "Metformin (Glucophage) 500 mg PO BID\n"
           "Family History:\nMother with breast cancer.")
NOTE_TEXT[_T_ID] = _T_TEXT; NOTE_AVAIL[_T_ID] = "2150-01-02 00:00:00"; NOTE_CHART[_T_ID] = "2150-01-01 10:00:00"; NOTE_TYPE[_T_ID] = "DS"; NOTE_PATIENT[_T_ID] = "T0"
SECTION_SPANS[_T_ID] = segment_sections(_T_TEXT)
_tch = {"chunk_id": "t:k0", "patient_id": "T0", "note_id": _T_ID, "encounter_id": "T0:H1", "section": "MULTI", "note_type": "DS",
        "start": 0, "end": len(_T_TEXT), "doc_time": "2150-01-01 10:00:00"}
def _vf(evidence, et, concept, assertion, action, siblings=(), **kw):
    raw = {"evidence": evidence, "event_type": et, "concept": concept, "assertion": assertion, "action": action, **kw}
    return validate_fact(raw, _tch, "test", siblings=siblings)[0]
def _accepted(f):
    return f is not None and not f["quarantine"]
try:
    # ---- preprocessing / lab parser ----
    check("section whitelist finds discharge meds, labs, HPI, family history", [s[2] for s in SECTION_SPANS[_T_ID]] == ["MEDS_DISCHARGE", "LABS", "HPI", "FAMILY"])
    check("lab line detected", is_lab_line("07:20AM BLOOD WBC-12.3* Hgb-9.4* Plt Ct-210"))
    _a = _T_TEXT.find("07:20AM"); _labs = parse_lab_line(_T_ID, _a, _T_TEXT.find("\n", _a))
    check("lab parser: 3 analytes with exact spans and abnormal flags",
          [(x["concept"], x["attributes"]["value"], x["flags"]) for x in _labs] == [("WBC", "12.3", ["abnormal"]), ("Hgb", "9.4", ["abnormal"]), ("Plt Ct", "210", [])]
          and all(_T_TEXT[x["_span"][0]:x["_span"][1]] == x["evidence"] for x in _labs))
    # ---- attributes and missingness ----
    f = _vf("Paracetamol 750 mg", "MEDICATION", "Paracetamol", "AFFIRMED", "CONTINUED", attributes={"strength": "750 mg"})
    check("strength documented, dose/frequency/route NOT_DOCUMENTED (compact form)", _accepted(f) and f["attributes"]["strength"]["status"] == "DOCUMENTED"
          and all(f["attributes"][s]["status"] == "NOT_DOCUMENTED" for s in ("dose", "frequency", "route")))
    check("exact span reproduces the evidence", _T_TEXT[f["span_start"]:f["span_end"]] == "Paracetamol 750 mg")
    check("Paracetamol normalised to acetaminophen", f["normalized_concept"] == "acetaminophen")
    f = _vf("Paracetamol 750 mg", "MEDICATION", "Paracetamol", "AFFIRMED", "CONTINUED", attributes={"strength": "750 mg", "frequency": "BID"})
    check("hallucinated frequency rejected as EXTRACTION_FAILURE", f["attributes"]["frequency"]["status"] == "EXTRACTION_FAILURE" and f["attributes"]["frequency"]["value"] is None)
    f = _vf("Lisinopril ___ mg PO DAILY", "MEDICATION", "Lisinopril", "AFFIRMED", "CONTINUED", attributes={"strength": "___ mg", "route": "PO"})
    check("redacted strength -> REDACTED", _accepted(f) and f["attributes"]["strength"]["status"] == "REDACTED")
    f = _vf("Furosemide 40 mg PO DAILY", "MED", "Furosemide", "present", "continued",
            attributes={"strength": {"value": "40 mg", "status": "DOCUMENTED"}, "frequency": "daily", "route": "by mouth"})
    check("aliases normalised (MED, present); 'by mouth' grounded against PO", _accepted(f) and f["event_type"] == "MEDICATION"
          and f["attributes"]["route"]["status"] == "DOCUMENTED" and f["attributes"]["strength"]["value"] == "40 mg")
    # ---- issue: unverifiable or contradicted facts are quarantined (never re-anchored) ----
    f = _vf("Warfarin treatment was started", "MEDICATION", "warfarin", "AFFIRMED", "STARTED")
    check("misquoted evidence -> quarantined, not re-anchored to the warfarin sentence",
          f["quarantine"] == ["evidence_quote_not_in_source"] and f["span_start"] is None)
    f = _vf("The patient denies taking warfarin.", "MEDICATION", "warfarin", "AFFIRMED", "STARTED")
    check("'denies taking warfarin' extracted as an affirmed start -> quarantined",
          "source_negates_fact" in f["quarantine"] and any(q.startswith("action_started_not_supported") for q in f["quarantine"]))
    check("'denies taking warfarin' extracted as NEGATED -> accepted", _accepted(_vf("The patient denies taking warfarin.", "MEDICATION", "warfarin", "NEGATED", "OTHER")))
    f = _vf("Lisinopril was stopped and amlodipine started.", "MEDICATION", "Lisinopril", "AFFIRMED", "STARTED")
    check("swapped action (lisinopril 'started' when the source says stopped) -> quarantined", any(q.startswith("action_started_not_supported") for q in f["quarantine"]))
    check("correct actions in the same sentence accepted",
          _accepted(_vf("Lisinopril was stopped and amlodipine started.", "MEDICATION", "Lisinopril", "AFFIRMED", "STOPPED"))
          and _accepted(_vf("Lisinopril was stopped and amlodipine started.", "MEDICATION", "amlodipine", "AFFIRMED", "STARTED")))
    check("'Possible pneumonia' extracted as AFFIRMED -> quarantined; as POSSIBLE -> accepted",
          "source_hedges_fact" in _vf("Possible pneumonia.", "PROBLEM", "pneumonia", "AFFIRMED", "OBSERVED")["quarantine"]
          and _accepted(_vf("Possible pneumonia.", "PROBLEM", "pneumonia", "POSSIBLE", "OBSERVED")))
    check("'denies chest pain' as AFFIRMED -> quarantined; NEGATED -> accepted",
          "source_negates_fact" in _vf("She denies chest pain.", "SYMPTOM", "chest pain", "AFFIRMED", "OBSERVED")["quarantine"]
          and _accepted(_vf("She denies chest pain.", "SYMPTOM", "chest pain", "NEGATED", "OBSERVED")))
    check("NEGATED without a negation cue -> quarantined", "negation_not_in_source" in _vf("Possible pneumonia.", "PROBLEM", "pneumonia", "NEGATED", "OBSERVED")["quarantine"])
    check("mother's breast cancer attributed to the patient -> quarantined; FAMILY_HISTORY -> accepted",
          bool(_vf("Mother with breast cancer.", "PROBLEM", "breast cancer", "AFFIRMED", "OBSERVED")["quarantine"])
          and _accepted(_vf("Mother with breast cancer.", "PROBLEM", "breast cancer", "FAMILY_HISTORY", "OBSERVED")))
    check("concept absent from its evidence sentence -> quarantined", "concept_not_in_evidence" in _vf("She denies chest pain.", "PROBLEM", "pneumonia", "AFFIRMED", "OBSERVED")["quarantine"])
    f = _vf("Apixaban was held given melena 3 days prior to admission.", "MEDICATION", "Apixaban", "AFFIRMED", "HELD", reason="melena")
    check("held with a stated reason -> accepted, reason kept", _accepted(f) and f["normalized_reason"] == "melena")
    f = _vf("Apixaban was held given melena 3 days prior to admission.", "MEDICATION", "Apixaban", "AFFIRMED", "HELD", reason="bradycardia")
    check("reason not in this mention's scope -> dropped and flagged", _accepted(f) and f["reason"] is None and "reason_not_in_this_mentions_scope" in f["review_flags"])
    check("ground_span whitespace-tolerant", ground_span("Furosemide  40 mg", _T_TEXT, 0)[1] == "WHITESPACE")
    check("norm_value frequency", norm_value("frequency", "twice daily") == "bid" and norm_value("frequency", "Q6H") == "q6h")
    check("value_in_text route alias", value_in_text("route", "po", "take by mouth daily"))
    # ---- issue: temporal anchoring keeps uncertainty ----
    d0 = date(2150, 1, 10)
    t = parse_time_expression("3 days prior to admission", "HPI", "DS", d0, "2149-06-01")
    check("'3 days prior to admission' -> BOUNDED [prev discharge-3, discharge-3], not anchored to the earliest note",
          t["precision"] == "BOUNDED" and t["basis"] == "CONSERVATIVE_BOUND" and t["lb"] == date(2149, 5, 29) and t["ub"] == date(2150, 1, 7))
    t = parse_time_expression("3 days prior to admission", "HPI", "DS", d0, None)
    check("first admission: no lower bound invented", t["lb"] is None and t["ub"] == date(2150, 1, 7))
    t = parse_time_expression("2 weeks ago", "FINDINGS", "RR", d0, None)
    check("'2 weeks ago' in radiology -> APPROXIMATE window, not a single day", t["precision"] == "APPROXIMATE" and t["lb"] == date(2149, 12, 23) and t["ub"] == date(2149, 12, 31))
    check("'3 days ago' in radiology -> DAY computed from the exam time", parse_time_expression("3 days ago", "FINDINGS", "RR", d0, None)["lb"] == date(2150, 1, 7))
    t = parse_time_expression("on HD3", "COURSE", "DS", d0, "2149-06-01")
    check("'on HD3' -> ENCOUNTER interval [previous discharge, discharge]", t["precision"] == "ENCOUNTER" and t["lb"] == "2149-06-01" and t["ub"] == d0)
    check("redacted phrase -> UNKNOWN", parse_time_expression("in ___", "PMH", "DS", d0, None)["precision"] == "UNKNOWN")
    check("explicit month-year -> MONTH", parse_time_expression("in March 2149", "HPI", "DS", d0, None)["precision"] == "MONTH")
    def _tf(**kw):
        base = {"document_time": "2150-01-10 10:00:00", "encounter_id": "T0:N1", "note_type": "RR", "assertion": "AFFIRMED", "time_expression": None,
                "span_start": None, "extraction_method": "test", "section": "FINDINGS", "note_id": _T_ID}
        return normalize_fact_time({**base, **kw})
    check("radiology finding -> DAY at exam (NOTE_TIMESTAMP)", _tf()["time_basis"] == "NOTE_TIMESTAMP")
    check("history mentioned in a radiology report -> UNKNOWN, not the exam date", _tf(assertion="HISTORICAL")["time_precision"] == "UNKNOWN")
    check("radiology indication -> present by exam date, onset unknown", _tf(section="INDICATION")["time_basis"] == "DOCUMENTED_AS_PRESENT" and _tf(section="INDICATION")["time_lb"] is None)
    check("history with an admission phrase is not dated to the admission", _tf(note_type="DS", section="PMH", assertion="HISTORICAL", time_expression="on admission")["time_precision"] == "UNKNOWN")
    check("discharge diagnosis -> present by discharge (no previous-discharge lower bound)",
          _tf(note_type="DS", section="DIAGNOSES")["time_basis"] == "DOCUMENTED_AS_PRESENT" and _tf(note_type="DS", section="DIAGNOSES")["time_lb"] is None)
    check("proven_before uses bounds", proven_before({"time_ub": "2150-01-01", "time_lb": None, "time_precision": "BOUNDED"},
                                                      {"time_lb": "2150-01-05", "time_ub": "2150-01-09", "time_precision": "ENCOUNTER"}))
    check("no BEFORE edge without bounds", not proven_before({"time_ub": None, "time_lb": None, "time_precision": "UNKNOWN"},
                                                            {"time_lb": "2150-01-05", "time_ub": "2150-01-05", "time_precision": "DAY"}))
    # ---- issue: consolidation must not leak later documentation into an earlier view ----
    def _m(fid, note, avail, strength, concept="metoprolol", et="MEDICATION", assertion="HISTORICAL", action="CONTINUED", ind=None, enc="T9:H1"):
        attrs = {"strength": {"value": strength, "status": "DOCUMENTED"}} if strength else {}
        if ind:
            attrs["indication"] = {"value": ind, "status": "DOCUMENTED"}
        return {"fact_id": fid, "patient_id": "T9", "note_id": note, "encounter_id": enc, "section": "PMH", "note_type": "DS", "event_type": et,
                "concept": concept, "normalized_concept": normalize_concept(concept), "assertion": assertion, "experiencer": "PATIENT",
                "action": action, "attributes": attrs, "flags": [], "evidence": "x", "span_start": 0, "span_end": 1, "available_at": avail,
                "extraction_method": "test", "review_flags": [], "event_start": None, "event_end": None, "time_precision": "UNKNOWN",
                "time_basis": "UNKNOWN", "time_anchor": None, "time_lb": None, "time_ub": None}
    # two notes of one admission: the second (e.g. the discharge summary) becomes available after the cutoff
    _mentions = [_m("F900001", "N2022", "2022-03-01 00:00:00", "25 mg"), _m("F900002", "N2025", "2025-03-01 00:00:00", "50 mg")]
    _snapshot = json.dumps(_mentions, sort_keys=True)
    _glob, _ = build_view(_mentions)
    _asof, _ = build_view([m for m in _mentions if str(m["available_at"]) < "2023-01-01"])
    check("global view merges both notes of the admission (expected for whole-record display)",
          len(_glob) == 1 and _glob[0]["attributes"]["strength"]["status"] == "CONFLICTING" and len(_glob[0]["note_ids"]) == 2)
    check("first-mention gate alone would leak: merged event 'available' in 2022 but complete only in 2025",
          str(_glob[0]["available_at"]) < "2023-01-01" <= _glob[0]["complete_at"])
    check("as-of-2023 view contains only the 2022 mention and its attributes",
          len(_asof) == 1 and _asof[0]["attributes"]["strength"] == {"value": "25 mg", "status": "DOCUMENTED"} and _asof[0]["note_ids"] == ["N2022"])
    check("same event keeps the same id in both views", _glob[0]["ev_id"] == _asof[0]["ev_id"])
    check("building views never modifies the mentions", json.dumps(_mentions, sort_keys=True) == _snapshot)
    # ---- issue: relationship edges are labelled and never point to later documentation ----
    _rel = [_m("F900010", "N1", "2140-01-01 00:00:00", None, concept="hypertension", et="PROBLEM", action="OBSERVED", enc="T9:H1"),
            _m("F900011", "N2", "2141-01-01 00:00:00", "25 mg", assertion="AFFIRMED", ind="hypertension", enc="T9:H2"),
            _m("F900012", "N3", "2142-01-01 00:00:00", None, concept="hypertension", et="PROBLEM", action="DIAGNOSED", enc="T9:H3")]
    _ev, _ed = build_view(_rel)
    _tr = _ed[_ed.type == "TREATS"]
    check("TREATS without a same-note problem -> inferred target, the earlier problem, never the later one",
          len(_tr) == 1 and _tr.basis.iloc[0] == "DOCUMENTED_RELATION_INFERRED_TARGET" and _tr.dst.iloc[0].endswith("E900010"))
    _ev2, _ed2 = build_view(_rel + [_m("F900013", "N2", "2141-01-01 00:00:00", None, concept="hypertension", et="PROBLEM", action="OBSERVED", enc="T9:H2")])
    check("TREATS with the problem documented in the same note -> DOCUMENTED", set(_ed2[_ed2.type == "TREATS"].basis) == {"DOCUMENTED"})
    check("SAME_EPISODE / REDOCUMENTED_LATER labelled HEURISTIC, BEFORE labelled TEMPORAL_DERIVED",
          set(EDGES[EDGES.type.isin(["SAME_EPISODE", "REDOCUMENTED_LATER"])].basis) <= {"HEURISTIC"} and set(EDGES[EDGES.type == "BEFORE"].basis) <= {"TEMPORAL_DERIVED"})
    # ---- issue: a medication/lab attribute must belong to its own mention, not just appear in the sentence ----
    _S = "Lisinopril was stopped, and amlodipine 5 mg was started."
    f = _vf(_S, "MEDICATION", "Lisinopril", "AFFIRMED", "STOPPED", attributes={"strength": "5 mg"})
    check("reviewer case: amlodipine's 5 mg given to lisinopril -> rejected (belongs to other mention); fact itself kept",
          _accepted(f) and f["attributes"]["strength"]["status"] == "EXTRACTION_FAILURE" and f["attributes"]["strength"]["value"] is None
          and f["attributes"]["strength"]["rejected_because"] == "value_belongs_to_other_mention")
    f = _vf(_S, "MEDICATION", "amlodipine", "AFFIRMED", "STARTED", attributes={"strength": "5 mg"})
    check("amlodipine 5 mg in the same sentence -> DOCUMENTED", _accepted(f) and f["attributes"]["strength"] == {"value": "5 mg", "status": "DOCUMENTED"})
    check("brand name in brackets is the same drug, not a boundary ('Metformin (Glucophage) 500 mg PO BID')",
          all(v["status"] == "DOCUMENTED" for v in validate_fact({"evidence": "Metformin (Glucophage) 500 mg PO BID", "event_type": "MEDICATION",
              "concept": "Metformin", "assertion": "AFFIRMED", "action": "CONTINUED", "attributes": {"strength": "500 mg", "frequency": "BID", "route": "PO"}},
              {**_tch, "start": 0, "end": len(_T_TEXT)}, "test")[0]["attributes"].values() if v["status"] != "NOT_DOCUMENTED"))
    f = _vf("Started 5 mg of amlodipine.", "MEDICATION", "amlodipine", "AFFIRMED", "STARTED", attributes={"strength": "5 mg"})
    check("attribute written before the drug ('5 mg of amlodipine') -> DOCUMENTED", f["attributes"]["strength"]["status"] == "DOCUMENTED")
    f = _vf("Eplerenone was stopped and Zzzlimab 25 mg was started.", "MEDICATION", "Eplerenone", "AFFIRMED", "STOPPED",
            siblings=["Eplerenone", "Zzzlimab"], attributes={"strength": "25 mg"})
    check("drug missing from the lexicon still bounds attributes (via the chunk's other extracted concepts)",
          f["attributes"]["strength"]["rejected_because"] == "value_belongs_to_other_mention")
    check("lab value of another analyte rejected ('Hgb 8.5, Cr 1.2': Hgb=1.2), own value accepted",
          _vf("Hgb 8.5, Cr 1.2.", "INVESTIGATION", "Hgb", "AFFIRMED", "RESULTED", attributes={"value": "1.2"})["attributes"]["value"]["status"] == "EXTRACTION_FAILURE"
          and _vf("Hgb 8.5, Cr 1.2.", "INVESTIGATION", "Hgb", "AFFIRMED", "RESULTED", attributes={"value": "8.5"})["attributes"]["value"]["status"] == "DOCUMENTED")
    # ---- issue: a time phrase must be written in the source AND attached to this fact before it is normalised ----
    f = _vf(_S, "MEDICATION", "Lisinopril", "AFFIRMED", "STOPPED", time_expression="2 months ago")
    f["fact_id"] = "F999990"
    check("reviewer case: invented '2 months ago' removed before normalisation",
          _accepted(f) and f["time_expression"] is None and f["time_expression_rejected"]["why"] == "time_expression_not_in_source")
    check("...and the fact's time falls back to UNKNOWN (no chronology created)", normalize_fact_time(f)["time_precision"] == "UNKNOWN")
    _S2 = "Metoprolol was stopped 2 weeks ago, and aspirin 81 mg was started."
    f = _vf(_S2, "MEDICATION", "aspirin", "AFFIRMED", "STARTED", time_expression="2 weeks ago")
    check("phrase belonging to another drug in the sentence is not attached",
          f["time_expression"] is None and f["time_expression_rejected"]["why"] == "time_expression_not_attached_to_this_fact")
    check("phrase in the drug's own clause is kept", _vf(_S2, "MEDICATION", "Metoprolol", "AFFIRMED", "STOPPED", time_expression="2 weeks ago")["time_expression"] == "2 weeks ago")
    f = _vf(_S2, "MEDICATION", "aspirin", "AFFIRMED", "STARTED"); f["fact_id"] = "F999991"
    check("fallback never borrows another event's phrase from the same sentence", normalize_fact_time(f)["time_expression_used"] is None)
    f = _vf(_S2, "MEDICATION", "Metoprolol", "AFFIRMED", "STOPPED"); f["fact_id"] = "F999992"
    check("fallback still finds a phrase in the fact's own clause", normalize_fact_time(f)["time_expression_used"] == "2 weeks ago")
    check("fronted phrase in a concept-free preceding clause attaches ('Two days prior to admission, he developed cough')",
          _vf("Two days prior to admission, he developed cough.", "SYMPTOM", "cough", "AFFIRMED", "OBSERVED",
              time_expression="Two days prior to admission")["time_expression"] == "Two days prior to admission")
    check("stated phrase kept ('held given melena 3 days prior to admission')",
          _vf("Apixaban was held given melena 3 days prior to admission.", "MEDICATION", "Apixaban", "AFFIRMED", "HELD",
              time_expression="3 days prior to admission")["time_expression"] == "3 days prior to admission")
    # ---- issue: separate encounters are never merged into one event ----
    def _c(fid, note, enc, avail, assertion="AFFIRMED", concept="cough", et="SYMPTOM"):
        return {**_m(fid, note, avail, None, concept=concept, et=et, assertion=assertion, action="OBSERVED", enc=enc), "section": "HPI"}
    _cough = [_c("F900101", "N2021", "T9:H1", "2021-05-01 00:00:00"), _c("F900102", "N2024", "T9:H2", "2024-05-01 00:00:00")]
    _ev, _ed = build_view(_cough)
    check("reviewer case: undated cough in 2021 and 2024 -> two events, linked REDOCUMENTED_LATER (heuristic), not merged",
          len(_ev) == 2 and list(zip(_ed.type, _ed.basis)) == [("REDOCUMENTED_LATER", "HEURISTIC")] and all(len(e["encounter_ids"]) == 1 for e in _ev))
    _ev, _ = build_view([_c("F900103", "N1a", "T9:H1", "2021-05-01 00:00:00"), _c("F900104", "N1b", "T9:H1", "2021-05-03 00:00:00")])
    check("two notes of the SAME admission describing the cough -> one event", len(_ev) == 1 and len(_ev[0]["note_ids"]) == 2)
    _ev, _ed = build_view([_c("F900105", "N1", "T9:H1", "2021-05-01 00:00:00", "HISTORICAL", "hypertension", "PROBLEM"),
                           _c("F900106", "N2", "T9:H2", "2024-05-01 00:00:00", "HISTORICAL", "hypertension", "PROBLEM")])
    check("copy-forward history at two admissions -> two events + REDOCUMENTED_LATER", len(_ev) == 2 and "REDOCUMENTED_LATER" in set(_ed.type))
    check("undated events get no episode (undetermined), no SAME_EPISODE edge", all(e["episode_id"] is None for e in _ev) and "SAME_EPISODE" not in set(_ed.type))
    # ---- issue: strict verifier label parsing + claim checks ----
    check("verifier label: UNSUPPORTED / NOT SUPPORTED / prose -> INSUFFICIENT",
          [parse_verifier_label(x) for x in ("UNSUPPORTED", "NOT SUPPORTED", "Not supported.", "It is supported", "")] == ["INSUFFICIENT"] * 5)
    check("verifier label: exact labels (with punctuation/case) parsed",
          [parse_verifier_label(x) for x in ("SUPPORTED", "Supported.", " contradicted\n", "INSUFFICIENT")] == ["SUPPORTED", "SUPPORTED", "CONTRADICTED", "INSUFFICIENT"])
    _ev = {"normalized_concept": "apixaban", "concept": "Apixaban", "assertion": "AFFIRMED", "event_type": "MEDICATION", "action": "HELD", "reason": "melena"}
    _em = {"E1": {"text": "[E1] on/before 2150-01-02 | MEDICATION | Apixaban | HELD | reason: melena | strength not documented", "event": _ev}}
    check("claim check: supported claim passes", verify_claim({"text": "Apixaban was held on or before 2150-01-02 because of melena.", "evidence_ids": ["E1"]}, _em)[0])
    check("claim check: invented number fails", "number_not_in_evidence:5" in verify_claim({"text": "Apixaban 5 mg was held.", "evidence_ids": ["E1"]}, _em)[1])
    check("claim check: invented date fails", any(r.startswith("date_not_in_evidence") for r in verify_claim({"text": "Apixaban was held on 2150-03-01.", "evidence_ids": ["E1"]}, _em)[1]))
    check("claim check: held drug stated as current fails", "stopped_medication_stated_as_current" in verify_claim({"text": "She is currently taking apixaban.", "evidence_ids": ["E1"]}, _em)[1])
    check("claim check: held drug stated as started fails", "medication_action_contradicts_evidence" in verify_claim({"text": "Apixaban was started.", "evidence_ids": ["E1"]}, _em)[1])
    check("claim check: missing citation fails", verify_claim({"text": "Apixaban was held.", "evidence_ids": ["E9"]}, _em)[1] == ["no_valid_citation"])
    _ev2 = {"normalized_concept": "pneumonia", "concept": "pneumonia", "assertion": "POSSIBLE", "event_type": "PROBLEM", "action": "OBSERVED", "reason": None}
    _em2 = {"E2": {"text": "[E2] 2150-01-01 | PROBLEM | pneumonia | OBSERVED | POSSIBLE", "event": _ev2}}
    check("claim check: dropped uncertainty fails", "uncertainty_dropped" in verify_claim({"text": "She had pneumonia.", "evidence_ids": ["E2"]}, _em2)[1])
    check("claim check: hedged statement passes", verify_claim({"text": "Pneumonia was possible.", "evidence_ids": ["E2"]}, _em2)[0])
    check("JSON parser tolerates fences and trailing commas", parse_json_obj('```json\n{"facts": [{"a": 1},]}\n```') == {"facts": [{"a": 1}]})
    check("query facets parsed", parse_query("warfarin type:MEDICATION missing:dose") == ({"type": "MEDICATION", "missing": "dose"}, "warfarin"))
finally:
    for _dct in (NOTE_TEXT, NOTE_AVAIL, NOTE_CHART, NOTE_TYPE, NOTE_PATIENT, SECTION_SPANS):
        _dct.pop(_T_ID, None)

# ---- integrity checks on the real run (assertions; nothing printed from the notes) ----
check("every accepted fact belongs to its note's patient and has a verified span",
      all(f["patient_id"] == NOTE_PATIENT[f["note_id"]] and f["span_start"] is not None and not f["quarantine"] for f in FACTS))
check("no quarantined fact reached the event graph", not ({m for e in EVENTS for m in e["mention_ids"]} & {q["fact_id"] for q in QUARANTINE}))
check("no UNKNOWN time carries a date", not any(f.get("time_precision") == "UNKNOWN" and (f.get("time_lb") or f.get("time_ub")) for f in FACTS))
check("EXACT spans reproduce evidence (LLM facts)", VALIDATION["exact_span_text_mismatches"] == 0)
check("no graph edge crosses patients", GRAPH_CHECKS["edges_crossing_patients"] == 0)
check("no relation edge points to later documentation", GRAPH_CHECKS["relation_edges_pointing_to_later_documentation"] == 0)
check("no BEFORE cycles", GRAPH_CHECKS["before_cycles"] == 0)
check("no event merges mentions from different encounters", GRAPH_CHECKS["events_spanning_more_than_one_encounter"] == 0)
check("every kept time phrase is written in its fact's evidence sentence",
      all(f["extraction_method"] == "regex_lab" or not f.get("time_expression") or
          find_phrase(sentence_around(NOTE_TEXT[f["note_id"]], f["span_start"], f["span_end"]), f["time_expression"]) for f in FACTS))
_gate_ok = True
for c in SUMMARY_CASES[:5]:
    for e in retrieve(c["patient_id"], "medications problems", cutoff=c["cutoff"], k=50):
        _gate_ok &= e["patient_id"] == c["patient_id"] and event_is_before(e, c["cutoff"])
check("retrieval: patient isolation and mention-level cutoff hold for summary cases", _gate_ok)
_enc = ENCOUNTERS[(ENCOUNTERS.n_discharge > 0)].groupby("patient_id").filter(lambda g: len(g) >= 2)
if len(_enc):
    _r = _enc.sort_values("first_note_time").groupby("patient_id").tail(1).iloc[0]
    _res, _tr = retrieve(_r.patient_id, f"encounter:{_r.encounter_id} history", return_trace=True)
    check("encounter facet sets the encounter cutoff", _tr["cutoff"] == str(ENC_INFO[_r.encounter_id]["first_note_time"]))
check("summary evidence: same patient, every mention available before the cutoff",
      all(v["event"]["patient_id"] == c["patient_id"] and event_is_before(v["event"], c["cutoff"])
          for c in SUMMARY_CASES for v in EVIDENCE[c["case_id"]][1].values()))
# How many events would the old first-mention gate have leaked for the summary cases? (counts only)
LEAK_PREVENTED = {"global_events_first_available_before_cutoff_but_containing_later_mentions":
                  int(sum(1 for c in SUMMARY_CASES for e in GLOBAL_VIEW.patient_events(c["patient_id"])
                          if str(e["available_at"]) < c["cutoff"] <= str(e["complete_at"])))}
print("leakage that the as-of views prevent (summary cases):", LEAK_PREVENTED)

TESTS = pd.DataFrame(TEST_RESULTS)
TESTS.to_csv(RESULTS_DIR / "software_tests.csv", index=False)
print(f"software tests: {int(TESTS.passed.sum())}/{len(TESTS)} passed")
if not TESTS.passed.all():
    print(TESTS[~TESTS.passed].to_string(index=False))

# %% [markdown]
# ## 20. Processing summary (aggregate; safe to report)
#
# Counts only. Failed records are listed by note ID (no text) so they can be re-run or inspected locally.

# %%
STEP_TIMES = {k: v.get("seconds") for k, v in STORE.manifest.items()}
PROCESSING_SUMMARY = {
    "cohort": {k: COHORT_STATS[k] for k in ("source", "patients", "notes", "by_type", "split_patients", "notes_without_hadm_id")},
    "encounters": {"total": len(ENCOUNTERS), "with_discharge_summary": int((ENCOUNTERS.n_discharge > 0).sum()),
                   "patients_with_2plus_admissions_in_cohort": int((ENCOUNTERS[ENCOUNTERS.n_discharge > 0].groupby("patient_id").size() >= 2).sum())},
    "preprocessing": {k: PREP_STATS[k] for k in ("sentences", "copied_forward_fraction", "lab_lines", "chunks_for_llm", "chunk_chars_mean")},
    "extraction": {k: VALIDATION[k] for k in ("chunk_status", "notes_by_llm_status", "facts_total", "facts_by_method", "facts_by_type",
                                              "span_status", "medication_facts", "values_rejected_not_in_source",
                                              "values_rejected_belong_to_other_mention", "time_phrases_kept", "time_phrases_removed", "facts_quarantined",
                                              "quarantine_reasons", "quarantine_rate_llm_facts", "sec_per_chunk_mean")},
    "future_leakage_prevented": LEAK_PREVENTED,
    "failed_records": {"failed_or_partial_notes": len(VALIDATION["failed_or_partial_note_ids"]),
                       "chunk_errors": CHUNK_STATUS[CHUNK_STATUS.status == "error"].error.fillna("").str[:80].value_counts().head(5).to_dict()},
    "temporal": TEMPORAL_STATS, "graph": GRAPH_CHECKS, "retrieval_stages": RETRIEVAL_STAGES,
    "summaries": {"cases": len(SUMMARY_CASES), "generation": GEN_INFO, "statuses": dict(Counter(g["status"] for g in GENERATIONS)), "verification": VERIFY_STATS},
    "software_tests": f"{int(TESTS.passed.sum())}/{len(TESTS)} passed", "step_seconds": STEP_TIMES,
}
(RESULTS_DIR / "processing_summary.json").write_text(json.dumps(PROCESSING_SUMMARY, indent=1, default=str))
print(json.dumps(PROCESSING_SUMMARY, indent=1, default=str))

# %% [markdown]
# ## 21. Demonstration on one patient with several admissions
#
# The demo patient is the held-out (test-split) patient with the most admissions in the cohort (§18). The ten items below are produced from that patient's real records. With `DISPLAY_LEVEL="structured"` the tables show identifiers, categories, normalised concepts, dates, attribute statuses and verification outcomes, but **no source quotes and no summary sentences**; switch to `"full"` only for private local review. Nothing here is a metric: they are the system's outputs on one patient, for inspection.

# %%
NOTE_PROCESSING["quarantined"] = NOTE_PROCESSING.note_id.map(Counter(q["note_id"] for q in QUARANTINE)).fillna(0).astype(int)
DEMO = {}
if DEMO_PID is None:
    print("No patient with ≥ 2 admissions that have discharge summaries in this cohort; demonstration skipped.")
else:
    P = DEMO_PID
    pev = [e for e in EVENTS if e["patient_id"] == P]
    pf = [f for f in FACTS if f["patient_id"] == P]
    print(f"Demo patient {P} (split: {NOTES[NOTES.patient_id == P].split.iloc[0]})\n")

    print("(1) Encounters and source notes")
    enc_tab = ENCOUNTERS[ENCOUNTERS.patient_id == P][["encounter_id", "encounter_index", "n_notes", "n_discharge", "first_note_time", "discharge_time"]]
    show(enc_tab)
    DEMO["encounters"] = len(enc_tab)

    print("\n(2) Processing status per note (successful vs failed records)")
    np_tab = NOTE_PROCESSING[NOTE_PROCESSING.patient_id == P].merge(NOTES[["note_id", "encounter_id", "charttime"]], on="note_id")
    show(np_tab[["note_id", "note_type", "encounter_id", "charttime", "llm_status", "facts", "quarantined"]])
    pq = [q for q in QUARANTINE if q["patient_id"] == P]
    print(f"{len(pq)} extracted facts quarantined for review (not used downstream); reasons: "
          f"{dict(Counter(r.split('_source_says')[0] for q in pq for r in q['quarantine']).most_common())}")
    DEMO["quarantined_facts"] = len(pq)
    DEMO["notes_by_status"] = np_tab.llm_status.value_counts().to_dict()

    print("\n(3) Atomic facts with provenance (sample of 15; evidence quote hidden unless DISPLAY_LEVEL='full')")
    ft = pd.DataFrame([{"fact_id": f["fact_id"], "note_id": f["note_id"], "section": f["section"], "type": f["event_type"], "concept": f["normalized_concept"],
                        "assertion": f["assertion"], "action": f["action"], "span": f"{f['span_start']}–{f['span_end']}", "span_status": f["span_status"],
                        "method": f["extraction_method"], "evidence": f["evidence"]} for f in pf])
    if len(ft):
        show(ft.groupby("type", group_keys=False).head(3).head(15), text_cols=("evidence",))
    DEMO["facts"] = len(pf); DEMO["facts_by_type"] = dict(Counter(f["event_type"] for f in pf))

    print("\n(4) Medication metadata and missingness (every slot has a status)")
    mt = pd.DataFrame([{"event": e["short_id"], "drug": e["normalized_concept"], "action": e["action"], "when": fmt_when(e),
                        **{s: (e["attributes"].get(s, {}).get("value") if e["attributes"].get(s, {}).get("status") == "DOCUMENTED"
                               else e["attributes"].get(s, {}).get("status", "NOT_DOCUMENTED")) for s in ("strength", "dose", "frequency", "route", "indication")},
                        "sources": len(e["note_ids"])} for e in pev if e["event_type"] == "MEDICATION"])
    if len(mt):
        show(mt.sort_values("when").head(25))
    DEMO["medication_events"] = len(mt)
    DEMO["medication_slot_status"] = {s: dict(Counter(e["attributes"].get(s, {}).get("status", "NOT_DOCUMENTED") for e in pev if e["event_type"] == "MEDICATION"))
                                      for s in ("strength", "dose", "frequency", "route")}

    print("\n(5) Temporal normalisation: precision and basis of this patient's event times (uncertainty kept; unknown times are never dated)")
    tp = pd.DataFrame([{"precision": e["time_precision"], "basis": e["time_basis"]} for e in pev])
    show(tp.value_counts().rename("events").reset_index())
    ex_tab = pd.DataFrame([{"event": e["short_id"], "concept": e["normalized_concept"], "precision": e["time_precision"], "basis": e["time_basis"],
                            "lower": e["time_lb"], "upper": e["time_ub"], "shown_as": fmt_when(e)} for e in pev])
    ex_tab = ex_tab.groupby("basis", group_keys=False).head(2) if len(ex_tab) else ex_tab
    show(ex_tab)
    DEMO["time_precision"] = tp.precision.value_counts().to_dict(); DEMO["time_basis"] = tp.basis.value_counts().to_dict()

    print("\n(6) Temporal patient graph: edges for this patient, by how each relationship was established")
    pids = {e["ev_id"] for e in pev}
    pe = EDGES[EDGES.src.isin(pids)]
    show(pe.groupby(["type", "basis"]).size().rename("edges").reset_index())
    rel = pd.concat([pe[pe.type.isin(["TREATS", "STOPPED_DUE_TO"])], pe[pe.type.isin(["BEFORE", "OVERLAPS"])].head(6)]).head(12)
    show(pd.DataFrame([{"from": f"{EV_BY_ID[r.src]['short_id']} {EV_BY_ID[r.src]['normalized_concept']}", "edge": r.type, "basis": r.basis,
                        "to": f"{EV_BY_ID[r.dst]['short_id']} {EV_BY_ID[r.dst]['normalized_concept']}", "note": r.note_id} for r in rel.itertuples()]))
    print("Only DOCUMENTED relationships are clinical statements; TEMPORAL_DERIVED and HEURISTIC edges are ordering/grouping aids.")
    DEMO["edges_by_type_and_basis"] = {f"{t}/{b}": int(n) for (t, b), n in pe.groupby(["type", "basis"]).size().items()}

    print("\n(7) Search over the longitudinal record")
    last_enc = enc_tab[enc_tab.n_discharge > 0].sort_values("first_note_time").encounter_id.iloc[-1]
    first_med = next((e["normalized_concept"] for e in pev if e["event_type"] == "MEDICATION"), "medication")
    DEMO_QUERIES = [("free-text question", "why was the patient short of breath and what was done"),
                    ("one drug's history (concept facet)", f'concept:"{first_med}" dose frequency changes'),
                    ("stopped or held medications", "type:MEDICATION status:STOPPED medication stopped"),
                    ("held medications", "type:MEDICATION status:HELD medication held"),
                    ("medications with a missing strength", "type:MEDICATION missing:strength"),
                    ("abnormal investigations", "type:INVESTIGATION flag:abnormal latest results"),
                    ("history before the last admission (cutoff)", f"encounter:{last_enc} problems and medications"),
                    ("conflicting attributes", "conflict:any")]
    DEMO["searches"] = {}
    for label, q in DEMO_QUERIES:
        print(f"\n— {label}: {q}")
        r = search(P, q, k=5)
        DEMO["searches"][label] = len(r)

    print("\n(8) Chronological timeline (undated events drawn in a separate column)")
    TL = timeline_table(P)
    show(TL[["id", "when", "precision", "basis", "type", "concept", "action", "attributes", "missing", "related"]].head(30))
    undated = TL[TL.precision == "UNKNOWN"] if len(TL) else TL
    print(f"{len(TL)} timeline rows; {len(undated)} undated events are listed separately and not placed on a date.")
    fig = plot_timeline(P, path=RESTRICTED_DIR / f"timeline_{P}.png"); plt.show() if DISPLAY_LEVEL != "aggregate" else plt.close(fig)
    DEMO["timeline_rows"] = len(TL); DEMO["undated_events"] = len(undated)

    demo_case = next((c for c in SUMMARY_CASES if c["patient_id"] == P), None)
    for item, aud in (("(9) Doctor summary", "doctor"), ("(10) Patient summary", "patient")):
        print(f"\n{item} — {aud}-facing; every delivered claim passed automated claim checking, which is not clinical verification "
              f"(text shown only with DISPLAY_LEVEL='full')")
        if demo_case is None or not GENERATIONS:
            print("not generated in this run (needs the LLM)"); continue
        fs = final_summary(demo_case["case_id"], aud)
        allc = VER[(VER.case_id == demo_case["case_id"]) & (VER.audience == aud)]
        vt = allc.assign(reasons=allc.det_reasons.map(lambda r: ",".join(x.split(":")[0] for x in r)))[["claim_idx", "stage", "evidence_ids", "det_ok", "judge", "supported", "reasons", "text"]]
        show(vt, text_cols=("text",))
        if DISPLAY_LEVEL == "full":
            print("\nDelivered summary:\n" + "\n".join(f"• {t}  [{', '.join(ids)}]" for t, ids in zip(fs.text, fs.evidence_ids)))
        DEMO[f"{aud}_claims_delivered"] = len(fs); DEMO[f"{aud}_claims_generated"] = int((allc.stage == "original").sum())
    if demo_case is not None and GENERATIONS:
        conf = cross_summary_check(demo_case["case_id"])
        print(f"\nCross-summary consistency: {len(conf)} concept(s) with opposite polarity between doctor and patient summaries {conf if DISPLAY_LEVEL != 'aggregate' else ''}")
        DEMO["cross_summary_conflicts"] = len(conf)
        DEMO["evidence_items"] = len(EVIDENCE[demo_case["case_id"]][1]); DEMO["cutoff"] = demo_case["cutoff"]
(RESULTS_DIR / "demonstration_counts.json").write_text(json.dumps(DEMO, indent=1, default=str))

# %% [markdown]
# ## 22. Model and configuration table (recorded at run time)
#
# Values come from the loaded objects, not from documentation. EviTime is **inference-only**: no weights are trained or fine-tuned, so training batch size, learning rate, optimizer, epochs and loss are not applicable.

# %%
def _row(component, model, role, **kw):
    return {"component": component, "model / method": model, "role": role, **kw}

MODEL_TABLE = [
    _row("A. Preprocessing", "rule-based (regex section whitelist, sentence splitter)", "sections, sentences, copy-forward, chunks",
         settings=f"chunk_max_chars={CONFIG['chunk_max_chars']}; skipped sections={CONFIG['skip_sections_for_llm']}"),
    _row("B. Fact extraction", EXTRACTION_INFO.get("model_id") or EXTRACTION_INFO.get("extractor"), "schema-guided atomic fact extraction (3-shot)",
         settings=json.dumps({k: EXTRACTION_INFO.get(k) for k in ("parameters_billion", "dtype", "quantization", "tokenizer", "max_position_embeddings",
                              "batch_size", "extract_max_new_tokens", "prompt_tokens_mean", "decoding", "gpu_memory_after_load_gb") if k in EXTRACTION_INFO})),
    _row("B'. Lab tables", "deterministic parser (regex)", "INVESTIGATION facts from MIMIC lab panels", settings="exact spans; unit NOT_DOCUMENTED"),
    _row("C. Normalisation", "clinical lexicon (~250 concepts) + fuzzy match ≥0.9", "concept, frequency, route normalisation", settings="no UMLS licence needed"),
    _row("B''. Source checks", "deterministic cue rules (check_semantics)", "span, concept, negation, hedging, family, medication action vs. evidence",
         settings="failures quarantined; attributes and time phrases must belong to their own mention"),
    _row("D. Temporal", "LLM-quoted phrase + deterministic rules", "interval + precision + basis (EXPLICIT_DATE … CONSERVATIVE_BOUND … UNKNOWN)",
         settings="admission start never assumed; history never dated from the note"),
    _row("E. Graph", "NetworkX MultiDiGraph; edges labelled DOCUMENTED / TEMPORAL_DERIVED / HEURISTIC", "encounter-scoped events; BEFORE/OVERLAPS/SAME_EPISODE/REDOCUMENTED_LATER/TREATS/STOPPED_DUE_TO/SUPPORTED_BY",
         settings=f"episode_gap_days={CONFIG['episode_gap_days']}"),
    _row("F. Event store", "pandas table + EventView (concept index, adjacency); as-of views per patient/cutoff", "metadata filters, time-safe views",
         settings="views rebuilt from mentions available before the cutoff"),
    _row("G. Sparse retrieval", "BM25", "lexical ranking", settings=f"k1={CONFIG['bm25_k1']}, b={CONFIG['bm25_b']}, depth={CONFIG['fusion_depth']}"),
    _row("G. Dense retrieval", ENCODER.info["model_id"] if ENCODER else f"{CONFIG['embed_model_id']} (NOT LOADED)", "event embeddings",
         settings=json.dumps(ENCODER.info) if ENCODER else "stage disabled in this run"),
    _row("G. Fusion", "weighted RRF", "BM25 + dense + recency", settings=f"k={CONFIG['rrf_k']}; weights 1/1/{CONFIG['recency_weight']}"),
    _row("G. Reranking", RERANKER.info["model_id"] if RERANKER else f"{CONFIG['rerank_model_id']} (NOT LOADED)", "cross-encoder",
         settings=json.dumps(RERANKER.info) if RERANKER else "stage disabled in this run"),
    _row("G. Graph expansion", "1-hop over SAME_EPISODE/TREATS/STOPPED_DUE_TO", "adds related events",
         settings=f"max_extra={CONFIG['graph_max_extra']}, decay={CONFIG['graph_decay']}, final_k={CONFIG['final_k']}"),
    _row("I/J. Summaries", GEN_INFO.get("model") or "not run", "doctor + patient summaries from one evidence set",
         settings=f"evidence budget={CONFIG['summary_evidence_token_budget']} tok; max_new={CONFIG['doctor_max_new_tokens']}/{CONFIG['patient_max_new_tokens']}; greedy"),
    _row("K. Claim checking", "deterministic gates + same-model LLM judge (strict label parsing)", "automated claim checking (prototype); repair once",
         settings=f"judge={CONFIG['enable_llm_verifier']}, repair={CONFIG['enable_repair']}"),
]
MODEL_TABLE = pd.DataFrame(MODEL_TABLE)
MODEL_TABLE.to_csv(RESULTS_DIR / "model_configuration_table.csv", index=False)
ENV_RECORD = {**ENV, "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__, "pandas": pd.__version__,
              "training": "none (inference only)", "code_version": CODE_VERSION, "prompt_sha256": PROMPT_HASH}
(RESULTS_DIR / "environment.json").write_text(json.dumps(ENV_RECORD, indent=1, default=str))
print(MODEL_TABLE.to_string(index=False, max_colwidth=90))

# %% [markdown]
# ## 23. Implementation status (generated from this run)

# %%
def _st(ok, ran_note="ran in this run", miss="not run in this run"):
    return "implemented · " + (ran_note if ok else miss)

STATUS_TABLE = pd.DataFrame([
    ("A. Preprocessing", _st(len(CHUNKS) > 0), f"{len(NOTES)} notes → {len(CHUNKS)} chunks"),
    ("B. Atomic fact extraction", _st(USE_LLM, "LLM", "rule extractor only (debug)"),
     f"{len(FACTS)} accepted facts, {len(QUARANTINE)} quarantined; chunk status {VALIDATION['chunk_status']}"),
    ("C. Medication metadata & missingness (attributes scoped to their own mention)", _st(VALIDATION["medication_facts"] > 0),
     f"{VALIDATION['medication_facts']} medication mentions; values rejected: {VALIDATION['values_rejected_not_in_source']} not in source, "
     f"{VALIDATION['values_rejected_belong_to_other_mention']} belonging to another mention"),
    ("D. Hybrid temporal normalisation (only grounded, attached phrases)", _st(len(TIMES) > 0),
     f"{json.dumps(TEMPORAL_STATS['basis'])}; phrases removed: {VALIDATION['time_phrases_removed']}"),
    ("E. Encounter-scoped events & temporal graph (heuristic graph; edges labelled by basis)", _st(len(EVENTS) > 0), json.dumps(GRAPH_CHECKS["edges_by_type_and_basis"])),
    ("F. Searchable event store + as-of views", _st(len(EVENT_STORE) > 0), f"{len(EVENT_STORE)} events; leakage prevented: {LEAK_PREVENTED}"),
    ("G. Hybrid RAG", _st(True), json.dumps(RETRIEVAL_STAGES)),
    ("H. Timeline visualisation", _st(DEMO_PID is not None), "table + plot; undated events separate"),
    ("I. Doctor summary", _st(bool(GENERATIONS)), f"{VERIFY_STATS.get('delivered_claims_by_audience', {}).get('doctor', 0)} verified claims"),
    ("J. Patient summary", _st(bool(GENERATIONS)), f"{VERIFY_STATS.get('delivered_claims_by_audience', {}).get('patient', 0)} verified claims"),
    ("K. Automated claim checking & repair (prototype)", _st(len(VER) > 0), json.dumps({k: VERIFY_STATS.get(k) for k in ('claims_generated', 'supported_before_repair', 'repaired_and_supported', 'removed_after_repair')})),
    ("Internal validation & software tests", _st(True), f"{int(TESTS.passed.sum())}/{len(TESTS)} tests passed"),
    ("Model-size comparison (§28)", "implemented · " + ("runs below" if RUN_MODEL_COMPARISON and USE_LLM else "switched off"),
     "label-free metrics always; gold-based P/R/F1 only when a human gold file exists"),
    ("Fine-tuning (§29)", "implemented · " + ("runs below" if RUN_FINETUNING and USE_LLM else "switched off"),
     "LoRA/QLoRA on the training split; before/after on the test split"),
    ("LLM-as-judge", "separate script evitime_llm_judge.py", "inputs exported in §27"),
], columns=["stage", "status", "this run"])
STATUS_TABLE.to_csv(RESULTS_DIR / "implementation_status.csv", index=False)
print(STATUS_TABLE.to_string(index=False, max_colwidth=110))

# %% [markdown]
# ## 24. Annotation package for the evaluation phase (restricted) and safe aggregate export
#
# **Annotation package** (written under `restricted/annotation_package/`, never exported): for the held-out test patients, every extracted mention with its note ID, offsets and evidence quote, the events, and every summary claim with its cited evidence; plus all quarantined facts with their reasons (so reviewers can also measure how often quarantine rejected correct facts); with blank label columns and the label definitions. Annotators with credentialed access label these locally; gold labels then enable the deferred metrics.
#
# **Safe export.** `evitime_results_aggregate.zip` contains only `results/` (counts, configuration, status tables, software tests). Before zipping, every results file is scanned for any source sentence of ≥ 40 characters; the export is refused if one is found.

# %%
ANN_DIR = RESTRICTED_DIR / "annotation_package"; ANN_DIR.mkdir(exist_ok=True)
test_pids = set(NOTES[NOTES.split == "test"].patient_id)
with open(ANN_DIR / "mentions_to_label.jsonl", "w", encoding="utf-8") as fh:
    for f in FACTS:
        if f["patient_id"] in test_pids:
            fh.write(json.dumps({**{k: f.get(k) for k in ("fact_id", "patient_id", "note_id", "section", "span_start", "span_end", "evidence", "event_type",
                                                          "normalized_concept", "assertion", "action", "attributes", "time_precision", "event_start", "event_end")},
                                 "label_correct": None, "label_corrected_fields": None}, default=str) + "\n")
with open(ANN_DIR / "quarantined_facts_to_review.jsonl", "w", encoding="utf-8") as fh:
    for q in QUARANTINE:
        fh.write(json.dumps({**{k: q.get(k) for k in ("fact_id", "patient_id", "note_id", "section", "evidence", "event_type", "concept",
                                                      "assertion", "action", "attributes", "quarantine")},
                             "label_actually_correct": None}, default=str) + "\n")
with open(ANN_DIR / "summary_claims_to_label.jsonl", "w", encoding="utf-8") as fh:
    for r in VER[VER.patient_id.isin(test_pids)].itertuples():
        emap = EVIDENCE[r.case_id][1]
        fh.write(json.dumps({"case_id": r.case_id, "audience": r.audience, "stage": r.stage, "claim": r.text, "evidence": [emap[i]["text"] for i in r.evidence_ids if i in emap],
                             "system_supported": bool(r.supported), "label_supported": None, "label_error_type": None}, default=str) + "\n")
(ANN_DIR / "LABELS.md").write_text("""Mention labels: label_correct ∈ {correct, partially_correct, wrong, not_a_fact}; label_corrected_fields lists fields to fix.
Claim labels: label_supported ∈ {supported, partially_supported, unsupported, contradicted}; label_error_type ∈ {hallucinated_value, wrong_time,
dropped_negation, dropped_uncertainty, wrong_patient, unsupported_causality, omission, other}. Missingness statuses as defined in §8.""")
(ANN_DIR / "events.jsonl").write_text("\n".join(json.dumps(e, default=str) for e in EVENTS if e["patient_id"] in test_pids))
print(f"annotation package: {sum(1 for f in FACTS if f['patient_id'] in test_pids)} mentions, {len(QUARANTINE)} quarantined facts, "
      f"{int(VER.patient_id.isin(test_pids).sum()) if len(VER) else 0} claims → {ANN_DIR} (restricted)")

def scan_for_note_text(paths, min_len=40):
    probes = {NOTE_TEXT[r.note_id][r.start:r.end] for r in SENTS.itertuples() if r.end - r.start >= min_len}
    hits = []
    for p in paths:
        content = Path(p).read_text(encoding="utf-8", errors="ignore")
        if any(s in content for s in probes):
            hits.append(str(p))
    return hits

def export_aggregate():
    """Zip results/ (aggregate files only) after scanning every file for source sentences; refuses if any is found.
    Called here and again at the end of the run (§30) so the comparison and fine-tuning results are included."""
    result_files = [p for p in RESULTS_DIR.rglob("*") if p.is_file() and p.suffix in (".json", ".csv", ".txt", ".md", ".png")]
    leaks = scan_for_note_text([p for p in result_files if p.suffix != ".png"])
    if leaks:
        print("EXPORT REFUSED: source text found in", leaks); return None
    export = RUN_DIR / "evitime_results_aggregate.zip"
    with zipfile.ZipFile(export, "w", zipfile.ZIP_DEFLATED) as z:
        for p in result_files:
            z.write(p, p.relative_to(RUN_DIR))
    print(f"aggregate export (no clinical text; {len(result_files)} files scanned): {export}")
    return export

EXPORT = export_aggregate()

# %% [markdown]
# ## 25. Limitations of this phase
#
# * **Accuracy needs human gold labels.** Without the gold files (§24, §28), the comparison and fine-tuning sections report label-free quality metrics (grounding, contradiction, hallucinated values, time-phrase grounding) and agreement with other models or the teacher. These are evidence about reliability, not accuracy. P/R/F1 are computed only from human-annotated gold.
# * **Model comparison confounds.** The prompt was written and checked with the 3B model; the 7B model is 4-bit on a 16 GB GPU (different numerics); consensus recall rewards agreeing with the other models. The section reports what it measures, including when larger is not better.
# * **Fine-tuning on teacher output is distillation.** Without gold, the student learns the validated teacher; agreement with the teacher measures fidelity, not correctness, and the student cannot be shown to exceed the teacher. Adapters trained on MIMIC text are restricted data (keep them local; do not upload).
# * **Automated claim checking ≠ factuality verification.** The checks are mostly lexical plus a same-family LLM judge; they do not establish entailment by the source notes. A claim that passes can still be clinically wrong, e.g. if the cited fact was itself mis-extracted.
# * **Source checks are cue rules.** `check_semantics` catches clear contradictions (negated, hedged, family, wrong medication action) but not subtle ones, and may quarantine some correct facts; the quarantine rate and the review file make this measurable.
# * **Attribute scoping is positional.** A value is assigned to the drug/test whose segment contains it (clause start or previous mention → next mention). Coordinated phrasing such as "amlodipine and lisinopril 5 mg each" puts 5 mg only in lisinopril's segment, so amlodipine's strength is rejected (a missed value, not a wrong one). Drugs that neither the lexicon nor the model names are not boundaries.
# * **Time attachment is clause-based.** Phrases in a different clause that also names another concept are not attached, so some correct attachments are dropped (the event then falls back to a less precise time).
# * **Encounter-scoped events** mean a chronic problem documented at five admissions is five linked events; whether a later mention is the same ongoing problem, a recurrence or a new episode is left undetermined (REDOCUMENTED_LATER).
# * **The graph is heuristic.** SAME_EPISODE is grouping by concept and time gap; OVERLAPS means two events share an admission interval; inferred-target TREATS/STOPPED_DUE_TO edges point to the latest earlier matching problem. Only DOCUMENTED edges are clinical statements.
# * **Time anchors.** Admission dates are unavailable, so most times are intervals. The bounds assume non-overlapping admissions and that a discharge summary is not charted before its admission began.
# * **MIMIC-IV-Note coverage.** Only discharge summaries and radiology reports; no admission dates, outpatient notes, medication administration or problem lists. Many times can only be bounded. The 8-note cap of the pilot cohort truncates long histories; `MODE="full"` removes it.
# * **Normalisation** uses a small hand-built lexicon, not UMLS/RxNorm, so rare concepts stay as surface strings and some synonyms are not merged.
# * **Strength vs dose**: a documented convention, not a universal standard; it may be counted differently by annotators.
# * **Defaults not yet validated**: chunk size, RRF weights, recency weight, episode gap (365 days), evidence budget and graph-expansion settings are engineering defaults.
# * **Patient summaries** are not reviewed for readability or safety by clinicians or patients; they are a research artefact, not patient-facing material.
#
# ## 26. Code-level explanation (where each stage lives)
#
# | Stage | Main functions / objects | Section |
# |---|---|---|
# | Cohort reuse / reproduction | `validate_notes_df`, `discover_files`, `select_cohort`, `load_mimic_cohort` | 5 |
# | Encounters | `encounter_id`, `ENCOUNTERS`, `ENC_INFO` | 6 |
# | A. Preprocessing | `segment_sections`, `split_sentences`, `is_lab_line`, `preprocess` | 7 |
# | B. Extraction | `SYSTEM_PROMPT`, `FEWSHOT`, `build_messages`, `LocalLLM`, `llm_json_batch`, `run_llm_extraction`, `parse_lab_line`, `validate_fact`, `ground_span`, `check_semantics` (quarantine) | 8–13 |
# | C. Metadata & missingness | `validate_fact` (slot statuses), `attribute_segment`, `concept_mentions`, `value_in_text`, `norm_value`, `consolidate` (CONFLICTING) | 8, 13, 15 |
# | D. Temporal | `find_phrase`, `time_window` (grounding + attachment), `parse_time_expression`, `normalize_fact_time` (interval, precision, basis) | 13–14 |
# | E. Graph | `consolidate` (encounter-scoped identity), `build_graph` (REDOCUMENTED_LATER, episodes, relations), `proven_before`, `build_nx` | 15 |
# | Time-safe views | `build_view`, `view_as_of`, `event_is_before`, `EventView` | 15–16 |
# | F. Event store | `EVENT_STORE`, `EventView` (concept index, adjacency), `apply_filters` | 16 |
# | G. Hybrid RAG | `BM25`, `DenseEncoder`, `CrossEncoderReranker`, `retrieve`, `search`, `encounter_cutoff` | 16 |
# | H. Timeline | `timeline_table`, `plot_timeline` | 17 |
# | I/J. Summaries | `plan_evidence`, `coverage_anchors`, `summary_messages`, `DOCTOR_SYSTEM`, `PATIENT_SYSTEM` | 18 |
# | K. Claim checking & repair | `verify_claim`, `parse_verifier_label`, `judge`, `final_summary`, `cross_summary_check` | 18 |
# | Checkpointing | `Store`, `run_step`, `JsonlCache` | 4 |
# | Data protection | `data_use_preflight`, `show`, `RESTRICTED_DIR`, `scan_for_note_text`, `export_aggregate` | 2, 4, 24 |
# | LLM-judge inputs | `timeline_record`, `source_excerpts`, `export_judge_inputs` | 27 |
# | Model comparison | `eval_chunk_sample`, `compare_one`, `chunk_metric_table`, `consensus_recall_table`, `gold_extraction_scores`, `cluster_bootstrap`, `trend_report` | 28 |
# | Fine-tuning | `build_sft_examples`, `encode_sft`, `train_lora`, `evaluate_systems` | 29 |

# %% [markdown]
# ## 27. Evaluation set, gold templates and inputs for the LLM-as-judge script (restricted)
#
# **Evaluation set (shared by §28 and §29).** Whole held-out (test-split) patients are added in a fixed random order until `max_eval_chunks` is reached, so every evaluated patient has a complete record and timeline, and the bootstrap in §28/§29 can resample patients. No evaluation chunk is ever used for training (§29 trains on the `dev` split only).
#
# **Gold templates (optional, strongly recommended).** Accuracy can only be measured against human annotations. Two templates are written under `restricted/gold/` and `restricted/manual_references/` (never exported):
# * `gold_extraction_TEMPLATE.jsonl`: evaluation chunks with their text and an empty fact list. An annotator with credentialed access copies it to `gold_extraction.jsonl`, writes the facts (same fields as the extraction schema, §8) and sets `"annotated": true`. Rows in the test split are used **only** for evaluation; rows in the training split may be used as fine-tuning targets.
# * `TEMPLATE_real_cases.json`: five test patients (with their summary cutoff) to receive a hand-written doctor summary, patient summary and timeline. Filled copies (any other `*.json` in that folder) are used as references by §28 (timeline scores) and by `evitime_llm_judge.py`.
#
# **Judge inputs** (`restricted/judge_inputs/`, JSONL): `cases` (question, cutoff and the evidence lines given to the generator), `sources` (key-section excerpts of each patient's notes), `summaries` and `timelines` (one row per system). §27 writes the main pipeline's outputs; §28 and §29 add one system per model. The judge script never needs the pipeline's code.

# %%
JUDGE_DIR = RESTRICTED_DIR / "judge_inputs"; JUDGE_DIR.mkdir(parents=True, exist_ok=True)
GOLD_DIR = RESTRICTED_DIR / "gold"; GOLD_DIR.mkdir(parents=True, exist_ok=True)
MANUAL_DIR = RESTRICTED_DIR / "manual_references"; MANUAL_DIR.mkdir(parents=True, exist_ok=True)
JUDGE_SECTIONS = ("CC", "HPI", "PMH", "COURSE", "MEDS_ADMISSION", "MEDS_DISCHARGE", "DIAGNOSES", "INDICATION", "FINDINGS", "IMPRESSION")
MAIN_LABEL = (EXTRACTION_INFO.get("model_id") or "rule-debug").split("/")[-1]

def slug(x):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(x))

def read_jsonl(path):
    p = Path(path)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []

def write_jsonl(path, rows):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    os.replace(tmp, path)

def upsert_jsonl(path, rows, system):
    """Replace all rows of one system in a judge-input file (re-running a section never duplicates rows)."""
    keep = [r for r in read_jsonl(path) if r.get("system") != system]
    write_jsonl(path, keep + list(rows))

def eval_chunk_sample(split, max_chunks, seed):
    pool = CHUNKS[CHUNKS.split == split]
    if pool.empty:
        log(f"no chunks in split '{split}' (MODE={MODE}); evaluating on all chunks instead")
        pool = CHUNKS
    first = [p for p in dict.fromkeys([DEMO_PID] + [c["patient_id"] for c in SUMMARY_CASES]) if p in set(pool.patient_id)]
    rest = [p for p in np.random.default_rng(seed).permutation(sorted(pool.patient_id.unique())) if p not in first]
    chosen, n = [], 0
    for p in first + list(rest):
        k = int((pool.patient_id == p).sum())
        if chosen and n + k > max_chunks:
            continue
        chosen.append(p); n += k
    return pool[pool.patient_id.isin(chosen)].sort_values(["patient_id", "note_id", "start"]).reset_index(drop=True)

EVAL_CHUNKS = eval_chunk_sample(CONFIG["model_comparison"]["eval_split"], CONFIG["model_comparison"]["max_eval_chunks"],
                                CONFIG["model_comparison"]["seed"])
EVAL_PATIENTS = sorted(EVAL_CHUNKS.patient_id.unique())
EVAL_CHUNK_IDS = set(EVAL_CHUNKS.chunk_id)
assert not (set(EVAL_PATIENTS) & set(NOTES[NOTES.split == CONFIG["finetune"]["train_split"]].patient_id)) or MODE == "smoke", \
    "evaluation patients overlap the fine-tuning training split"
print(f"evaluation set: {len(EVAL_CHUNKS)} chunks from {len(EVAL_PATIENTS)} {CONFIG['model_comparison']['eval_split']}-split patients")

# ---- gold templates (written once; never overwritten) ----
_gt = GOLD_DIR / "gold_extraction_TEMPLATE.jsonl"
if not _gt.exists():
    _gs = EVAL_CHUNKS.sample(n=min(CONFIG["gold_template_chunks"], len(EVAL_CHUNKS)), random_state=CONFIG["model_comparison"]["seed"])
    write_jsonl(_gt, [{"chunk_id": r.chunk_id, "patient_id": r.patient_id, "note_id": r.note_id, "split": r.split, "section": r.section,
                       "text": NOTE_TEXT[r.note_id][int(r.start):int(r.end)], "annotated": False, "annotator": "",
                       "facts": [], "_example_fact": {"evidence": "exact quote", "event_type": "MEDICATION", "concept": "furosemide",
                                                      "assertion": "AFFIRMED", "action": "CONTINUED", "time_expression": None,
                                                      "attributes": {"strength": "40 mg", "route": "PO", "frequency": "DAILY"}}}
                      for r in _gs.itertuples()])
_mt = MANUAL_DIR / "TEMPLATE_real_cases.json"
if not _mt.exists():
    _cases = [c for c in SUMMARY_CASES if c["patient_id"] in EVAL_PATIENTS][:5] or SUMMARY_CASES[:5]
    _mt.write_text(json.dumps({"instructions": "Copy this file to e.g. real_cases_<initials>.json and fill it from the source notes "
                                              "(only notes available before 'cutoff'). Keep it in this restricted folder.",
                               "cases": [{"case_id": c["case_id"], "patient_id": c["patient_id"], "cutoff": c["cutoff"], "question": c["question"],
                                          "author": "", "reviewed_by_clinician": False, "doctor_summary": "", "patient_summary": "",
                                          "timeline": [{"concept": "", "event_type": "", "assertion": "AFFIRMED", "action": "",
                                                        "date": None, "lb": None, "ub": None, "comment": ""}]} for c in _cases]}, indent=1))

def load_manual_references():
    """Filled reference cases (any *.json in restricted/manual_references except the template)."""
    out = []
    for p in sorted(MANUAL_DIR.glob("*.json")):
        if p.name.startswith("TEMPLATE"):
            continue
        for c in json.loads(p.read_text(encoding="utf-8")).get("cases", []):
            c["timeline"] = [t for t in c.get("timeline", []) if str(t.get("concept") or "").strip()]
            if c.get("doctor_summary") or c.get("patient_summary") or c["timeline"]:
                out.append(c)
    return out

def load_gold_extraction():
    return {r["chunk_id"]: r for r in read_jsonl(GOLD_DIR / "gold_extraction.jsonl") if r.get("annotated")}

MANUAL_REFS = load_manual_references()
GOLD_EXTRACTION = load_gold_extraction()
print(f"human references: {len(MANUAL_REFS)} filled manual cases, {len(GOLD_EXTRACTION)} gold-annotated chunks")

# ---- judge inputs ----
def timeline_record(system, pid, events, note=""):
    evs = [e for e in events if e["patient_id"] == pid and e["experiencer"] == "PATIENT"
           and not ("regex_lab" in e["methods"] and "abnormal" not in e["flags"])]
    rows = [{"id": e["short_id"], "when": fmt_when(e), "precision": e["time_precision"], "basis": e.get("time_basis"),
             "time_lb": e.get("time_lb"), "time_ub": e.get("time_ub"), "type": e["event_type"], "concept": e["normalized_concept"],
             "action": e["action"], "assertion": e["assertion"], "attributes": fmt_attrs(e), "encounter": e["encounter_ids"][0]}
            for e in sorted(evs, key=lambda e: (sort_date(e) or "9999", e["ev_id"]))]
    return {"system": system, "patient_id": pid, "note": note, "events": rows}

def source_excerpts(pid, per_note_chars=1200):
    out = []
    for r in NOTES[NOTES.patient_id == pid].sort_values("charttime").itertuples():
        text = NOTE_TEXT[r.note_id]
        parts = [text[a:b].strip() for a, b, sec in SECTION_SPANS[r.note_id] if sec in JUDGE_SECTIONS]
        out.append({"note_id": r.note_id, "note_type": r.note_type, "date": str(r.charttime)[:10], "available_at": r.available_at,
                    "encounter_id": r.encounter_id, "excerpt": re.sub(r"\n{2,}", "\n", "\n".join(parts) or text)[:per_note_chars]})
    return out

def summary_rows(system, gens):
    return [{"system": system, "case_id": g["case_id"], "patient_id": g["patient_id"], "audience": g["audience"],
             "status": g.get("status"), "summary": "\n".join(f"- {t}" for t in g["claims"] if t)} for g in gens]

JUDGE_PATIENTS = sorted({c["patient_id"] for c in SUMMARY_CASES} | set(EVAL_PATIENTS))
write_jsonl(JUDGE_DIR / "cases.jsonl", [{"case_id": c["case_id"], "patient_id": c["patient_id"], "cutoff": c["cutoff"], "question": c["question"],
                                        "evidence_lines": EVIDENCE[c["case_id"]][0]} for c in SUMMARY_CASES])
write_jsonl(JUDGE_DIR / "sources.jsonl", [{"patient_id": p, "excerpts": source_excerpts(p)} for p in JUDGE_PATIENTS])
if GENERATIONS:
    _verified = [{"case_id": c["case_id"], "patient_id": c["patient_id"], "audience": a, "status": "ok",
                  "claims": list(final_summary(c["case_id"], a).text.dropna())} for c in SUMMARY_CASES for a in ("doctor", "patient")]
    _unverified = [{"case_id": g["case_id"], "patient_id": g["patient_id"], "audience": g["audience"], "status": g["status"],
                    "claims": [x["text"] for x in g["claims"]]} for g in GENERATIONS]
    upsert_jsonl(JUDGE_DIR / "summaries.jsonl", summary_rows(f"pipeline:{MAIN_LABEL}|after-checking", _verified), f"pipeline:{MAIN_LABEL}|after-checking")
    upsert_jsonl(JUDGE_DIR / "summaries.jsonl", summary_rows(f"pipeline:{MAIN_LABEL}|before-checking", _unverified), f"pipeline:{MAIN_LABEL}|before-checking")
upsert_jsonl(JUDGE_DIR / "timelines.jsonl", [timeline_record(f"pipeline:{MAIN_LABEL}", p, GLOBAL_VIEW.patient_events(p), "all notes")
                                             for p in JUDGE_PATIENTS], f"pipeline:{MAIN_LABEL}")
print(f"judge inputs written to {JUDGE_DIR} (restricted): {len(SUMMARY_CASES)} cases, {len(JUDGE_PATIENTS)} patients")

# %% [markdown]
# ## 28. Model-size comparison: extraction, timeline and summaries with 0.5B → 7B models
#
# **Design.** One model family (Qwen2.5-Instruct 0.5B, 1.5B, 3B, 7B) so that size is the main difference. Every model gets the identical 3-shot extraction prompt, greedy decoding, the same output budget, the same validation (§13: grounding, quarantine, attribute scoping, time-phrase attachment), the same temporal rules (§14) and event/graph construction (§15), on the same evaluation chunks (§27). Summaries are generated by each model from the **same evidence lines** as the main run, so summary differences come from generation alone. Models are loaded one at a time and unloaded; outputs are cached per batch (resumable). Recorded per model: measured parameter count, precision/quantisation, seconds per chunk and peak GPU memory.
#
# **Metrics** (patient-level, so the bootstrap resamples patients):
#
# | Metric | Meaning | Better |
# |---|---|---|
# | json_valid_rate | chunks whose output parsed (after one repair attempt) | higher |
# | quote_grounding_rate | extracted facts whose quoted evidence is found in the note | higher |
# | source_contradiction_rate | facts quarantined because their own sentence contradicts them (negation, hedging, family, medication action, concept absent) | lower |
# | value_hallucination_rate | attribute values the model asserted that are not in the drug's/test's own segment of the source | lower |
# | time_phrase_grounding_rate | time phrases the model asserted that are written in the source and attached to the fact | higher |
# | consensus_recall | share of facts (concept + type) found by ≥ 2 of the *other* models that this model also found; **agreement, not accuracy** | higher |
# | facts_per_chunk, timeline dated_fraction | volume / description only | — |
# | claim_check_pass_rate (summaries) | generated claims that pass the deterministic claim checks (§18) | higher |
# | gold_f1, gold_strict_f1, gold_attribute_accuracy, gold_time_accuracy | **accuracy vs. human gold** (only if `gold_extraction.jsonl` exists) | higher |
# | ref_event_recall, ref_time_correct, ref_order_accuracy | **timeline vs. hand-written reference timelines** (only if filled manual references exist) | higher |
#
# **Statistics.** 95% intervals from a paired cluster bootstrap over patients (1,000 resamples; the same resample for every model). For each metric the report states whether it improves monotonically with size and whether the largest-vs-smallest difference interval excludes zero. With few test patients the intervals are wide; the report says so rather than claiming a trend it cannot support.

# %%
CMP = CONFIG["model_comparison"]
MAIN_MODEL_ID = EXTRACTION_INFO.get("model_id")

def main_cache_path(model_id):
    return RESTRICTED_DIR / "13_extraction_cache" / f"extract_{sha(PROMPT_HASH + model_id, 10)}.jsonl"

def cmp_cache_path(label, model_id):
    return main_cache_path(model_id) if model_id == MAIN_MODEL_ID else \
        RESTRICTED_DIR / "28_model_comparison_cache" / f"extract_{slug(label)}_{sha(PROMPT_HASH + model_id, 8)}.jsonl"

def generate_summaries_with(llm, cases, cache_path):
    cache = JsonlCache(cache_path); bs = auto_batch_size(llm.model_id)
    jobs = [(f"{c['case_id']}|{a}|{sha(EVIDENCE[c['case_id']][0], 8)}", c, a) for c in cases for a in ("doctor", "patient")]
    todo = [j for j in jobs if j[0] not in cache or cache.get(j[0], {}).get("status") != "ok"]
    for i in range(0, len(todo), max(bs, 2)):
        part = todo[i:i + max(bs, 2)]
        try:
            raw, parsed = llm_json_batch(llm, [summary_messages(c, EVIDENCE[c["case_id"]][0], a) for _, c, a in part],
                                         max(CONFIG["doctor_max_new_tokens"], CONFIG["patient_max_new_tokens"]), bs, CONFIG["json_retries"])
            cache.put_many([(k, {"status": "ok" if p else "json_failed", "parsed": p}) for (k, _, _), p in zip(part, parsed)])
        except Exception as e:
            log(f"summary batch error: {type(e).__name__}: {str(e)[:200]}")
            cache.put_many([(k, {"status": "error", "parsed": None}) for k, _, _ in part]); free_gpu()
    out = []
    for key, c, a in jobs:
        o = cache.get(key) or {}
        claims = [x for x in ((o.get("parsed") or {}).get("claims") or []) if isinstance(x, dict) and x.get("text")]
        out.append({"case_id": c["case_id"], "patient_id": c["patient_id"], "audience": a, "status": o.get("status", "missing"),
                    "claims": [str(x["text"]) for x in claims],
                    "claim_ids": [[str(i).strip("[] ") for i in (x.get("evidence_ids") or [])] for x in claims]})
    return out

def run_system(label, model_id, chunks, cache_path, build=None, adapter=None, load_in_4bit=None, summaries=False, summary_cache=None):
    """One system = one model (+ optional adapter, + prompt builder): extraction on `chunks`, validated facts, optional summaries."""
    llm = LocalLLM(model_id, adapter_path=adapter, load_in_4bit=load_in_4bit, role=f"evaluation system {label}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    cache = run_llm_extraction(chunks, llm=llm, cache_path=cache_path, build=build, desc=f"extraction {label}")
    recs = chunks.to_dict("records")
    facts, quar, st, iss = facts_from_outputs(recs, lambda c: cache.get(c["chunk_id"]) or {"status": "error", "parsed": None, "error": "missing"}, "llm")
    gens = generate_summaries_with(llm, SUMMARY_CASES, summary_cache) if summaries and SUMMARY_CASES else []
    secs = [cache.get(c["chunk_id"], {}).get("sec") for c in recs]
    info = dict(llm.info, label=label, sec_per_chunk=round(float(np.mean([s for s in secs if s is not None])), 3) if any(s is not None for s in secs) else None,
                peak_gpu_memory_gb=round(torch.cuda.max_memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else None)
    del llm; free_gpu()
    return {"facts": facts, "quarantine": quar, "chunk_status": pd.DataFrame(st), "issues": dict(iss), "info": info, "summaries": gens}

def finish_system(facts, patients):
    """Copies of the facts (+ the deterministic lab facts of those patients) with times (§14) and an event view (§15)."""
    fs = [dict(f) for f in facts] + [dict(f) for f in lab_facts_for_notes(set(NOTES[NOTES.patient_id.isin(patients)].note_id))]
    for i, f in enumerate(fs):
        f["fact_id"] = f"F{i:06d}"
        f.update({k: _nn(v) for k, v in normalize_fact_time(f).items()})
    evs, edges = build_view(fs)
    return fs, evs, edges

SEMANTIC_Q = ("negation_not_in_source", "source_negates_fact", "source_hedges_fact", "family_history_not_in_source",
              "family_section_fact_attributed_to_patient", "concept_not_in_evidence", "action_", "source_says_stopped_or_held")

def chunk_metric_table(facts, quar, status_df, chunks):
    """Per-chunk numerators/denominators of the label-free metrics."""
    rows = {c: {"chunk_id": c, "patient_id": p, "n_chunks": 1, "json_ok": 0, "n_raw": 0, "n_acc": 0, "n_quote_ok": 0, "n_semantic_q": 0,
                "n_values_claimed": 0, "n_values_rejected": 0, "n_time_claimed": 0, "n_time_kept": 0}
            for c, p in zip(chunks.chunk_id, chunks.patient_id)}
    for r in status_df.itertuples():
        if r.chunk_id in rows:
            rows[r.chunk_id]["json_ok"] = int(r.status == "ok")
    for f in list(facts) + list(quar):
        if f["chunk_id"] not in rows or f["extraction_method"] == "regex_lab":
            continue
        r = rows[f["chunk_id"]]; q = f.get("quarantine") or []
        r["n_raw"] += 1; r["n_acc"] += int(not q)
        r["n_quote_ok"] += int("evidence_quote_not_in_source" not in q)
        r["n_semantic_q"] += int(any(x.startswith(SEMANTIC_Q) for x in q))
        for a in f["attributes"].values():
            claimed = a.get("status") == "DOCUMENTED" or a.get("rejected_because")
            r["n_values_claimed"] += int(bool(claimed)); r["n_values_rejected"] += int(bool(a.get("rejected_because")))
        if f.get("time_expression") or f.get("time_expression_rejected"):
            r["n_time_claimed"] += 1; r["n_time_kept"] += int(bool(f.get("time_expression")))
    return pd.DataFrame(rows.values())

def fact_keys(facts):
    out = {}
    for f in facts:
        if f["extraction_method"] != "regex_lab":
            out.setdefault(f["chunk_id"], set()).add((f["normalized_concept"], f["event_type"]))
    return out

def consensus_recall_table(keys_by_system, chunks):
    """For each system: facts found by >= max(2, half of the OTHER systems), and how many of those it found. Agreement only."""
    labels = list(keys_by_system)
    out = {}
    for lab in labels:
        others = [l for l in labels if l != lab]
        need = max(2, math.ceil(len(others) / 2))
        rows = []
        for c, p in zip(chunks.chunk_id, chunks.patient_id):
            cnt = Counter(k for o in others for k in keys_by_system[o].get(c, set()))
            cons = {k for k, n in cnt.items() if n >= need}
            rows.append({"chunk_id": c, "patient_id": p, "cons_total": len(cons), "cons_hit": len(cons & keys_by_system[lab].get(c, set()))})
        out[lab] = pd.DataFrame(rows)
    return out if len(labels) >= 3 else {}

def _tok_jaccard(a, b):
    A, B = set(re.findall(r"[a-z0-9]+", str(a).lower())), set(re.findall(r"[a-z0-9]+", str(b).lower()))
    return len(A & B) / max(1, len(A | B))

def _attr_state(v):
    if v is None:
        return ("MISSING", None)
    if isinstance(v, dict):
        st = v.get("status") or ("DOCUMENTED" if v.get("value") else "NOT_DOCUMENTED")
        return ("MISSING", None) if st in ("NOT_DOCUMENTED", "EXTRACTION_FAILURE") else (st, v.get("value"))
    return ("DOCUMENTED", v)

def gold_extraction_scores(facts, chunks):
    """Per-chunk counts vs. human gold: concept+type F1, strict F1 (+assertion+action), attribute and time-phrase accuracy."""
    by_chunk = {}
    for f in facts:
        if f["extraction_method"] != "regex_lab":
            by_chunk.setdefault(f["chunk_id"], []).append(f)
    rows = []
    for c, p in zip(chunks.chunk_id, chunks.patient_id):
        g = GOLD_EXTRACTION.get(c)
        if g is None:
            continue
        gold = [x for x in g.get("facts", []) if isinstance(x, dict) and x.get("concept")]
        sysf = list(by_chunk.get(c, []))
        used, tp, tp_s, a_ok, a_n, t_ok, t_n = set(), 0, 0, 0, 0, 0, 0
        for gf in gold:
            key = (normalize_concept(gf["concept"]), str(gf.get("event_type", "")).upper())
            cands = [i for i, f in enumerate(sysf) if i not in used and (f["normalized_concept"], f["event_type"]) == key]
            if not cands:
                continue
            i = next((i for i in cands if sysf[i]["assertion"] == str(gf.get("assertion", "AFFIRMED")).upper()), cands[0])
            used.add(i); f = sysf[i]; tp += 1
            tp_s += int(f["assertion"] == str(gf.get("assertion", "AFFIRMED")).upper() and f["action"] == str(gf.get("action", "")).upper())
            slots = ["strength", "dose", "frequency", "route"] if f["event_type"] == "MEDICATION" else (["value"] if f["event_type"] == "INVESTIGATION" else [])
            for s in slots:
                gs, gv = _attr_state((gf.get("attributes") or {}).get(s))
                ss, sv = _attr_state(f["attributes"].get(s))
                a_n += 1
                a_ok += int(gs == ss and (gs != "DOCUMENTED" or norm_value(s, gv) == norm_value(s, sv)))
            gt, st = gf.get("time_expression"), f.get("time_expression")
            if gt or st:
                t_n += 1; t_ok += int(bool(gt and st and _tok_jaccard(gt, st) >= 0.5))
        rows.append({"chunk_id": c, "patient_id": p, "g_tp2": 2 * tp, "g_den": len(sysf) + len(gold), "g_tps2": 2 * tp_s,
                     "g_tp": tp, "g_sys": len(sysf), "g_gold": len(gold), "g_attr_ok": a_ok, "g_attr_n": a_n, "g_time_ok": t_ok, "g_time_n": t_n})
    return pd.DataFrame(rows)

def reference_timeline_scores(events, refs):
    """Per-patient counts vs. hand-written reference timelines: event recall, time correctness, over-precision, order accuracy."""
    rows = []
    for ref in refs:
        pid = ref["patient_id"]
        evs = [e for e in events if e["patient_id"] == pid and (not ref.get("cutoff") or e["complete_at"] < ref["cutoff"])]
        hit, ok, over, matched = 0, 0, 0, []
        for t in ref["timeline"]:
            key = (normalize_concept(t["concept"]), str(t.get("event_type", "")).upper())
            cands = [e for e in evs if (e["normalized_concept"], e["event_type"]) == key]
            if not cands:
                continue
            hit += 1
            d = t.get("date")
            def contains(e):
                return d and (e.get("time_lb") or "0000") <= d <= (e.get("time_ub") or "9999") and e["time_precision"] != "UNKNOWN"
            e = next((e for e in cands if contains(e)), cands[0])
            if d:
                ok += int(bool(contains(e)))
            else:
                lo, hi = t.get("lb"), t.get("ub")
                ok += int(e["time_precision"] == "UNKNOWN" if not (lo or hi) else
                          ((e.get("time_lb") or "0000") <= (hi or "9999") and (lo or "0000") <= (e.get("time_ub") or "9999")))
                over += int(e["time_precision"] == "DAY")
            matched.append((d, e))
        good = bad = und = 0
        dated = [(d, e) for d, e in matched if d]
        for i in range(len(dated)):
            for j in range(len(dated)):
                (di, ei), (dj, ej) = dated[i], dated[j]
                if di < dj:
                    if proven_before(ei, ej): good += 1
                    elif proven_before(ej, ei): bad += 1
                    else: und += 1
        rows.append({"patient_id": pid, "r_hit": hit, "r_n": len(ref["timeline"]), "r_time_ok": ok, "r_over": over,
                     "r_undated_ref": sum(1 for t in ref["timeline"] if not t.get("date")), "r_order_ok": good, "r_order_n": good + bad,
                     "r_order_undetermined": und})
    return pd.DataFrame(rows)

# (name, numerator, denominator, higher_is_better (None = descriptive), table)
EXTRACTION_METRICS = [("json_valid_rate", "json_ok", "n_chunks", True), ("facts_per_chunk", "n_acc", "n_chunks", None),
                      ("quote_grounding_rate", "n_quote_ok", "n_raw", True), ("source_contradiction_rate", "n_semantic_q", "n_raw", False),
                      ("value_hallucination_rate", "n_values_rejected", "n_values_claimed", False),
                      ("time_phrase_grounding_rate", "n_time_kept", "n_time_claimed", True), ("consensus_recall", "cons_hit", "cons_total", True),
                      ("gold_f1", "g_tp2", "g_den", True), ("gold_strict_f1", "g_tps2", "g_den", True), ("gold_precision", "g_tp", "g_sys", True),
                      ("gold_recall", "g_tp", "g_gold", True), ("gold_attribute_accuracy", "g_attr_ok", "g_attr_n", True),
                      ("gold_time_accuracy", "g_time_ok", "g_time_n", True),
                      ("timeline_dated_fraction", "t_dated", "t_events", None), ("ref_event_recall", "r_hit", "r_n", True),
                      ("ref_time_correct", "r_time_ok", "r_hit", True), ("ref_order_accuracy", "r_order_ok", "r_order_n", True)]
SUMMARY_METRICS = [("summary_json_valid_rate", "s_ok", "s_n", True), ("claims_per_summary", "s_claims", "s_n", None),
                   ("claim_check_pass_rate", "s_pass", "s_claims", True)]

def patient_table(label, facts, quar, status_df, chunks, events, cons_tables):
    t = chunk_metric_table(facts, quar, status_df, chunks)
    if label in cons_tables:
        t = t.merge(cons_tables[label][["chunk_id", "cons_total", "cons_hit"]], on="chunk_id", how="left")
    g = gold_extraction_scores(facts, chunks)
    if len(g):
        t = t.merge(g.drop(columns="patient_id"), on="chunk_id", how="left")
    pt = t.drop(columns="chunk_id").groupby("patient_id").sum(numeric_only=True)
    tl = pd.DataFrame([{"patient_id": p, "t_events": sum(1 for e in events if e["patient_id"] == p and "regex_lab" not in e["methods"]),
                        "t_dated": sum(1 for e in events if e["patient_id"] == p and "regex_lab" not in e["methods"] and e["time_precision"] != "UNKNOWN")}
                       for p in sorted(chunks.patient_id.unique())]).set_index("patient_id")
    pt = pt.join(tl, how="left")
    refs = [r for r in MANUAL_REFS if r["patient_id"] in pt.index and r["timeline"]]
    if refs:
        pt = pt.join(reference_timeline_scores(events, refs).groupby("patient_id").sum(numeric_only=True), how="left")
    return pt.fillna(0)

def summary_table(gens):
    rows = []
    for g in gens:
        emap = EVIDENCE[g["case_id"]][1]
        passes = [verify_claim({"text": t, "evidence_ids": ids}, emap)[0] for t, ids in zip(g["claims"], g.get("claim_ids") or [[]] * len(g["claims"]))]
        rows.append({"patient_id": g["patient_id"], "s_n": 1, "s_ok": int(g["status"] == "ok"), "s_claims": len(passes), "s_pass": int(sum(passes))})
    return pd.DataFrame(rows).groupby("patient_id").sum(numeric_only=True) if rows else pd.DataFrame()

def cluster_bootstrap(tables, metrics, B, seed, ref_label):
    """Paired patient-level bootstrap: point estimate, 95% CI, and difference vs. ref_label with its 95% CI."""
    labels = [l for l in tables if len(tables[l])]
    if not labels:
        return pd.DataFrame()
    pats = sorted(set.intersection(*[set(tables[l].index) for l in labels]))
    if not pats:
        return pd.DataFrame()
    idx = np.random.default_rng(seed).integers(0, len(pats), size=(B, len(pats)))
    out = []
    for name, num, den, better in metrics:
        have = [l for l in labels if num in tables[l].columns and den in tables[l].columns]   # e.g. teacher has no "agreement with teacher"
        if not have:
            continue
        reps, point = {}, {}
        for l in have:
            n = tables[l].loc[pats, num].to_numpy(float); d = tables[l].loc[pats, den].to_numpy(float)
            point[l] = n.sum() / d.sum() if d.sum() > 0 else np.nan
            with np.errstate(invalid="ignore", divide="ignore"):
                reps[l] = n[idx].sum(1) / d[idx].sum(1)
        if all(np.isnan(v) for v in point.values()):
            continue
        for l in have:
            lo, hi = np.nanpercentile(reps[l], [2.5, 97.5]) if np.isfinite(reps[l]).any() else (np.nan, np.nan)
            diff = reps[l] - reps[ref_label] if ref_label in reps else np.full(B, np.nan)
            dlo, dhi = np.nanpercentile(diff, [2.5, 97.5]) if np.isfinite(diff).any() else (np.nan, np.nan)
            out.append({"system": l, "metric": name, "higher_is_better": better, "value": point[l], "ci_low": lo, "ci_high": hi,
                        "reference": ref_label, "diff_vs_reference": point[l] - point.get(ref_label, np.nan), "diff_ci_low": dlo, "diff_ci_high": dhi,
                        "denominator": float(tables[l].loc[pats, den].sum()), "patients": len(pats)})
    return pd.DataFrame(out)

def _rank(x):
    return pd.Series(x).rank().to_numpy()

def trend_report(stats, size_of):
    """Plain statements per metric: values in size order, monotonic or not, largest-vs-smallest difference interval."""
    lines, rows = [], []
    for metric, g in stats.groupby("metric", sort=False):
        better = g.higher_is_better.iloc[0]
        g = g.assign(size=g.system.map(size_of)).dropna(subset=["size"]).sort_values("size")
        if len(g) < 2 or g.value.isna().all():
            continue
        vals = g.value.to_numpy()
        seq = " → ".join(f"{s}: {v:.3f}" for s, v in zip(g.system, vals))
        if better is None or (isinstance(better, float) and np.isnan(better)):
            lines.append(f"{metric} (descriptive): {seq}"); continue
        sign = 1 if better else -1
        mono = bool(np.all(sign * np.diff(vals) >= 0))
        rho = float(np.corrcoef(_rank(g["size"]), _rank(vals))[0, 1]) * sign if len(g) > 2 and np.nanstd(vals) > 0 else np.nan
        big, small = g.iloc[-1], g.iloc[0]
        # the paired difference largest − smallest, from the same bootstrap (reference = smallest model)
        d, lo, hi = big.diff_vs_reference, big.diff_ci_low, big.diff_ci_high
        sig = bool(np.isfinite(lo) and ((lo > 0) if better else (hi < 0)))
        worse = bool(np.isfinite(lo) and ((hi < 0) if better else (lo > 0)))
        verdict = ("larger is better, interval excludes 0" if sig else "larger is WORSE, interval excludes 0" if worse
                   else "no reliable difference (interval includes 0)")
        lines.append(f"{metric} ({'higher' if better else 'lower'} is better): {seq} | monotonic with size: {'yes' if mono else 'no'}"
                     f" | {big.system} − {small.system} = {d:+.3f} [{lo:+.3f}, {hi:+.3f}]: {verdict}")
        rows.append({"metric": metric, "monotonic": mono, "rank_correlation_with_size": rho, "largest_minus_smallest": d,
                     "ci_low": lo, "ci_high": hi, "verdict": verdict, "patients": int(g.patients.iloc[0])})
    return lines, pd.DataFrame(rows)

def plot_metrics(stats, size_of, path, title):
    show_m = [m for m in stats.metric.unique() if stats[stats.metric == m].higher_is_better.notna().any()
              and not stats[stats.metric == m].value.isna().all()][:9]
    if not show_m:
        return
    nc = 3; nr = math.ceil(len(show_m) / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.1 * nr), squeeze=False)
    for ax, m in zip(axes.flat, show_m):
        g = stats[stats.metric == m].assign(size=lambda d: d.system.map(size_of)).dropna(subset=["size"]).sort_values("size")
        ax.errorbar(g["size"], g.value, yerr=[g.value - g.ci_low, g.ci_high - g.value], fmt="-o", color="#1F6FB4", ecolor="#9db8d6",
                    capsize=3, lw=2, ms=5)
        ax.set_xscale("log"); ax.set_xticks(g["size"]); ax.set_xticklabels([f"{s:g}B" for s in g["size"]], fontsize=8)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(f"{m} ({'↑' if g.higher_is_better.iloc[0] else '↓'} better)", fontsize=9); ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)
    for ax in list(axes.flat)[len(show_m):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

import matplotlib.ticker
CMP_RESULTS = {}
if not RUN_MODEL_COMPARISON:
    print("§28 skipped (RUN_MODEL_COMPARISON = False)")
elif not USE_LLM:
    print("§28 skipped: needs the LLM extractor (CPU debug run)")
else:
    unload_llm()
    _eval_fp = sha(sorted(EVAL_CHUNK_IDS))
    for _m in CMP["models"]:
        def _cmp_step(m=_m):
            return run_system(m["label"], m["id"], EVAL_CHUNKS, cmp_cache_path(m["label"], m["id"]),
                              load_in_4bit=m.get("load_in_4bit", CMP["load_in_4bit"]), summaries=CMP["summaries"],
                              summary_cache=RESTRICTED_DIR / "28_model_comparison_cache" / f"summaries_{slug(m['label'])}_{sha(m['id'] + DOCTOR_SYSTEM + PATIENT_SYSTEM, 8)}.jsonl")
        try:
            CMP_RESULTS[_m["label"]] = run_step(f"28_cmp_{slug(_m['label'])}", {"model": _m, "chunks": _eval_fp, "prompt": PROMPT_HASH,
                                                "summaries": CMP["summaries"], "evidence": sha({k: v[0] for k, v in EVIDENCE.items()})},
                                                ["13_extraction"], _cmp_step)
        except Exception as e:        # e.g. a model that cannot be downloaded or does not fit: reported, the others still run
            log(f"§28: {_m['label']} failed ({type(e).__name__}: {str(e)[:300]}); it is reported as not run")
            free_gpu()

if CMP_RESULTS:
    SIZE_OF = {lab: (r["info"].get("parameters_billion") or model_size_billion(next(m["id"] for m in CMP["models"] if m["label"] == lab)))
               for lab, r in CMP_RESULTS.items()}
    order = sorted(CMP_RESULTS, key=lambda l: SIZE_OF[l])
    VIEWS_28 = {lab: finish_system(CMP_RESULTS[lab]["facts"], EVAL_PATIENTS) for lab in order}
    cons = consensus_recall_table({lab: fact_keys(CMP_RESULTS[lab]["facts"]) for lab in order}, EVAL_CHUNKS)
    PT_28 = {lab: patient_table(lab, CMP_RESULTS[lab]["facts"], CMP_RESULTS[lab]["quarantine"], CMP_RESULTS[lab]["chunk_status"],
                                EVAL_CHUNKS, VIEWS_28[lab][1], cons) for lab in order}
    STATS_28 = cluster_bootstrap(PT_28, EXTRACTION_METRICS, CMP["bootstrap"], CMP["seed"], ref_label=order[0])
    ST_28 = {lab: summary_table(CMP_RESULTS[lab]["summaries"]) for lab in order}
    SSTATS_28 = cluster_bootstrap(ST_28, SUMMARY_METRICS, CMP["bootstrap"], CMP["seed"], ref_label=order[0]) if any(len(v) for v in ST_28.values()) else pd.DataFrame()
    ALL_28 = pd.concat([STATS_28, SSTATS_28], ignore_index=True)
    MODEL_INFO_28 = pd.DataFrame([{"system": lab, "model_id": CMP_RESULTS[lab]["info"]["model_id"], "parameters_billion": SIZE_OF[lab],
                                   "dtype": CMP_RESULTS[lab]["info"].get("dtype"), "quantization": CMP_RESULTS[lab]["info"].get("quantization"),
                                   "sec_per_chunk": CMP_RESULTS[lab]["info"].get("sec_per_chunk"),
                                   "peak_gpu_memory_gb": CMP_RESULTS[lab]["info"].get("peak_gpu_memory_gb"),
                                   "chunk_status": json.dumps(CMP_RESULTS[lab]["chunk_status"].status.value_counts().to_dict())} for lab in order])
    LINES_28, TREND_28 = trend_report(ALL_28, SIZE_OF)
    not_run = [m["label"] for m in CMP["models"] if m["label"] not in CMP_RESULTS]
    MODEL_INFO_28.to_csv(RESULTS_DIR / "model_comparison_models.csv", index=False)
    ALL_28.to_csv(RESULTS_DIR / "model_comparison_metrics.csv", index=False)
    TREND_28.to_csv(RESULTS_DIR / "model_comparison_trends.csv", index=False)
    (RESULTS_DIR / "model_comparison_report.txt").write_text(
        f"Model-size comparison on {len(EVAL_CHUNKS)} chunks / {len(EVAL_PATIENTS)} patients; 95% patient-level bootstrap intervals.\n"
        f"Gold-annotated chunks: {len(GOLD_EXTRACTION)} | filled reference timelines: {sum(1 for r in MANUAL_REFS if r['timeline'])}\n"
        + (f"Models not run: {not_run}\n" if not_run else "")
        + ("No human gold: metrics are label-free reliability measures and agreement, not accuracy.\n" if not GOLD_EXTRACTION else "")
        + "\n".join(LINES_28) + "\n")
    plot_metrics(ALL_28, SIZE_OF, RESULTS_DIR / "model_comparison.png", f"Same pipeline and prompt, model sizes {', '.join(order)} ({len(EVAL_PATIENTS)} test patients, 95% CI)")
    print(MODEL_INFO_28.to_string(index=False))
    print("\n" + "\n".join(LINES_28))
    if not_run:
        print("not run:", not_run)
    for lab in order:
        upsert_jsonl(JUDGE_DIR / "timelines.jsonl", [timeline_record(f"size:{lab}", p, VIEWS_28[lab][1], "evaluation chunks") for p in EVAL_PATIENTS], f"size:{lab}")
        if CMP_RESULTS[lab]["summaries"]:
            upsert_jsonl(JUDGE_DIR / "summaries.jsonl", summary_rows(f"size:{lab}", CMP_RESULTS[lab]["summaries"]), f"size:{lab}")

# %% [markdown]
# ## 29. Fine-tuning: LoRA / QLoRA for fact extraction, then before/after evaluation
#
# **Targets.** A training example is one chunk (training split only, `dev`) and its target JSON in the extraction format (§10).
# * `targets="auto"`: human gold for training-split chunks in `gold_extraction.jsonl` where available, otherwise the **validated** output of the main run's model (the teacher). Teacher examples are used only if the chunk parsed, none of its facts was quarantined, and no attribute value or time phrase was rejected; rejected values are never in a target. Chunks with no facts make up at most 15% of examples. This is *validated distillation*: without gold the student learns the teacher's validated behaviour, not ground truth.
# * Validation examples come from the `val` split (loss only); evaluation uses the §27 test-split chunks, which are never trained on.
#
# **Model and training.** Student `Qwen/Qwen2.5-1.5B-Instruct`; on CUDA the base is loaded in 4-bit NF4 (QLoRA), on CPU in fp32 (plain LoRA, for debugging only). LoRA r = 16, α = 32, dropout 0.05 on all attention and MLP projections. Zero-shot prompt (the §10 system prompt without examples) so prompt + chunk + target fit in 2,048 tokens; longer examples are skipped and counted. Loss only on the target tokens. AdamW, lr 2e-4, linear warm-up (3%) then cosine decay, batch 1 × 8 accumulation steps, 2 epochs, gradient clipping 1.0, gradient checkpointing; bf16 on Ampere or newer, fp16 with loss scaling on T4/P100. Validation loss every 100 optimizer steps and at each epoch end; the best adapter (lowest validation loss) is kept. State is saved at each validation so an interrupted run resumes.
#
# **Evaluation (same test chunks, same validation, same metrics as §28):** student base 3-shot, student base zero-shot, **student + LoRA zero-shot**, and the teacher. Also reported: agreement with the teacher (F1 over concept + type), which measures fidelity of the distillation, not accuracy. Paired patient-level bootstrap of LoRA − base. Adapters are trained on MIMIC text: they stay in `restricted/` and must not be uploaded or shared.

# %%
FT = CONFIG["finetune"]
FT_DIR = RESTRICTED_DIR / "29_finetune"; FT_DIR.mkdir(parents=True, exist_ok=True)

def build_ft_messages(ch):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": chunk_user_message(ch)}]

def compact_target(facts):
    out = []
    for f in sorted(facts, key=lambda x: (x["span_start"] if x["span_start"] is not None else 0)):
        item = {"evidence": f["evidence"], "event_type": f["event_type"], "concept": f["concept"], "assertion": f["assertion"],
                "action": f["action"], "time_expression": f.get("time_expression"), "reason": f.get("reason")}
        if f.get("experiencer") not in (None, "PATIENT"):
            item["experiencer"] = f["experiencer"]
        if f["event_type"] in ("MEDICATION", "INVESTIGATION"):
            attrs = {}
            for s_, v in f["attributes"].items():
                if v.get("status") == "DOCUMENTED" and v.get("value"):
                    attrs[s_] = v["value"]
                elif v.get("status") in ("REDACTED", "EXPLICIT_UNKNOWN", "AMBIGUOUS"):
                    attrs[s_] = {"status": v["status"]}
            item["attributes"] = attrs
        out.append(item)
    return {"facts": out}

def gold_target(g):
    return {"facts": [x for x in g.get("facts", []) if isinstance(x, dict) and x.get("concept")]}

def build_sft_examples(split, limit, seed):
    """(chunk record, target dict, source) for one split. Never includes evaluation chunks."""
    ch = CHUNKS[(CHUNKS.split == split) & ~CHUNKS.chunk_id.isin(EVAL_CHUNK_IDS)]
    st = CHUNK_STATUS.set_index("chunk_id")
    by_chunk, q_chunks = {}, {q["chunk_id"] for q in QUARANTINE}
    for f in FACTS:
        if f["extraction_method"] != "regex_lab":
            by_chunk.setdefault(f["chunk_id"], []).append(f)
    ex, empty, skipped = [], [], Counter()
    for c in ch.to_dict("records"):
        if FT["targets"] in ("auto", "gold") and c["chunk_id"] in GOLD_EXTRACTION:
            ex.append((c, gold_target(GOLD_EXTRACTION[c["chunk_id"]]), "gold")); continue
        if FT["targets"] == "gold":
            continue
        if c["chunk_id"] not in st.index or st.loc[c["chunk_id"], "status"] != "ok":
            skipped["teacher_output_failed"] += 1; continue
        if c["chunk_id"] in q_chunks:
            skipped["chunk_had_quarantined_fact"] += 1; continue
        fs = by_chunk.get(c["chunk_id"], [])
        if any(a.get("rejected_because") for f in fs for a in f["attributes"].values()) or any(f.get("time_expression_rejected") for f in fs):
            skipped["chunk_had_rejected_value_or_time"] += 1; continue
        (ex if fs else empty).append((c, compact_target(fs), "teacher"))
    rng = random.Random(seed)
    rng.shuffle(ex); rng.shuffle(empty)
    total = min(limit, len(ex) + len(empty))
    n_empty = min(len(empty), int(FT["empty_target_fraction_max"] * total))    # at most 15% of the examples have no facts
    n_ex = min(len(ex), total - n_empty)
    out = ex[:n_ex] + empty[:n_empty]
    rng.shuffle(out)
    return out, dict(skipped, empty_available=len(empty), empty_used=n_empty)

def encode_sft(tok, messages, target, max_len):
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    answer = json.dumps(target, ensure_ascii=False)
    full = tok.apply_chat_template(messages + [{"role": "assistant", "content": answer}], tokenize=False)
    tail = full[len(prompt):] if full.startswith(prompt) else answer + (tok.eos_token or "")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]; t_ids = tok(tail, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(t_ids) > max_len:
        return None
    return {"input_ids": p_ids + t_ids, "labels": [-100] * len(p_ids) + t_ids}

def _collate(batch, pad_id):
    L = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long); lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"]); lab[i, :n] = torch.tensor(b["labels"]); att[i, :n] = 1
    return ids, att, lab

def train_lora(train_ex, val_ex):
    """Minimal, version-tolerant LoRA/QLoRA trainer (no TRL): masked loss, accumulation, warm-up + cosine, best-on-val, resume."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    peft_compat()
    from peft import LoraConfig, get_peft_model, PeftModel, set_peft_model_state_dict
    from peft.utils import get_peft_model_state_dict
    set_seed(FT["seed"])
    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(FT["student"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train = [e for e in (encode_sft(tok, build_ft_messages(c), t, FT["max_seq_len"]) for c, t, _ in train_ex) if e]
    val = [e for e in (encode_sft(tok, build_ft_messages(c), t, FT["max_seq_len"]) for c, t, _ in val_ex) if e]
    info = {"train_examples": len(train), "train_skipped_too_long": len(train_ex) - len(train), "val_examples": len(val),
            "val_skipped_too_long": len(val_ex) - len(val), "train_target_tokens": int(sum(sum(x != -100 for x in e["labels"]) for e in train))}
    if not train:
        raise RuntimeError("no training examples fit in max_seq_len")
    use4 = (FT["load_in_4bit"] == "auto" and cuda) or (FT["load_in_4bit"] is True and cuda)
    cdtype = (torch.bfloat16 if bf16_ok() else torch.float16) if cuda else torch.float32
    kwargs = _dtype_kwargs(cdtype)
    if use4:
        if _version("bitsandbytes") is None:
            pip_install_missing(["bitsandbytes"])
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                           bnb_4bit_compute_dtype=cdtype)
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(FT["student"], **kwargs)
    if not use4:
        model.to(DEVICE)
    if use4:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    elif cuda:
        model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model.config.use_cache = False
    present = {n.split(".")[-1] for n, _ in model.named_modules()}
    targets = [t for t in FT["lora_targets"] if t in present]
    model = get_peft_model(model, LoraConfig(r=FT["lora_r"], lora_alpha=FT["lora_alpha"], lora_dropout=FT["lora_dropout"],
                                             target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()           # LoRA weights in fp32 (required for fp16 loss scaling)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info.update({"student": FT["student"], "method": "QLoRA (4-bit NF4 base)" if use4 else "LoRA (16/32-bit base)", "lora_targets": targets,
                 "trainable_parameters": n_train, "compute_dtype": str(cdtype).replace("torch.", "")})
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=FT["lr"], weight_decay=FT["weight_decay"])
    steps_per_epoch = math.ceil(len(train) / (FT["batch_size"] * FT["grad_accum"]))
    total = steps_per_epoch * FT["epochs"]; warm = max(1, int(FT["warmup_ratio"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    use_amp = cuda; amp_dtype = cdtype
    scaler = torch.amp.GradScaler("cuda", enabled=(cuda and cdtype == torch.float16)) if hasattr(torch, "amp") else None
    state_p, last_p, best_p = FT_DIR / "train_state.pt", FT_DIR / "adapter_last", FT_DIR / "adapter_best"
    step, best, history = 0, float("inf"), []
    if state_p.exists() and last_p.exists():            # resume
        st_ = torch.load(state_p, map_location="cpu", weights_only=False)
        from safetensors.torch import load_file
        wfile = last_p / "adapter_model.safetensors"
        if wfile.exists():
            set_peft_model_state_dict(model, load_file(str(wfile)))
        opt.load_state_dict(st_["opt"]); sched.load_state_dict(st_["sched"]); step, best, history = st_["step"], st_["best"], st_["history"]
        log(f"fine-tuning: resumed at optimizer step {step}/{total}")
    pad = tok.pad_token_id

    @torch.no_grad()
    def val_loss():
        model.eval(); tot = n = 0.0
        for i in range(0, len(val), max(1, FT["batch_size"])):
            ids, att, lab = (x.to(DEVICE) for x in _collate(val[i:i + max(1, FT["batch_size"])], pad))
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids=ids, attention_mask=att, labels=lab)
            k = int((lab[:, 1:] != -100).sum()); tot += float(out.loss) * k; n += k
        model.train()
        return tot / n if n else float("nan")

    def save(tag_best):
        model.save_pretrained(str(last_p))
        if tag_best:
            model.save_pretrained(str(best_p))
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "best": best, "history": history}, state_p)

    model.train()
    t0 = time.time()
    for epoch in range(FT["epochs"]):
        order = list(range(len(train))); random.Random(FT["seed"] + epoch).shuffle(order)
        micro = [order[i:i + FT["batch_size"]] for i in range(0, len(order), FT["batch_size"])]
        groups = [micro[i:i + FT["grad_accum"]] for i in range(0, len(micro), FT["grad_accum"])]
        for gi, group in enumerate(groups):
            if epoch * steps_per_epoch + gi < step:
                continue                                  # already done before the interruption
            run_loss, ntok_all = 0.0, sum(int((torch.tensor(train[j]["labels"][1:]) != -100).sum()) for mb in group for j in mb)
            for mb in group:
                ids, att, lab = (x.to(DEVICE) for x in _collate([train[j] for j in mb], pad))
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    out = model(input_ids=ids, attention_mask=att, labels=lab)
                k = int((lab[:, 1:] != -100).sum())
                loss = out.loss * k / max(1, ntok_all)    # token-weighted mean over the accumulation group
                (scaler.scale(loss) if scaler and scaler.is_enabled() else loss).backward()
                run_loss += float(loss.detach())
            if scaler and scaler.is_enabled():
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], FT["max_grad_norm"])
            if scaler and scaler.is_enabled():
                scaler.step(opt); scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True); sched.step(); step += 1
            rec = {"step": step, "epoch": epoch + (gi + 1) / len(groups), "train_loss": run_loss, "lr": sched.get_last_lr()[0]}
            if step % FT["eval_every_steps"] == 0 or gi == len(groups) - 1:
                rec["val_loss"] = val_loss()
                improved = rec["val_loss"] < best
                best = min(best, rec["val_loss"])
                history.append(rec); save(improved)
                log(f"fine-tuning step {step}/{total}: train {run_loss:.4f} | val {rec['val_loss']:.4f}{' (best)' if improved else ''}")
            else:
                history.append(rec)
    if not best_p.exists():
        model.save_pretrained(str(best_p))
    info.update({"optimizer_steps": step, "best_val_loss": best, "train_minutes": round((time.time() - t0) / 60, 1),
                 "epochs": FT["epochs"], "lr": FT["lr"], "batch_size": FT["batch_size"], "grad_accum": FT["grad_accum"],
                 "effective_batch": FT["batch_size"] * FT["grad_accum"], "max_seq_len": FT["max_seq_len"],
                 "lora": {"r": FT["lora_r"], "alpha": FT["lora_alpha"], "dropout": FT["lora_dropout"]}, "adapter": str(best_p)})
    del model, opt; free_gpu()
    return {"history": history, "train_info": info}

FT_RESULTS = {}
if not RUN_FINETUNING:
    print("§29 skipped (RUN_FINETUNING = False)")
elif not USE_LLM:
    print("§29 skipped: needs the LLM extractor (CPU debug run)")
else:
    try:
        unload_llm()
        TRAIN_EX, train_skips = build_sft_examples(FT["train_split"], FT["max_train_examples"], FT["seed"])
        VAL_EX, _ = build_sft_examples(FT["val_split"], FT["max_val_examples"], FT["seed"] + 1)
        _src = Counter(s for _, _, s in TRAIN_EX)
        print(f"fine-tuning data: {len(TRAIN_EX)} training examples ({dict(_src)}), {len(VAL_EX)} validation examples; skipped: {train_skips}")
        _data_fp = sha([(c["chunk_id"], t) for c, t, _ in TRAIN_EX + VAL_EX])
        _tr = run_step("29_finetune_train", {"cfg": FT, "data": _data_fp}, ["13_extraction"], lambda: train_lora(TRAIN_EX, VAL_EX))
        FT_INFO = dict(_tr["train_info"], train_sources=dict(_src), teacher=MAIN_MODEL_ID, skipped=train_skips)
        HIST = pd.DataFrame(_tr["history"])
        HIST.to_csv(RESULTS_DIR / "finetune_history.csv", index=False)
        (RESULTS_DIR / "finetune_training.json").write_text(json.dumps(FT_INFO, indent=1, default=str))
        if len(HIST):
            fig, ax = plt.subplots(figsize=(7, 3.2))
            ax.plot(HIST.step, HIST.train_loss, color="#9db8d6", lw=1, label="training loss (per optimizer step)")
            hv = HIST.dropna(subset=["val_loss"]) if "val_loss" in HIST else HIST.iloc[0:0]
            ax.plot(hv.step, hv.val_loss, "-o", color="#1F6FB4", lw=2, ms=4, label="validation loss")
            ax.set_xlabel("optimizer step"); ax.set_ylabel("token cross-entropy"); ax.grid(alpha=0.25); ax.legend(fontsize=8)
            ax.set_title(f"LoRA fine-tuning of {FT['student'].split('/')[-1]}", fontsize=9); fig.tight_layout()
            fig.savefig(RESULTS_DIR / "finetune_loss.png", dpi=150); plt.close(fig)
        adapter = FT_INFO["adapter"]
        _stu_label = FT["student"].split("/")[-1]
        _cmp_match = next((m for m in CMP["models"] if m["id"] == FT["student"]), None)
        systems = {
            f"{_stu_label} base 3-shot": dict(build=None, adapter=None,
                                              cache=cmp_cache_path(_cmp_match["label"], FT["student"]) if _cmp_match else FT_DIR / "eval_base_fewshot.jsonl"),
            f"{_stu_label} base zero-shot": dict(build=build_ft_messages, adapter=None, cache=FT_DIR / "eval_base_zeroshot.jsonl"),
            f"{_stu_label} + LoRA zero-shot": dict(build=build_ft_messages, adapter=adapter, cache=FT_DIR / f"eval_lora_{_data_fp[:8]}.jsonl"),
        }
        for lab, s_ in systems.items():
            def _ft_eval(lab=lab, s_=s_):
                return run_system(lab, FT["student"], EVAL_CHUNKS, s_["cache"], build=s_["build"], adapter=s_["adapter"], summaries=False)
            FT_RESULTS[lab] = run_step(f"29_eval_{slug(lab)}", {"chunks": sha(sorted(EVAL_CHUNK_IDS)), "adapter": _data_fp if s_["adapter"] else None,
                                                                "prompt": PROMPT_HASH, "build": "zero-shot" if s_["build"] else "3-shot"},
                                       ["29_finetune_train"] if s_["adapter"] else ["13_extraction"], _ft_eval)
        _teacher_label = f"teacher {MAIN_LABEL} 3-shot"
        FT_RESULTS[_teacher_label] = {"facts": [f for f in FACTS if f["chunk_id"] in EVAL_CHUNK_IDS],
                                      "quarantine": [q for q in QUARANTINE if q["chunk_id"] in EVAL_CHUNK_IDS],
                                      "chunk_status": CHUNK_STATUS[CHUNK_STATUS.chunk_id.isin(EVAL_CHUNK_IDS)], "info": EXTRACTION_INFO, "summaries": []}
    except Exception as e:      # e.g. the student cannot be downloaded, peft missing, or out of memory: reported, the run continues
        log(f"§29 fine-tuning not completed ({type(e).__name__}: {str(e)[:300]}); the rest of the run continues")
        FT_RESULTS = {}; free_gpu()

if FT_RESULTS:
    labs = list(FT_RESULTS)
    VIEWS_29 = {lab: finish_system(FT_RESULTS[lab]["facts"], EVAL_PATIENTS) for lab in labs}
    teacher_keys = fact_keys(FT_RESULTS[_teacher_label]["facts"])
    PT_29 = {}
    for lab in labs:
        pt = patient_table(lab, FT_RESULTS[lab]["facts"], FT_RESULTS[lab]["quarantine"], FT_RESULTS[lab]["chunk_status"], EVAL_CHUNKS, VIEWS_29[lab][1], {})
        if lab != _teacher_label:
            k = fact_keys(FT_RESULTS[lab]["facts"])
            agr = pd.DataFrame([{"patient_id": p, "a_tp2": 2 * len(k.get(c, set()) & teacher_keys.get(c, set())),
                                 "a_den": len(k.get(c, set())) + len(teacher_keys.get(c, set()))}
                                for c, p in zip(EVAL_CHUNKS.chunk_id, EVAL_CHUNKS.patient_id)]).groupby("patient_id").sum()
            pt = pt.join(agr, how="left").fillna(0)
        PT_29[lab] = pt
    FT_METRICS = [m for m in EXTRACTION_METRICS if m[0] != "consensus_recall"] + [("agreement_with_teacher_f1", "a_tp2", "a_den", True)]
    base_lab = f"{_stu_label} base zero-shot"
    STATS_29 = cluster_bootstrap(PT_29, FT_METRICS, CMP["bootstrap"], CMP["seed"], ref_label=base_lab)
    ft_lab = f"{_stu_label} + LoRA zero-shot"
    lines = [f"Fine-tuning evaluation on {len(EVAL_CHUNKS)} test chunks / {len(EVAL_PATIENTS)} patients (95% patient bootstrap); "
             f"training targets: {FT_INFO['train_sources']}" + ("" if GOLD_EXTRACTION else " | no human gold: label-free metrics and teacher agreement only")]
    for metric, g in STATS_29.groupby("metric", sort=False):
        better = g.higher_is_better.iloc[0]
        row = g.set_index("system")
        if ft_lab not in row.index:
            continue
        vals = "; ".join(f"{s}: {row.loc[s, 'value']:.3f}" for s in labs if s in row.index)
        d, lo, hi = row.loc[ft_lab, "diff_vs_reference"], row.loc[ft_lab, "diff_ci_low"], row.loc[ft_lab, "diff_ci_high"]
        if better is None or (isinstance(better, float) and np.isnan(better)):
            lines.append(f"{metric} (descriptive): {vals}"); continue
        verdict = ("improved by fine-tuning (interval excludes 0)" if np.isfinite(lo) and ((lo > 0) if better else (hi < 0)) else
                   "WORSE after fine-tuning (interval excludes 0)" if np.isfinite(lo) and ((hi < 0) if better else (lo > 0)) else
                   "no reliable change (interval includes 0)")
        lines.append(f"{metric} ({'higher' if better else 'lower'} is better): {vals} | LoRA − base zero-shot = {d:+.3f} [{lo:+.3f}, {hi:+.3f}]: {verdict}")
    STATS_29.to_csv(RESULTS_DIR / "finetune_metrics.csv", index=False)
    (RESULTS_DIR / "finetune_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    for lab in labs:
        upsert_jsonl(JUDGE_DIR / "timelines.jsonl", [timeline_record(f"finetune:{lab}", p, VIEWS_29[lab][1], "evaluation chunks") for p in EVAL_PATIENTS],
                     f"finetune:{lab}")

# %% [markdown]
# ## 30. Final export
#
# Re-runs the safe aggregate export (§24) so the comparison and fine-tuning results (CSV, text reports, plots; counts and scores only) are included. Next step: `python evitime_llm_judge.py --run-dir <RUN_DIR>` on the same approved machine.

# %%
unload_llm()
EXPORT = export_aggregate()
log("Run finished.")
print(f"Done. Aggregate results: {RESULTS_DIR}\nRestricted outputs (clinical text, adapters, judge inputs; keep local): {RESTRICTED_DIR}")

