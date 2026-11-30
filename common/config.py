"""§1: configuration shared by every pipeline.

Edit the defaults here, or override them per run from the command line (see `python <pipeline>/run_<pipeline>.py --help`):
  --mode, --display-level, --authorized, --approval-basis, --data-root, --out, --llm-model, --extractor, and
  --config my_settings.json for any key of CONFIG (deep-merged, e.g. {"model_comparison": {"max_eval_chunks": 200}}).

All pipelines that use the same MODE and output root share one RUN_DIR, so each pipeline reloads the steps the others already
finished (checkpoints) instead of recomputing them.
"""
# ============================== 1. CONFIGURATION ==============================
import os, sys, json, math, time, re, random, hashlib, shutil, gc, copy, platform, warnings, zipfile, importlib, traceback
from pathlib import Path
from datetime import date, datetime, timedelta
from collections import Counter

OVERRIDES = globals().get("OVERRIDES") or {}      # set by common/runner.py from the command line
PIPELINE = OVERRIDES.get("pipeline", "interactive")

MODE = OVERRIDES.get("mode", "pilot")             # "smoke" (2 patients) | "pilot" (the 40-patient cohort) | "full" (larger cohort)
DISPLAY_LEVEL = OVERRIDES.get("display_level", "structured")   # "aggregate" | "structured" (no clinical free text) | "full" (local only)
NEEDS_PEFT = bool(OVERRIDES.get("needs_peft", False))          # set by the pipelines that fine-tune

# --- data-use authorisation (see common/environment.py, §2). A flag is not permission by itself: state the approval basis. ---
MIMIC_PROCESSING_AUTHORIZED = bool(OVERRIDES.get("authorized", False))
APPROVAL_BASIS = str(OVERRIDES.get("approval_basis", ""))     # e.g. "Local workstation; every user credentialed on PhysioNet; ..."
ALLOW_MIMIC_ON_KAGGLE = bool(OVERRIDES.get("allow_kaggle", False))   # set only with written approval

_ON_KAGGLE = Path("/kaggle/working").exists()
_DEFAULT_OUT = "/kaggle/working/evitime_mimic_runs" if _ON_KAGGLE else str(Path.cwd() / "evitime_mimic_runs")

QWEN_SIZES = [{"id": "Qwen/Qwen2.5-0.5B-Instruct", "label": "Qwen2.5-0.5B"},
              {"id": "Qwen/Qwen2.5-1.5B-Instruct", "label": "Qwen2.5-1.5B"},
              {"id": "Qwen/Qwen2.5-3B-Instruct", "label": "Qwen2.5-3B"},
              {"id": "Qwen/Qwen2.5-7B-Instruct", "label": "Qwen2.5-7B"}]
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

CONFIG = {
    "mode": MODE,
    "seed": 2026,                               # retrieval/visual tie-breaks; the cohort keeps the loader's seed (42)
    "output_root": os.environ.get("EVITIME_OUT", _DEFAULT_OUT),
    "resume": True, "resume_from": None, "force_steps": [],
    "auto_install_missing": True,               # installs only MISSING packages; never upgrades torch/transformers/numpy/pandas
    # ---- cohort: identical to the loader that produced notes_df ----
    "reuse_notes_df": True,                     # use a notes_df already in the namespace if present and valid (notebook use only)
    "mimic_data_root": os.environ.get("MIMIC_DATA_ROOT") or ("/kaggle/input" if Path("/kaggle/input").exists() else str(Path.cwd())),
    "cohort": {"seed": 42, "n_patients": 40, "max_notes_per_patient": 8, "min_distinct_admissions": 2,
               "csv_chunksize_metadata": 50_000, "csv_chunksize_text": 2_000, "split_ratios": (0.6, 0.2)},
    "smoke_patients": 2,
    "persist_note_text": False,                 # do not copy raw notes into RUN_DIR; they stay in the source CSVs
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
    "summary_patients": "test",                 # "demo" | "test" (held-out split) | "all"
    "summary_cutoff": "last_admission",         # history available before the last admission | "none" (all notes)
    "summary_query_uses_chief_complaint": True, # the index admission's chief complaint (known at presentation) is used ONLY as the
                                                # retrieval query, never as evidence; set False for a query with no index-admission text
    "enable_llm_verifier": True, "enable_repair": True,
    # ---- model-size comparison (longitudinal/model_comparison.py and summarization/model_comparison.py) ----
    "model_comparison": {
        "models": QWEN_SIZES,                   # one family, several sizes; identical prompt, decoding and validation
        "load_in_4bit": "auto",                 # auto: only models whose 16-bit weights do not fit (7B on a 16 GB GPU)
        "eval_split": "test", "max_eval_chunks": 400, "bootstrap": 1000, "seed": 2026,
    },
    # ---- extraction fine-tuning (longitudinal/finetune.py; LoRA, QLoRA = 4-bit base on CUDA) ----
    "finetune": {
        "student": "Qwen/Qwen2.5-1.5B-Instruct",
        "targets": "auto",                      # auto: human gold for training chunks if present, else validated teacher output
        "train_split": "dev", "val_split": "val", "max_train_examples": 1500, "max_val_examples": 150, "max_seq_len": 2048,
        "epochs": 2, "lr": 2e-4, "batch_size": 1, "grad_accum": 8, "warmup_ratio": 0.03, "weight_decay": 0.0, "max_grad_norm": 1.0,
        "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "lora_targets": LORA_TARGETS,
        "load_in_4bit": "auto",                 # auto: QLoRA on CUDA, plain LoRA on CPU
        "eval_every_steps": 100, "seed": 2026, "empty_target_fraction_max": 0.15,
    },
    # ---- summary fine-tuning (summarization/finetune.py) ----
    "summary_finetune": {
        "student": "Qwen/Qwen2.5-1.5B-Instruct",
        "train_split": "dev", "val_split": "val",
        "min_checked_claims": 3,                # a teacher summary becomes a target only if ≥ 3 of its claims pass claim checking
        "max_train_examples": 600, "max_val_examples": 60, "max_seq_len": 4608,
        "epochs": 3, "lr": 1e-4, "batch_size": 1, "grad_accum": 8, "warmup_ratio": 0.03, "weight_decay": 0.0, "max_grad_norm": 1.0,
        "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "lora_targets": LORA_TARGETS,
        "load_in_4bit": "auto", "eval_every_steps": 25, "seed": 2026,
    },
    "gold_template_chunks": 60,                 # chunks written to the (restricted) gold-annotation template
    # ---- retrieval ----
    "bm25_k1": 1.2, "bm25_b": 0.75, "rrf_k": 60, "fusion_depth": 30, "recency_weight": 0.3,
    "rerank_depth": 40, "final_k": 10, "graph_max_extra": 10, "graph_decay": 0.5, "episode_gap_days": 365,
}
if MODE == "full":
    CONFIG["cohort"].update({"n_patients": 150, "max_notes_per_patient": None})


def _deep_merge(base, extra):
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


_deep_merge(CONFIG, OVERRIDES.get("config") or {})
CODE_VERSION = "evitime-mimic-2.0.0"

RUN_DIR = Path(CONFIG["output_root"]) / f"mimic_{MODE}"
RESULTS_DIR = RUN_DIR / "results"          # aggregate, shareable outputs only
RESTRICTED_DIR = RUN_DIR / "restricted"    # anything containing clinical text; never exported
for _d in (RUN_DIR, RESULTS_DIR, RESTRICTED_DIR):
    _d.mkdir(parents=True, exist_ok=True)
if CONFIG["resume_from"] and Path(CONFIG["resume_from"]).exists() and Path(CONFIG["resume_from"]).resolve() != RUN_DIR.resolve():
    shutil.copytree(CONFIG["resume_from"], RUN_DIR, dirs_exist_ok=True)
print(f"PIPELINE={PIPELINE}  MODE={MODE}  DISPLAY_LEVEL={DISPLAY_LEVEL}  RUN_DIR={RUN_DIR}")
