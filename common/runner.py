"""Runs EviTime pipeline stages in order, in one shared namespace.

Each stage is a plain Python file (common/*.py, longitudinal/*.py, summarization/*.py, evaluation/*.py) that reads the objects
earlier stages defined (NOTES, CHUNKS, FACTS, EVENTS, ...) and defines new ones, like the cells of a notebook. The file header
of every stage lists what it uses and defines. Every expensive step inside a stage goes through `run_step`
(common/environment.py), which checkpoints its output under RUN_DIR/restricted/<step>/, so a pipeline that repeats a stage of
another pipeline reloads it from disk instead of recomputing it.

The entry scripts (longitudinal/run_longitudinal.py, summarization/run_summarization.py, evaluation/run_evaluation.py) only
choose the list of stages and pass the command-line options here.
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Shared stages, in order. Every pipeline starts with these.
COMMON = ["common/config.py", "common/environment.py", "common/cohort.py", "common/preprocess.py",
          "common/evaluation_set.py", "common/llm_runtime.py", "common/stats.py"]
# Building the longitudinal record (facts -> times -> events/graph -> search -> timeline).
LONGITUDINAL_CORE = ["longitudinal/fact_schema.py", "longitudinal/extraction.py", "longitudinal/temporal.py",
                     "longitudinal/events_graph.py", "longitudinal/retrieval.py", "longitudinal/timeline.py"]
# Doctor/patient summaries with claim checking (needs the longitudinal record).
SUMMARIZATION_CORE = ["summarization/summaries.py", "summarization/claim_checking.py"]
FINISH = ["common/finish.py"]


def base_parser(description):
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("data use (required for MIMIC; read README 'Data use' first)")
    g.add_argument("--authorized", action="store_true",
                   help="you confirm this machine is permitted to process MIMIC-IV-Note under the PhysioNet DUA and your institution's rules")
    g.add_argument("--approval-basis", default="", help="who approved this environment and why (≥ 15 characters); a flag alone is not permission")
    g.add_argument("--allow-kaggle", action="store_true", help="only with written approval to process MIMIC on Kaggle")
    r = ap.add_argument_group("run")
    r.add_argument("--mode", choices=["smoke", "pilot", "full"], default="pilot", help="smoke: 2 patients; pilot: 40-patient cohort; full: larger cohort")
    r.add_argument("--data-root", help="folder containing physionet.org/files/mimic-iv-note/2.2/note (or the note CSVs); default $MIMIC_DATA_ROOT or .")
    r.add_argument("--out", help="output root (default $EVITIME_OUT or ./evitime_mimic_runs); RUN_DIR = <out>/mimic_<mode>")
    r.add_argument("--display-level", choices=["aggregate", "structured", "full"], default="structured",
                   help="'full' prints clinical text: private local viewing only")
    r.add_argument("--llm-model", help="main model (HF id or local path); default auto: Qwen2.5-7B-Instruct on ≥ 22 GB GPUs, else 3B")
    r.add_argument("--extractor", choices=["auto", "llm", "rule"], help="'rule' = CPU debugging only (no summaries, no LLM stages)")
    r.add_argument("--config", type=Path, help="JSON file with CONFIG overrides (deep-merged)")
    r.add_argument("--force-steps", nargs="*", default=[], help="checkpointed step names to recompute (e.g. 13_extraction)")
    return ap


def overrides_from_args(args, pipeline, **extra):
    cfg = json.loads(Path(args.config).read_text()) if args.config else {}
    for key, val in (("mimic_data_root", args.data_root), ("output_root", args.out), ("llm_model_id", args.llm_model),
                     ("extractor", args.extractor)):
        if val:
            cfg[key] = str(val)
    if args.force_steps:
        cfg["force_steps"] = list(args.force_steps)
    return dict(pipeline=pipeline, mode=args.mode, display_level=args.display_level, authorized=args.authorized,
                approval_basis=args.approval_basis, allow_kaggle=args.allow_kaggle, config=cfg, **extra)


def run_stages(stages, overrides, namespace=None):
    """Execute the stage files in order in one namespace; returns the namespace (all objects the stages defined)."""
    ns = namespace if namespace is not None else {"__name__": "evitime_pipeline"}
    ns["OVERRIDES"] = overrides
    t_all = time.time()
    for rel in stages:
        path = Path(rel) if Path(rel).is_absolute() else REPO / rel
        print(f"\n{'=' * 24} {path.relative_to(REPO) if path.is_relative_to(REPO) else path} {'=' * 24}", flush=True)
        t0 = time.time()
        # compile with the real path so tracebacks point at the stage file and run_step can read each step's source
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)
        print(f"[stage done in {time.time() - t0:.1f}s]", flush=True)
    print(f"\nAll {len(stages)} stages finished in {(time.time() - t_all) / 60:.1f} min.", flush=True)
    return ns


def main(stages, overrides):
    try:
        run_stages(stages, overrides)
    except PermissionError as e:          # data-use preflight refused: a clear message, not a traceback
        print(f"\nSTOPPED by the data-use preflight: {e}", file=sys.stderr)
        sys.exit(2)
