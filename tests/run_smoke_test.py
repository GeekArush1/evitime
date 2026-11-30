#!/usr/bin/env python3
"""End-to-end smoke test of every pipeline on a CPU, with INVENTED data and tiny models. No MIMIC data, no downloads, no GPU.

What it does (in --work, default ./.smoke_test):
  1. writes invented MIMIC-IV-Note-format CSVs (tests/make_fake_mimic.py) and tiny random models (tests/make_tiny_models.py);
  2. runs the four pipelines as separate processes on the same RUN_DIR, exactly as a user would, except that generation is replaced
     by a scripted LLM (tests/mock_llm_stage.py):
       longitudinal  --compare-models --finetune
       summarization --compare-models --finetune
       evaluation
  3. runs the LLM judge (--calibrate and --run-dir) with scripted judge outputs, the human-evaluation kit with SYNTHETIC test ratings
     (random scores, only to exercise the code), and the judge-human agreement;
  4. runs the GUI's own test suite (gui/tests) unless --skip-gui;
  5. checks: every software test passed, the expected result files exist, the aggregate export was not refused, and no sentence of
     the invented notes appears in any aggregate result file.

Every number produced here is meaningless (random models, scripted outputs). It verifies that the code runs, not how well it works.

Usage
  python tests/run_smoke_test.py                 # full test (about 10-20 min on a laptop CPU)
  python tests/run_smoke_test.py --mode smoke    # 2 patients, faster
"""
import argparse
import importlib.util
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TESTS = REPO / "tests"
APPROVAL = "Smoke test on invented MIMIC-format files; no real patient data"


def sh(cmd, **kw):
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    t0 = time.time()
    r = subprocess.run([str(c) for c in cmd], **kw)
    print(f"[exit {r.returncode} after {time.time() - t0:.0f}s]", flush=True)
    if r.returncode != 0:
        raise SystemExit(f"FAILED: {' '.join(str(c) for c in cmd)}")
    return r


def test_config(work):
    m = work / "models"
    sizes = [{"id": str(m / "sizes" / f"tiny-{s}"), "label": f"tiny-{s}"} for s in ("0.5B", "1.5B", "3B", "7B")]
    small_ft = {"student": str(m / "sizes" / "tiny-1.5B"), "max_seq_len": 32768, "epochs": 1, "grad_accum": 4}
    return {"output_root": str(work / "runs"), "mimic_data_root": str(work / "data"), "extractor": "llm",
            "llm_model_id": str(m / "tiny_qwen"), "embed_model_id": str(m / "tiny_bert"), "rerank_model_id": str(m / "tiny_rerank"),
            "model_comparison": {"models": sizes, "bootstrap": 200},
            "finetune": dict(small_ft, max_train_examples=40, max_val_examples=8, eval_every_steps=4),
            "summary_finetune": dict(small_ft, max_train_examples=24, max_val_examples=6, eval_every_steps=3)}


def child(pipeline, mode, work, flags):
    """Runs one pipeline in this process with the scripted LLM injected after common/llm_runtime.py."""
    sys.path.insert(0, str(REPO))
    from common.runner import run_stages
    entry = {"longitudinal": "longitudinal/run_longitudinal.py", "summarization": "summarization/run_summarization.py",
             "evaluation": "evaluation/run_evaluation.py"}[pipeline]
    spec = importlib.util.spec_from_file_location(f"entry_{pipeline}", REPO / entry)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    stages = mod.stages_for(**flags)
    stages.insert(stages.index("common/llm_runtime.py") + 1, str(TESTS / "mock_llm_stage.py"))
    run_stages(stages, {"pipeline": pipeline, "mode": mode, "display_level": "structured", "authorized": True, "approval_basis": APPROVAL,
                        "config": test_config(work), "needs_peft": bool(flags.get("finetune"))})


def scripted_judge(argv):
    """Runs evitime_llm_judge.main with scripted outputs: corrupted texts score lower, so calibration has something to detect."""
    spec = importlib.util.spec_from_file_location("evitime_llm_judge", REPO / "evaluation/llm_judge/evitime_llm_judge.py")
    J = importlib.util.module_from_spec(spec); spec.loader.exec_module(J)
    refs = J.load_synthetic(REPO / "evaluation/llm_judge/manual_references.py")
    clean = {refs.timeline_to_text(c["timeline"]) for c in refs.SYNTHETIC_CASES} | {c[k] for c in refs.SYNTHETIC_CASES for k in ("doctor_summary", "patient_summary")}

    def fake(self, prompts):
        out = []
        for p in prompts:
            h = sum(map(ord, p)) % 97
            if "###Response A:" in p:
                a = p.split("###Response A:")[1].split("###Response B:")[0].strip()
                b = p.split("###Response B:")[1].split("###")[0].strip()
                choice = "A" if a in clean and b not in clean else "B" if b in clean and a not in clean else "AB"[h % 2]
                out.append(f"Feedback: compared. [RESULT] {choice}" if h % 13 else "Feedback: undecided")
            else:
                r = p.split("###Response to evaluate:")[1].split("###")[0].strip()
                out.append(f"Feedback: assessed. [RESULT] {5 if r in clean else 2 + h % 3}" if h % 19 else "Feedback: no score")
        return out
    J.Judge._gen_batch = fake
    J.main(argv)


def fill_synthetic_ratings(run_dir, seed=0):
    """SYNTHETIC test ratings (random, correlated between raters) so the scoring code runs. Never use for reporting."""
    import pandas as pd
    rng = random.Random(seed)
    latent = {}
    for f in sorted((run_dir / "restricted/human_eval/packets").glob("*/ratings_*.csv")):
        df = pd.read_csv(f, dtype=str).fillna("")
        scores = []
        for r in df.itertuples():
            base = latent.setdefault((r.item_uid, r.criterion), rng.randint(2, 5))
            scores.append("" if rng.random() < 0.02 else str(min(5, max(1, base + rng.choice([-1, 0, 0, 0, 1])))))
        df["score"] = scores
        df.to_csv(f, index=False)


def check_outputs(run_dir, data_root, mode):
    import pandas as pd
    res = run_dir / "results"
    tests = pd.read_csv(res / "software_tests.csv")
    assert tests.passed.all(), f"software tests failed:\n{tests[~tests.passed]}"
    expected = ["processing_summary.json", "verification_stats.json", "demonstration_counts.json", "model_configuration_table.csv",
                "implementation_status.csv", "extraction_model_comparison_metrics.csv", "extraction_model_comparison_report.txt",
                "extraction_finetune_metrics.csv", "extraction_finetune_training.json", "summary_model_comparison_metrics.csv",
                "summary_finetune_metrics.csv", "summary_finetune_training.json", "judge_scores_by_system.csv", "judge_human_agreement.csv",
                "human_eval_scores_by_system.csv", "human_eval_agreement.csv", "human_eval_pairwise.csv"]
    if mode == "smoke":      # 2 patients: no training split, so both fine-tuning stages report "not completed" and the run continues
        expected = [f for f in expected if "finetune" not in f]
    missing = [f for f in expected if not (res / f).exists()]
    assert not missing, f"missing result files: {missing}"
    assert (run_dir / "evitime_results_aggregate.zip").exists(), "aggregate export missing or refused"
    em = pd.read_csv(res / "extraction_model_comparison_metrics.csv")
    assert em.system.nunique() == 4, em.system.unique()
    sm = pd.read_csv(res / "summary_model_comparison_metrics.csv")
    assert sm.system.nunique() == 4, sm.system.unique()
    if mode != "smoke":
        assert any("LoRA" in s for s in pd.read_csv(res / "extraction_finetune_metrics.csv").system)
        assert any("LoRA" in s for s in pd.read_csv(res / "summary_finetune_metrics.csv").system)
    js = pd.read_csv(res / "judge_scores_by_system.csv")
    assert {"summary", "timeline"} <= set(js.kind), js.kind.unique()
    # no sentence (≥ 40 characters) of the invented notes in any aggregate result file
    notes = []
    for f in sorted((data_root).rglob("*.csv*")):
        if f.name.startswith(("discharge", "radiology")) and "detail" not in f.name:
            notes += pd.read_csv(f).text.dropna().tolist()
    probes = {s.strip() for t in notes for s in re.split(r"(?<=[.!?])\s+|\n", t) if len(s.strip()) >= 40}
    leaks = [str(p) for p in res.rglob("*") if p.suffix in (".csv", ".txt", ".json", ".md")
             and any(s in p.read_text(errors="ignore") for s in probes)]
    assert not leaks, f"note text found in aggregate results: {leaks}"
    # no patient identifier (subject_id) in any aggregate result file
    ids = {str(i) for f in sorted(data_root.rglob("discharge.csv*")) for i in pd.read_csv(f).subject_id}
    id_hits = [str(p) for p in res.rglob("*") if p.suffix in (".csv", ".txt", ".json", ".md")
               and any(i in p.read_text(errors="ignore") for i in ids)]
    assert not id_hits, f"patient identifiers found in aggregate results: {id_hits}"
    print(f"checks passed: {len(tests)} software tests, {len(expected)} result files, export ok, no note text or patient IDs in {res}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=REPO / ".smoke_test")
    ap.add_argument("--mode", choices=["smoke", "pilot"], default="pilot")
    ap.add_argument("--fresh", action="store_true", help="delete the work folder first")
    ap.add_argument("--skip-gui", action="store_true")
    ap.add_argument("--_child", nargs=2, metavar=("PIPELINE", "FLAGS_JSON"), help=argparse.SUPPRESS)
    ap.add_argument("--_judge", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = ap.parse_args()
    work = args.work.resolve()
    if args._child:
        return child(args._child[0], args.mode, work, json.loads(args._child[1]))
    if args._judge is not None:
        return scripted_judge(args._judge)

    t0 = time.time()
    if args.fresh and work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    if not (work / "models" / "sizes" / "tiny-7B").exists():
        sh([py, TESTS / "make_tiny_models.py", work / "models"])
    if not (work / "data" / "physionet.org").exists():
        sh([py, TESTS / "make_fake_mimic.py", work / "data"])
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MPLBACKEND="Agg")
    me = [py, Path(__file__).resolve(), "--work", work, "--mode", args.mode]
    for pipeline, flags in (("longitudinal", {"compare_models": True, "finetune": True}),
                            ("summarization", {"compare_models": True, "finetune": True}),
                            ("evaluation", {})):
        sh(me + ["--_child", pipeline, json.dumps(flags)], env=env)
    run_dir = work / "runs" / f"mimic_{args.mode}"

    judge = me + ["--_judge", "--judge-model", work / "models" / "tiny_qwen", "--load-in-4bit", "false", "--bootstrap", "200"]
    sh(judge + ["--calibrate", "--out-dir", work / "judge_calibration"], env=env)
    sh([py, REPO / "evaluation/human_eval/make_rating_sheets.py", "--run-dir", run_dir, "--raters", "R1", "R2", "R3",
        "--approval-basis", APPROVAL, "--max-cases", "4", "--force"], env=env)
    fill_synthetic_ratings(run_dir)
    sh([py, REPO / "evaluation/human_eval/score_human_ratings.py", "--run-dir", run_dir, "--bootstrap", "200"], env=env)
    sh(judge + ["--run-dir", run_dir, "--approval-basis", APPROVAL, "--human-ratings", run_dir / "restricted/human_eval/human_ratings.csv"], env=env)
    if not args.skip_gui:
        sh([py, "-m", "pytest", "-q"], cwd=REPO / "gui", env=env)
    check_outputs(run_dir, work / "data", args.mode)
    print(f"\nSMOKE TEST PASSED in {(time.time() - t0) / 60:.1f} min (work folder: {work})")


if __name__ == "__main__":
    main()
