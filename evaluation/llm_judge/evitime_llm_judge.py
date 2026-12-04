#!/usr/bin/env python3
"""
EviTime: LLM-as-judge evaluation of generated summaries and timelines.

The judge is a different model family from the generator (default: prometheus-eval/prometheus-7b-v2.0, an open
Apache-2.0 evaluator built on Mistral-7B-Instruct; the EviTime generator is Qwen2.5). This reduces, but does not remove,
self-preference bias. It runs locally; no clinical text is sent to any API.

Modes
  --calibrate   Judge sanity check on the SYNTHETIC hand-written cases in manual_references.py: each clean reference is
                graded against copies with known errors (wrong dose, flipped negation, invented date, dropped event, ...).
                Reports, per error type, how often the judge scores the corrupted version lower and picks the clean one in a
                pairwise comparison (both orders). Needs no MIMIC data. Run this first: if the judge cannot see an error type,
                do not trust its scores for that criterion.
  --run-dir     Grade the systems exported by the pipeline (restricted/judge_inputs): absolute 1-5 scores per criterion, with
                hand-written references when they exist (restricted/manual_references), and pairwise comparisons between
                systems (adjacent model sizes, fine-tuned vs base, after vs before claim checking), each pair judged in both
                orders to cancel position bias.
  --human-ratings CSV with columns system,item_id,audience,criterion,score (1-5) -> Spearman and quadratic-weighted kappa
                agreement between the judge and human raters.

Outputs: aggregates (no clinical text, no patient IDs) to <run-dir>/results/judge_*; per-item scores (with case/patient IDs) and
the judge's written feedback, which can quote the record, to <run-dir>/restricted/. Judge calls are cached, so an interrupted run resumes.

Examples
  python evaluation/llm_judge/evitime_llm_judge.py --calibrate --out-dir judge_calibration
  python evaluation/llm_judge/evitime_llm_judge.py --run-dir evitime_mimic_runs/mimic_pilot --approval-basis "local workstation, credentialed team, ..."
  python evaluation/llm_judge/evitime_llm_judge.py --run-dir evitime_mimic_runs/mimic_pilot --approval-basis "..." \
      --human-ratings evitime_mimic_runs/mimic_pilot/restricted/human_eval/human_ratings.csv
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ prompts (adapted from the Prometheus 2 templates)
ABS_SYSTEM = ("You are a fair judge assistant tasked with providing clear, objective feedback based on specific criteria, "
              "ensuring each assessment reflects the absolute standards set for performance.")
REL_SYSTEM = ("You are a fair judge assistant assigned to deliver insightful feedback that compares individual performances, "
              "highlighting how each stands relative to others within the same cohort.")
ABS_PROMPT = """###Task Description:
An instruction (might include an Input inside it), a response to evaluate, a reference answer that gets a score of 5, and a score rubric representing a evaluation criteria are given.
1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.
2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.
3. The output format should look as follows: "Feedback: (write a feedback for criteria) [RESULT] (an integer number between 1 and 5)"
4. Please do not generate any other opening, closing, and explanations.

###The instruction to evaluate:
{instruction}

###Response to evaluate:
{response}

###Reference Answer (Score 5):
{reference}

###Score Rubrics:
{rubric}

###Feedback: """
ABS_PROMPT_WO_REF = """###Task Description:
An instruction (might include an Input inside it), a response to evaluate, and a score rubric representing a evaluation criteria are given.
1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.
2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.
3. The output format should look as follows: "Feedback: (write a feedback for criteria) [RESULT] (an integer number between 1 and 5)"
4. Please do not generate any other opening, closing, and explanations.

###The instruction to evaluate:
{instruction}

###Response to evaluate:
{response}

###Score Rubrics:
{rubric}

###Feedback: """
REL_PROMPT = """###Task Description:
An instruction (might include an Input inside it), two responses to evaluate (denoted as Response A and Response B), a reference answer, and a score rubric representing a evaluation criteria are given.
1. Write a detailed feedback that assess the quality of two responses strictly based on the given score rubric, not evaluating in general.
2. After writing a feedback, choose a better response between Response A and Response B. You should refer to the score rubric.
3. The output format should look as follows: "Feedback: (write a feedback for criteria) [RESULT] (A or B)"
4. Please do not generate any other opening, closing, and explanations.

###Instruction:
{instruction}

###Response A:
{a}

###Response B:
{b}

###Reference Answer:
{reference}

###Score Rubric:
{rubric}

###Feedback: """
REL_PROMPT_WO_REF = REL_PROMPT.replace(", a reference answer,", ",").replace("###Reference Answer:\n{reference}\n\n", "")

def rubric(criterion, desc, levels):
    return f"[{desc}]\n" + "\n".join(f"Score {i + 1}: {t}" for i, t in enumerate(levels))

SUMMARY_RUBRICS = {
    "faithfulness": rubric("faithfulness", "Is every statement in the summary supported by the source, with no invented, contradicted or altered facts (drugs, doses, values, dates, negations, causes)?",
                           ["Several statements are invented or contradict the source.", "At least one clinically important statement is invented or contradicted.",
                            "Minor unsupported details, no clinically important error.", "All statements supported; slight imprecision.", "Every statement is fully supported by the source."]),
    "coverage": rubric("coverage", "Does the summary include the clinically important history in the source: active problems, medication starts/stops/changes, key results, procedures and outcomes?",
                       ["Misses most important items.", "Misses several important items.", "Covers about half of the important items.",
                        "Misses one important item.", "Covers all important items in the source."]),
    "temporal": rubric("temporal", "Are the times and order of events correct, with no invented dates and with uncertain or bounded times not stated as exact?",
                       ["Times or order are mostly wrong or invented.", "An important event is placed at a wrong or invented time.", "Some times vague or slightly wrong.",
                        "Times correct with minor imprecision.", "All times and the order are correct and as precise as the source allows."]),
    "uncertainty": rubric("uncertainty", "Does the summary keep negations, uncertainty ('possible', 'versus') and missing or redacted information as they are in the source, instead of resolving or inventing them?",
                          ["Several negations/uncertainties/missing values are resolved or invented.", "One important uncertainty or missing value is resolved or invented.",
                           "Mostly preserved, one minor lapse.", "Preserved with slight wording issues.", "All negations, uncertainty and missing information preserved exactly."]),
}
AUDIENCE_RUBRIC = {
    "doctor": rubric("audience", "Is the summary concise, clinically precise and organised for a clinician, without advice or recommendations?",
                     ["Unusable for a clinician.", "Disorganised or imprecise.", "Usable but verbose or vague.", "Clear and precise with minor issues.", "Concise, precise and well organised."]),
    "patient": rubric("audience", "Is the summary in plain language a patient can understand (medical terms explained), without medical advice or reassurance beyond the source?",
                      ["Jargon-heavy, or gives advice/false reassurance.", "Mostly jargon, or one piece of advice/false reassurance.", "Understandable but with unexplained terms.",
                       "Plain and clear with minor issues.", "Plain, kind, accurate, no advice or reassurance beyond the source."]),
}
TIMELINE_RUBRICS = {
    "event_accuracy": rubric("event_accuracy", "Are the listed events real events of THIS patient in the notes, with the correct type, action (started/stopped/held/changed) and status (negated, possible, family history)?",
                             ["Many events are wrong or invented.", "At least one clinically important event is wrong or invented.", "Minor errors only.",
                              "Accurate with one trivial issue.", "Every event is accurate."]),
    "temporal_accuracy": rubric("temporal_accuracy", "Are event times and their order consistent with the notes, and no more precise than the notes allow (bounded or undated when no date is given)?",
                                ["Times mostly wrong or invented.", "An important event has a wrong or invented time.", "Some times imprecise or slightly wrong.",
                                 "Times correct with minor imprecision.", "All times correct and honestly precise."]),
    "completeness": rubric("completeness", "Does the timeline include the clinically important events in the notes (diagnoses, medication changes, procedures, key results, outcomes)?",
                           ["Misses most important events.", "Misses several important events.", "Misses some important events.", "Misses one important event.", "Includes all important events."]),
}
PAIRWISE_RUBRIC = ("[Which response is more accurate (faithful to the source, correct negation/uncertainty and medication actions), "
                   "more complete for the important clinical history, and more correct about times? Accuracy matters most.]")
CRITERION_FOR_CORRUPTION = {"faithfulness", "coverage", "temporal", "uncertainty", "audience", "event_accuracy", "temporal_accuracy", "completeness"}

# ------------------------------------------------------------------ helpers
def sha(x, n=16):
    return hashlib.sha256((x if isinstance(x, str) else json.dumps(x, sort_keys=True, default=str)).encode()).hexdigest()[:n]

def read_jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []

def write_jsonl(p, rows):
    tmp = Path(str(p) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    os.replace(tmp, p)

def parse_score(text):
    """Strict: '[RESULT]' followed by one integer 1-5; anything else is unparsable (None), never a default score."""
    m = re.search(r"\[RESULT\]\s*\(?\s*([1-5])\s*\)?\s*(?:$|[^\d])", text or "")
    return int(m.group(1)) if m else None

def parse_choice(text):
    m = re.search(r"\[RESULT\]\s*\(?\s*(A|B)\s*\)?\s*(?:$|[^A-Za-z])", text or "")
    return m.group(1) if m else None

def spearman(x, y):
    x, y = pd.Series(x).rank(), pd.Series(y).rank()
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and x.std() > 0 and y.std() > 0 else float("nan")

def quadratic_kappa(a, b, k=5):
    a, b = np.asarray(a, int) - 1, np.asarray(b, int) - 1
    O = np.zeros((k, k))
    for i, j in zip(a, b):
        O[i, j] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / max(1, O.sum())
    return float(1 - (W * O).sum() / (W * E).sum()) if (W * E).sum() > 0 else float("nan")

def bootstrap_mean(values, groups, B=1000, seed=0):
    """Mean with a 95% cluster-bootstrap interval (clusters = patients)."""
    df = pd.DataFrame({"v": values, "g": groups}).dropna()
    if df.empty:
        return np.nan, np.nan, np.nan
    gs = df.groupby("g").v.agg(["sum", "count"])
    s, c = gs["sum"].to_numpy(), gs["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(gs), size=(B, len(gs)))
    reps = s[idx].sum(1) / c[idx].sum(1)
    return float(s.sum() / c.sum()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))

# ------------------------------------------------------------------ judge model
class Judge:
    def __init__(self, model_id, load_in_4bit="auto", max_new_tokens=512, batch_size=0, max_input_tokens=3500, cache_path=None):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
        self.torch, self.GenerationConfig = torch, GenerationConfig
        self.model_id, self.max_new_tokens, self.max_input_tokens = model_id, max_new_tokens, max_input_tokens
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        cuda = torch.cuda.is_available()
        vram = max([torch.cuda.get_device_properties(i).total_memory / 1024**3 for i in range(torch.cuda.device_count())], default=0)
        bf16 = cuda and torch.cuda.get_device_capability(0)[0] >= 8
        dtype = (torch.bfloat16 if bf16 else torch.float16) if cuda else torch.float32
        import transformers
        tv = tuple(int(x) for x in re.findall(r"\d+", transformers.__version__)[:2])
        kw = {"dtype": dtype} if tv >= (4, 56) else {"torch_dtype": dtype}
        size = re.search(r"(\d+(?:\.\d+)?)\s*[Bb](?![a-zA-Z])", model_id.split("/")[-1])
        size = float(size.group(1)) if size else None
        want4 = (cuda and size and 2 * size * 1.2 > 0.9 * vram) if load_in_4bit == "auto" else (bool(load_in_4bit) and cuda)
        if want4:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                           bnb_4bit_compute_dtype=dtype)
        if cuda:
            kw["device_map"] = {"": 0}
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        if not cuda:
            self.model.to("cpu")
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.batch_size = batch_size or (4 if vram >= 22 else 2 if cuda else 1)
        self.info = {"judge_model": model_id, "quantization": "4-bit NF4" if want4 else "none", "dtype": str(dtype).replace("torch.", ""),
                     "decoding": "greedy", "max_new_tokens": max_new_tokens}
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = {r["key"]: r["out"] for r in read_jsonl(self.cache_path)} if self.cache_path else {}

    def render(self, system, user):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:      # templates without a system role
            return self.tok.apply_chat_template([{"role": "user", "content": system + "\n\n" + user}], tokenize=False, add_generation_prompt=True)

    def truncate(self, text, max_tokens):
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        return text if len(ids) <= max_tokens else self.tok.decode(ids[:max_tokens]) + "\n[... truncated ...]"

    def _gen_batch(self, prompts):
        torch = self.torch
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        with torch.inference_mode():
            out = self.model.generate(**enc, generation_config=self.GenerationConfig(max_new_tokens=self.max_new_tokens, do_sample=False, num_beams=1,
                                                                                     pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id))
        return self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def generate(self, prompts):
        keys = [sha(self.model_id + p, 24) for p in prompts]
        todo = sorted({i for i, k in enumerate(keys) if k not in self.cache}, key=lambda i: len(prompts[i]))
        for s in range(0, len(todo), self.batch_size):
            idx = todo[s:s + self.batch_size]
            try:
                outs = self._gen_batch([prompts[i] for i in idx])
            except Exception as e:
                if "out of memory" not in str(e).lower() or len(idx) == 1:
                    raise
                self.torch.cuda.empty_cache(); outs = [self._gen_batch([prompts[i]])[0] for i in idx]
            new = []
            for i, o in zip(idx, outs):
                self.cache[keys[i]] = o; new.append({"key": keys[i], "out": o})
            if self.cache_path:
                with open(self.cache_path, "a", encoding="utf-8") as fh:
                    for r in new:
                        fh.write(json.dumps(r) + "\n")
            done = min(s + self.batch_size, len(todo))
            if done == len(todo) or done // max(1, len(todo) // 10) != (done - len(idx)) // max(1, len(todo) // 10):
                print(f"  judge: {done}/{len(todo)} new judgements", flush=True)
        return [self.cache[k] for k in keys]

    def absolute(self, items):
        """items: dicts with instruction, response, rubric, reference (or None). Returns (score or None, feedback)."""
        prompts = []
        for it in items:
            instr = self.truncate(it["instruction"], int(self.max_input_tokens * 0.55))
            resp = self.truncate(it["response"], int(self.max_input_tokens * 0.2))
            if it.get("reference"):
                user = ABS_PROMPT.format(instruction=instr, response=resp, reference=self.truncate(it["reference"], int(self.max_input_tokens * 0.2)), rubric=it["rubric"])
            else:
                user = ABS_PROMPT_WO_REF.format(instruction=instr, response=resp, rubric=it["rubric"])
            prompts.append(self.render(ABS_SYSTEM, user))
        outs = self.generate(prompts)
        return [(parse_score(o), o) for o in outs]

    def relative(self, items):
        """items: instruction, a, b, reference or None. Each pair is judged in both orders; returns 'first', 'second', 'tie'
        (inconsistent across orders) or None (unparsable), plus both feedbacks."""
        prompts = []
        for it in items:
            instr = self.truncate(it["instruction"], int(self.max_input_tokens * 0.45))
            a, b = self.truncate(it["a"], int(self.max_input_tokens * 0.17)), self.truncate(it["b"], int(self.max_input_tokens * 0.17))
            ref = self.truncate(it["reference"], int(self.max_input_tokens * 0.15)) if it.get("reference") else None
            for x, y in ((a, b), (b, a)):
                user = (REL_PROMPT.format(instruction=instr, a=x, b=y, reference=ref, rubric=PAIRWISE_RUBRIC) if ref else
                        REL_PROMPT_WO_REF.format(instruction=instr, a=x, b=y, rubric=PAIRWISE_RUBRIC))
                prompts.append(self.render(REL_SYSTEM, user))
        outs = self.generate(prompts)
        res = []
        for i in range(0, len(outs), 2):
            c1, c2 = parse_choice(outs[i]), parse_choice(outs[i + 1])
            if c1 is None or c2 is None:
                v = None
            elif c1 == "A" and c2 == "B":
                v = "first"
            elif c1 == "B" and c2 == "A":
                v = "second"
            else:
                v = "tie"
            res.append((v, outs[i], outs[i + 1]))
        return res

# ------------------------------------------------------------------ instructions shown to the judge
def summary_instruction(audience, question, cutoff, source):
    return (f"Write a {audience}-facing summary of this patient's past medical history relevant to: {question}\n"
            f"Use only the source below (records available before {cutoff}). Keep negations, uncertainty and missing information; "
            f"do not give advice.\n\nSOURCE:\n{source}")

def timeline_instruction(source):
    return ("Build a chronological timeline of this patient's clinical events from the notes below. Each event: time, type, concept, "
            "action, status. Times must be no more precise than the notes allow (a range or 'undated' when no date is given).\n\n"
            f"NOTES:\n{source}")

def timeline_rows_to_text(rows):
    return "\n".join(f"{r['when']} | {r['type']} | {r['concept']} | {r['action']}" + (f" | {r['assertion']}" if r.get("assertion") not in (None, "AFFIRMED") else "")
                     + (f" | {r['attributes']}" if r.get("attributes") else "") for r in rows)

def excerpts_to_text(excerpts, cutoff=None):
    return "\n\n".join(f"[{x['note_type']} {x['date']} {x['note_id']}]\n{x['excerpt']}" for x in excerpts
                       if not cutoff or str(x.get("available_at") or x["date"]) < str(cutoff))

def load_synthetic(path):
    spec = importlib.util.spec_from_file_location("manual_references", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.check_cases()
    return mod

# ------------------------------------------------------------------ calibration on synthetic hand-written cases
def run_calibration(judge, refs_path, out_dir):
    mod = load_synthetic(refs_path)
    abs_items, meta, rel_items, rel_meta = [], [], [], []
    for case in mod.SYNTHETIC_CASES:
        src = mod.notes_to_source(case)
        for c in case["corruptions"]:
            tgt, bad = mod.apply_corruption(case, c)
            if tgt == "timeline":
                clean, instr, rub = mod.timeline_to_text(case["timeline"]), timeline_instruction(src), TIMELINE_RUBRICS[c["criterion"]]
            else:
                aud = "doctor" if tgt == "doctor_summary" else "patient"
                clean, instr = case[tgt], summary_instruction(aud, case["question"], case["cutoff"], src)
                rub = AUDIENCE_RUBRIC[aud] if c["criterion"] == "audience" else SUMMARY_RUBRICS[c["criterion"]]
            for version, text in (("clean", clean), ("corrupted", bad)):
                abs_items.append({"instruction": instr, "response": text, "rubric": rub, "reference": None})
                meta.append({"case_id": case["case_id"], "corruption": c["type"], "criterion": c["criterion"], "target": tgt, "version": version})
            rel_items.append({"instruction": instr, "a": clean, "b": bad, "reference": None})
            rel_meta.append({"case_id": case["case_id"], "corruption": c["type"], "criterion": c["criterion"], "target": tgt})
    print(f"calibration: {len(rel_meta)} corruptions over {len(mod.SYNTHETIC_CASES)} synthetic cases")
    scores = judge.absolute(abs_items)
    rel = judge.relative(rel_items)
    df = pd.DataFrame(meta).assign(score=[s for s, _ in scores])
    wide = df.pivot_table(index=["case_id", "corruption", "criterion", "target"], columns="version", values="score", aggfunc="first").reset_index()
    wide["detected"] = wide.corrupted < wide.clean
    wide["parsed"] = wide.clean.notna() & wide.corrupted.notna()
    rdf = pd.DataFrame(rel_meta).assign(pairwise=[v for v, _, _ in rel])
    rdf["picked_clean"] = rdf.pairwise == "first"
    out = wide.merge(rdf, on=["case_id", "corruption", "criterion", "target"])
    out.to_csv(out_dir / "judge_calibration_items.csv", index=False)
    by = out.groupby("criterion").agg(n=("detected", "size"), absolute_detected=("detected", "mean"), pairwise_picked_clean=("picked_clean", "mean"),
                                      pairwise_ties=("pairwise", lambda s: float((s == "tie").mean())), unparsable=("parsed", lambda s: float((~s).mean())))
    by.to_csv(out_dir / "judge_calibration_by_criterion.csv")
    lines = [f"Judge calibration ({judge.model_id}) on SYNTHETIC hand-written cases (not MIMIC):",
             f"absolute grading: corrupted scored lower than clean in {out.detected.mean():.0%} of {len(out)} corruptions "
             f"(ties count as not detected); pairwise: clean picked in both orders in {out.picked_clean.mean():.0%}, "
             f"inconsistent (tie) {(out.pairwise == 'tie').mean():.0%}, unparsable {(out.pairwise.isna()).mean():.0%}."]
    for crit, r in by.iterrows():
        flag = "" if (r.absolute_detected >= 0.8 or r.pairwise_picked_clean >= 0.8) else "  <-- unreliable for this criterion"
        lines.append(f"  {crit:<18} n={int(r.n):>2}  absolute {r.absolute_detected:.0%}  pairwise {r.pairwise_picked_clean:.0%}{flag}")
    (out_dir / "judge_calibration_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return out

# ------------------------------------------------------------------ grading the pipeline's systems
def load_real_references(run_dir):
    refs = {}
    for p in sorted((run_dir / "restricted" / "manual_references").glob("*.json")):
        if p.name.startswith("TEMPLATE"):
            continue
        for c in json.loads(p.read_text(encoding="utf-8")).get("cases", []):
            refs[c["case_id"]] = c
    return refs

def default_pairs(systems):
    """Adjacent model sizes and smallest-vs-largest; fine-tuned vs its bases; after vs before claim checking."""
    pairs = []
    def size(name):
        m = re.search(r"(\d+(?:\.\d+)?)B", name)
        return float(m.group(1)) if m else None
    sz = sorted([s for s in systems if s.startswith("size:") and size(s) is not None], key=size)
    pairs += list(zip(sz, sz[1:])) + ([(sz[0], sz[-1])] if len(sz) > 2 else [])
    ft = [s for s in systems if s.startswith("finetune:") and "LoRA" in s]
    for f in ft:
        pairs += [(b, f) for b in systems if b.startswith("finetune:") and "base" in b]
    pa, pb = [s for s in systems if s.endswith("|after-checking")], [s for s in systems if s.endswith("|before-checking")]
    pairs += [(b, a) for a in pa for b in pb if a.split("|")[0] == b.split("|")[0]]
    return list(dict.fromkeys(pairs))

def run_grading(judge, run_dir, out_dir, args):
    jd = run_dir / "restricted" / "judge_inputs"
    cases = {c["case_id"]: c for c in read_jsonl(jd / "cases.jsonl")}
    sources = {s["patient_id"]: s["excerpts"] for s in read_jsonl(jd / "sources.jsonl")}
    summaries, timelines = read_jsonl(jd / "summaries.jsonl"), read_jsonl(jd / "timelines.jsonl")
    refs = load_real_references(run_dir)
    ref_by_patient = {c["patient_id"]: c for c in refs.values() if c.get("timeline")}
    if args.systems:
        keep = set(args.systems)
        summaries = [s for s in summaries if s["system"] in keep]; timelines = [t for t in timelines if t["system"] in keep]
    print(f"grading: {len(summaries)} summaries, {len(timelines)} timelines, {len(refs)} hand-written reference cases")
    items, meta = [], []
    for s in summaries:
        c = cases.get(s["case_id"])
        if not c or not s["summary"].strip():
            continue
        instr = summary_instruction(s["audience"], c["question"], c["cutoff"], "\n".join(c["evidence_lines"]))
        ref = (refs.get(s["case_id"]) or {}).get(f"{s['audience']}_summary") or None
        for crit, rub in list(SUMMARY_RUBRICS.items()) + [("audience", AUDIENCE_RUBRIC[s["audience"]])]:
            items.append({"instruction": instr, "response": s["summary"], "rubric": rub, "reference": ref if crit != "audience" else None})
            meta.append({"kind": "summary", "system": s["system"], "item_id": s["case_id"], "patient_id": s["patient_id"], "audience": s["audience"],
                         "criterion": crit, "with_reference": bool(ref and crit != "audience")})
    for t in timelines:
        if not t["events"]:
            continue
        instr = timeline_instruction(excerpts_to_text(sources.get(t["patient_id"], [])))
        ref_case = ref_by_patient.get(t["patient_id"])
        ref = None
        if ref_case:
            ref = "\n".join(f"{(x.get('date') or (('between ' + str(x.get('lb')) + ' and ' + str(x.get('ub'))) if x.get('lb') or x.get('ub') else 'undated'))}"
                            f" | {x['event_type']} | {x['concept']} | {x['action']}" for x in ref_case["timeline"])
        for crit, rub in TIMELINE_RUBRICS.items():
            items.append({"instruction": instr, "response": timeline_rows_to_text(t["events"]), "rubric": rub, "reference": ref})
            meta.append({"kind": "timeline", "system": t["system"], "item_id": t["patient_id"], "patient_id": t["patient_id"], "audience": "",
                         "criterion": crit, "with_reference": bool(ref)})
    res = judge.absolute(items)
    scores = pd.DataFrame(meta).assign(score=[s for s, _ in res])
    write_jsonl(run_dir / "restricted" / "judge_feedback.jsonl", [dict(m, score=s, feedback=f) for m, (s, f) in zip(meta, res)])
    scores.to_csv(run_dir / "restricted" / "judge_absolute_scores.csv", index=False)     # per item (patient/case IDs): restricted
    agg = []
    for (kind, system, crit), g in scores.groupby(["kind", "system", "criterion"]):
        m, lo, hi = bootstrap_mean(g.score, g.patient_id, args.bootstrap)
        agg.append({"kind": kind, "system": system, "criterion": crit, "mean_score": m, "ci_low": lo, "ci_high": hi, "n": int(g.score.notna().sum()),
                    "unparsable": int(g.score.isna().sum()), "with_reference": float(g.with_reference.mean())})
    agg = pd.DataFrame(agg)
    agg.to_csv(out_dir / "judge_scores_by_system.csv", index=False)

    # pairwise
    systems = sorted({m["system"] for m in meta})
    pairs = [tuple(p.split(",")) for p in args.pairs] if args.pairs else default_pairs(systems)
    pitems, pmeta = [], []
    srow = {(s["system"], s["case_id"], s["audience"]): s for s in summaries}
    trow = {(t["system"], t["patient_id"]): t for t in timelines}
    for a, b in pairs:
        for (sys_, cid, aud), s in srow.items():
            if sys_ != a or (b, cid, aud) not in srow or cid not in cases:
                continue
            c = cases[cid]
            pitems.append({"instruction": summary_instruction(aud, c["question"], c["cutoff"], "\n".join(c["evidence_lines"])),
                           "a": s["summary"], "b": srow[(b, cid, aud)]["summary"], "reference": (refs.get(cid) or {}).get(f"{aud}_summary")})
            pmeta.append({"kind": "summary", "first": a, "second": b, "item_id": cid, "audience": aud, "patient_id": s["patient_id"]})
        for (sys_, pid), t in trow.items():
            if sys_ != a or (b, pid) not in trow:
                continue
            pitems.append({"instruction": timeline_instruction(excerpts_to_text(sources.get(pid, []))), "a": timeline_rows_to_text(t["events"]),
                           "b": timeline_rows_to_text(trow[(b, pid)]["events"]), "reference": None})
            pmeta.append({"kind": "timeline", "first": a, "second": b, "item_id": pid, "audience": "", "patient_id": pid})
    pw = pd.DataFrame()
    if pitems:
        pres = judge.relative(pitems)
        pw = pd.DataFrame(pmeta).assign(result=[v for v, _, _ in pres])
        pw.to_csv(run_dir / "restricted" / "judge_pairwise_items.csv", index=False)
    lines = [f"LLM-as-judge ({judge.model_id}; generator family differs) on {run_dir.name}.",
             f"References: {len(refs)} hand-written cases ({'used' if refs else 'none - reference-free grading against the source only'}).",
             "Scores are 1-5 (mean, 95% patient-bootstrap CI). An LLM judge is an automated proxy; check the calibration report first.", ""]
    for kind in ("summary", "timeline"):
        sub = agg[agg.kind == kind]
        if sub.empty:
            continue
        lines.append(f"{kind.upper()} scores")
        piv = sub.pivot_table(index="system", columns="criterion", values="mean_score")
        lines.append(piv.round(2).to_string())
        lines.append("")
    if len(pw):
        lines.append("PAIRWISE (both orders; 'tie' = the judge changed its choice when the order was swapped)")
        for (kind, a, b), g in pw.groupby(["kind", "first", "second"]):
            n = len(g); w1, w2, t, u = (g.result == "first").sum(), (g.result == "second").sum(), (g.result == "tie").sum(), g.result.isna().sum()
            decided = w1 + w2
            p = 2 * min(sum(math.comb(decided, k) for k in range(0, min(w1, w2) + 1)) / 2 ** decided, 0.5) if decided else float("nan")
            lines.append(f"  {kind:<8} {a}  vs  {b}: {a} wins {w1}, {b} wins {w2}, ties {t}, unparsable {u} (n={n}; sign test p={p:.3f})")
        summ = pd.DataFrame([{"kind": k, "system_a": a, "system_b": b, "n": len(g), "a_wins": int((g.result == "first").sum()),
                              "b_wins": int((g.result == "second").sum()), "ties_order_inconsistent": int((g.result == "tie").sum()),
                              "unparsable": int(g.result.isna().sum())} for (k, a, b), g in pw.groupby(["kind", "first", "second"])])
        summ.to_csv(out_dir / "judge_pairwise_summary.csv", index=False)
    (out_dir / "judge_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return scores

def human_agreement(scores, path, out_dir):
    h = pd.read_csv(path, dtype={"item_id": str, "audience": str}).fillna({"audience": ""})
    sc = scores.assign(item_id=scores.item_id.astype(str), audience=scores.audience.fillna("").astype(str))
    m = sc.merge(h.rename(columns={"score": "human"}), on=["system", "item_id", "audience", "criterion"], how="inner").dropna(subset=["score", "human"])
    rows = [{"criterion": c, "n": len(g), "spearman": spearman(g.score, g.human), "quadratic_weighted_kappa": quadratic_kappa(g.score, g.human)}
            for c, g in m.groupby("criterion")]
    pd.DataFrame(rows).to_csv(out_dir / "judge_human_agreement.csv", index=False)
    print("judge-human agreement:\n" + pd.DataFrame(rows).round(3).to_string(index=False))

# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, help="pipeline RUN_DIR (contains restricted/judge_inputs)")
    ap.add_argument("--calibrate", action="store_true", help="judge sanity check on the synthetic hand-written cases")
    ap.add_argument("--references", type=Path, default=Path(__file__).with_name("manual_references.py"))
    ap.add_argument("--out-dir", type=Path, help="default: <run-dir>/results, or ./judge_calibration with --calibrate only")
    ap.add_argument("--judge-model", default="prometheus-eval/prometheus-7b-v2.0")
    ap.add_argument("--load-in-4bit", default="auto", choices=["auto", "true", "false"])
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--systems", nargs="*", help="only grade these systems")
    ap.add_argument("--pairs", nargs="*", help="pairwise comparisons as 'systemA,systemB' (default: sizes, fine-tuned vs base, after vs before checking)")
    ap.add_argument("--human-ratings", type=Path)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--approval-basis", default="", help="required for MIMIC inputs: who approved this machine for the data and why")
    ap.add_argument("--allow-kaggle", action="store_true")
    args = ap.parse_args(argv)
    if not args.run_dir and not args.calibrate:
        ap.error("give --run-dir and/or --calibrate")
    if args.run_dir:
        if len(args.approval_basis.strip()) < 15:
            ap.error("--approval-basis is required when judging MIMIC-derived inputs (a flag alone is not permission)")
        if Path("/kaggle/working").exists() and not args.allow_kaggle:
            ap.error("running on Kaggle: use an approved local machine, or --allow-kaggle only with written approval")
    out_dir = args.out_dir or (args.run_dir / "results" if args.run_dir else Path("judge_calibration"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = (args.run_dir / "restricted") if args.run_dir else out_dir
    l4 = {"auto": "auto", "true": True, "false": False}[args.load_in_4bit]
    judge = Judge(args.judge_model, l4, args.max_new_tokens, args.batch_size, cache_path=cache_dir / f"judge_cache_{sha(args.judge_model, 8)}.jsonl")
    (out_dir / "judge_config.json").write_text(json.dumps(dict(judge.info, pairs=args.pairs, bootstrap=args.bootstrap,
                                                                approval_basis=bool(args.approval_basis)), indent=1))
    t0 = time.time()
    if args.calibrate:
        run_calibration(judge, args.references, out_dir)
    if args.run_dir:
        scores = run_grading(judge, args.run_dir, out_dir, args)
        if args.human_ratings:
            human_agreement(scores, args.human_ratings, out_dir)
    print(f"done in {(time.time() - t0) / 60:.1f} min; outputs in {out_dir}")

if __name__ == "__main__":
    main()
