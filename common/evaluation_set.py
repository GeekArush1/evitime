"""Evaluation set shared by all pipelines: summary cases, held-out evaluation chunks, gold/reference templates,
judge-input helpers and the safe aggregate export.

Stage file (run by every pipeline through common/runner.py, in one shared namespace with the other stages).
Uses: NOTES, ENCOUNTERS, ENC_INFO, encounter_cutoff, NOTE_TEXT, CHUNKS, SENTS, SECTION_SPANS (earlier common stages)
Defines: SUMMARY_CASES, DEMO_PID, EVAL_CHUNKS, EVAL_PATIENTS, EVAL_CHUNK_IDS, JUDGE_DIR, GOLD_DIR, MANUAL_DIR, MANUAL_REFS, GOLD_EXTRACTION,
         slug, read_jsonl, write_jsonl, upsert_jsonl, timeline_record, source_excerpts, summary_rows, scan_for_note_text, export_aggregate
"""

# Summary cases (one per held-out patient with ≥ 2 admissions; the history before the last admission). Defined here because the
# evaluation set below keeps these patients first, and the summarization pipeline generates for exactly these cases.
def make_summary_case(pid, enc_row, use_cutoff=True):
    """One summary case: the history available before admission `enc_row` (a row of ENCOUNTERS with a discharge summary)."""
    cutoff = encounter_cutoff(pid, enc_row.encounter_id) if use_cutoff else "9999-12-31 23:59:59"
    cc = re.search(r"Chief Complaint:\s*([^\n]+)", NOTE_TEXT[enc_row.discharge_note_id], re.I) if CONFIG["summary_query_uses_chief_complaint"] else None
    cc_text = cc.group(1).strip() if cc and "___" not in cc.group(1) else ""
    q = (f"{cc_text}. " if cc_text else "") + "Summarise the relevant past history: problems, medications, investigations, procedures and outcomes."
    return {"case_id": f"{pid}:{enc_row.encounter_id}", "patient_id": pid, "index_encounter": enc_row.encounter_id, "cutoff": cutoff, "question": q}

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
        cases.append(make_summary_case(pid, encs.iloc[-1], CONFIG["summary_cutoff"] == "last_admission"))
    return cases, demo

SUMMARY_CASES, DEMO_PID = summary_cases()
print(f"summary cases: {len(SUMMARY_CASES)} ({CONFIG['summary_patients']}); demo patient: {DEMO_PID}")

# ## 27. Evaluation set, gold templates and helpers for the LLM-as-judge and human-evaluation inputs (restricted)
#
# **Evaluation set (shared by the model comparisons and the fine-tuning evaluations).** Whole held-out (test-split) patients are added in a fixed random order until `max_eval_chunks` is reached, so every evaluated patient has a complete record and timeline, and the bootstrap can resample patients. No evaluation chunk is ever used for training (fine-tuning trains on the `dev` split only).
#
# **Gold templates (optional, strongly recommended).** Accuracy can only be measured against human annotations. Two templates are written under `restricted/gold/` and `restricted/manual_references/` (never exported):
# * `gold_extraction_TEMPLATE.jsonl`: evaluation chunks with their text and an empty fact list. An annotator with credentialed access copies it to `gold_extraction.jsonl`, writes the facts (same fields as the extraction schema, §8) and sets `"annotated": true`. Rows in the test split are used **only** for evaluation; rows in the training split may be used as fine-tuning targets.
# * `TEMPLATE_real_cases.json`: five test patients (with their summary cutoff) to receive a hand-written doctor summary, patient summary and timeline. Filled copies (any other `*.json` in that folder) are used as references by the model comparison (timeline scores) and by `evaluation/llm_judge/evitime_llm_judge.py`.
#
# **Judge inputs** (`restricted/judge_inputs/`, JSONL): `cases` (question, cutoff and the evidence lines given to the generator), `sources` (key-section excerpts of each patient's notes), `summaries` and `timelines` (one row per system). `evaluation/judge_inputs.py` writes the main pipeline's outputs; the model-comparison and fine-tuning stages add one system per model. The judge script and the human-evaluation kit never need the pipeline's code.

JUDGE_DIR = RESTRICTED_DIR / "judge_inputs"; JUDGE_DIR.mkdir(parents=True, exist_ok=True)
GOLD_DIR = RESTRICTED_DIR / "gold"; GOLD_DIR.mkdir(parents=True, exist_ok=True)
MANUAL_DIR = RESTRICTED_DIR / "manual_references"; MANUAL_DIR.mkdir(parents=True, exist_ok=True)
JUDGE_SECTIONS = ("CC", "HPI", "PMH", "COURSE", "MEDS_ADMISSION", "MEDS_DISCHARGE", "DIAGNOSES", "INDICATION", "FINDINGS", "IMPRESSION")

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
    Called at the end of every pipeline (common/finish.py)."""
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
