"""§5-§6: the MIMIC-IV-Note cohort (reuse notes_df or reproduce it from the CSVs) and encounters.

Stage file (run by every pipeline through common/runner.py, in one shared namespace with the other stages).
Uses: CONFIG, MODE, run_step, sha, log (common/environment.py)
Defines: NOTES, NOTE_TEXT, NOTE_AVAIL, NOTE_CHART, NOTE_TYPE, NOTE_PATIENT, COHORT_MANIFEST, DATA_FP, COHORT_STATS, ENCOUNTERS, ENC_INFO, encounter_cutoff
"""

# ## 5. Cohort: reuse the loaded `notes_df`, or reproduce it from the MIMIC-IV-Note CSVs
#
# **Reuse.** If `notes_df` (from your own loader, e.g. when the stages are run from a notebook) is already in the namespace with the expected columns, it is used directly; nothing is reloaded. The command-line pipelines reproduce the cohort from the CSVs.
#
# **Reproduce.** Otherwise the loader below repeats your cohort selection exactly: discharge metadata read in 50,000-row chunks without text; patients with ≥ 2 distinct `hadm_id`s are eligible; 40 are drawn with `numpy.random.default_rng(42)`; per patient all discharge notes (if more than the cap, the first half and last half of the cap), then the latest radiology reports up to the cap; text is streamed in 2,000-row chunks only for the selected note IDs; `available_at = storetime`, or `charttime + 1 day` when storetime is missing; a patient-disjoint 60/20/20 split with the same seed. Set `max_notes_per_patient=None` for complete histories.
#
# **What MIMIC-IV-Note is and is not.** Only discharge summaries and radiology reports. It is not a complete record of outpatient visits, prescriptions or progress notes. De-identification replaces names and most dates with `___`, and admission dates are not in the note tables. So a "longitudinal history" here means *the discharge and radiology documentation that exists*, and many event dates can only be bounded, not fixed.
#
# Nothing in this section prints note text. A manifest of IDs, timestamps and text hashes (no text) is saved for reproducibility; the raw text is **not** copied into `RUN_DIR` (`persist_note_text=False`).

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
        raise FileNotFoundError(f"Missing MIMIC-IV-Note tables: {sorted(missing)} under {root}. Pass --data-root (or set MIMIC_DATA_ROOT) to the folder that contains them.")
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
    COHORT_SOURCE = "reused notes_df from the namespace"
    COHORT_SUMMARY = globals().get("cohort_summary", {})
else:
    log("no notes_df in the namespace: reproducing the cohort from the MIMIC-IV-Note CSVs")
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

# ## 6. Encounters
#
# An encounter is a `hadm_id` within a patient. Notes without a `hadm_id` (common for radiology outside an admission) become their own single-note encounter, so they are never merged into an admission they do not belong to. The admission start time is **not** available from MIMIC-IV-Note; for each encounter we store the earliest and latest note times and the discharge-summary time. The earliest note time is an upper bound on the admission start, not the admission start itself.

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

def encounter_cutoff(pid, enc_id):
    """History available before an encounter = notes available before the encounter's earliest note."""
    info = ENC_INFO[enc_id]
    assert info["patient_id"] == pid, "encounter belongs to another patient"
    return str(info["first_note_time"])
