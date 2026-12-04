"""§7: sections, sentences with offsets, copy-forward links, lab lines and extraction chunks.

Stage file (run by every pipeline through common/runner.py, in one shared namespace with the other stages).
Uses: NOTES, NOTE_TEXT (common/cohort.py)
Defines: SENTS, CHUNKS, SECTION_SPANS, section_at, PREP_STATS
"""

# ## 7. Preprocessing: sections, sentences with offsets, copy-forward links, lab tables, extraction chunks
#
# * **Sections.** Known discharge headers (Chief Complaint, History of Present Illness, Past Medical History, Medications on Admission, Brief Hospital Course, Discharge Medications, Discharge Diagnosis, ...) and radiology headers (EXAMINATION, INDICATION, TECHNIQUE, COMPARISON, FINDINGS, IMPRESSION) are recognised from a whitelist. Other "Word:" lines (e.g. "Mental Status:") do not start a new section, which avoids fragmenting the note.
# * **Sentences.** Split on line breaks and sentence-final punctuation (not on decimals), each with exact character offsets into the immutable note text. Over-long lines are split at commas or spaces.
# * **Copy-forward.** A sentence whose normalised text appeared in an earlier note of the same patient is linked to that first note. It is **kept** (mentions are evidence), and duplicates are grouped later at the event level.
# * **Lab tables.** MIMIC "Pertinent Results" lines such as `07:20AM BLOOD WBC-12.3* Hgb-9.4* ...` are detected and parsed by a deterministic parser (§12). They are not sent to the LLM: the parser is exact, and the tables would otherwise dominate generation cost.
# * **Chunks.** Consecutive extractable sentences are packed up to `chunk_max_chars`; a chunk never spans a skipped section or lab line, so every chunk is a contiguous slice of the source note. Administrative headers, follow-up appointments, radiology technique and comparison sections are skipped.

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
