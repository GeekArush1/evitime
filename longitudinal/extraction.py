"""§10, §12, §13: extraction prompt, deterministic lab parser (+ CPU-only rule extractor), resumable extraction run and
internal validation.

Stage file (run by every pipeline through common/runner.py, in one shared namespace with the other stages).
Uses: CHUNKS, NOTES, LocalLLM/get_llm, validate_fact (fact_schema.py)
Defines: SYSTEM_PROMPT, FEWSHOT, build_messages, chunk_user_message, PROMPT_HASH, rule_extract_chunk, lab_facts_for_notes, run_llm_extraction,
         facts_from_outputs, FACTS, QUARANTINE, CHUNK_STATUS, EXTRACTION_INFO, VALIDATION, NOTE_PROCESSING, MAIN_LABEL
"""

# ## 10. Extraction prompt (schema-guided, missingness-aware, MIMIC-style examples)
#
# The system prompt defines every field, the strength-vs-dose rule, negation/uncertainty/history/family rules and the attribute statuses. **Compact attribute form:** the model writes only attributes that are documented, plus explicit statuses (EXPLICIT_UNKNOWN, AMBIGUOUS, REDACTED); every attribute it omits is stored as NOT_DOCUMENTED by the validator. This halves output length for medication lists without changing the stored semantics. Three few-shot conversations use **invented** MIMIC-style text (numbered discharge medication lists, `___` redactions, an HPI with relative times, a radiology impression). They are not copied from MIMIC. The prompt's SHA-256 hash is recorded.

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


# ## 12. Deterministic extractors: MIMIC lab tables (always) and a rule extractor (CPU debugging only)
#
# **Lab-table parser.** In MIMIC "Pertinent Results", lab panels are written as `analyte-value` tokens, with `*` marking an abnormal value. The parser records one INVESTIGATION fact per token with the exact character span, the value as written (including `<`/`>`), `unit` = NOT_DOCUMENTED (units are not printed in these tables), and an `abnormal` flag. Dates on these lines are redacted, so they are timed to the admission (ENCOUNTER). This is exact and cheap, so the LLM is spent on narrative text.
#
# **Rule extractor.** Lexicon + regex extraction (negation/uncertainty/history/family cues, medication slot regexes). It exists for CPU smoke tests (`extractor="rule"`) and is **not** the EviTime extractor; its recall is limited to the lexicon.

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
# Quarantined facts (`QUARANTINE`) are saved with their reasons for human review (evaluation/report.py, annotation package) and **never enter the event graph, the retrieval index or the summaries**. These checks are cue-based rules: they catch clear contradictions but are not a clinical NLP model, so they can miss subtle errors and can reject some correct facts; the quarantine rate is reported so this trade-off is visible.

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
    issue counts. Used by the main run, the model comparison and the fine-tuning evaluation."""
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

# label of the main extraction model in reports and judge inputs (e.g. "Qwen2.5-3B-Instruct")
MAIN_LABEL = (EXTRACTION_INFO.get("model_id") or "rule-debug").split("/")[-1]
