"""§18 (part 2): automated claim checking (deterministic gates + strict LLM judge), one controlled repair pass,
cross-summary consistency.

Stage file (run by the summarization and evaluation pipelines through common/runner.py, in one shared namespace with the other stages).
Uses: GENERATIONS, EVIDENCE, parse_any_date, DATE_ANY_RE, MONTHS, CLINICAL_LEXICON, ACTION_CUE_RE, SYN_PATTERNS
Defines: verify_claim, parse_verifier_label, judge, VER, final_summary, cross_summary_check, VERIFY_STATS
"""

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
                    "cross_summary_polarity_conflicts": {}}
    _conf = {c["case_id"]: cross_summary_check(c["case_id"]) for c in SUMMARY_CASES}
    (RESTRICTED_DIR / "cross_summary_conflicts.json").write_text(json.dumps(_conf, indent=1))      # per case (IDs): restricted
    VERIFY_STATS["cross_summary_polarity_conflicts"] = {"cases": len(_conf), "cases_with_conflicts": sum(1 for v in _conf.values() if v),
                                                        "conflicting_concepts": sum(len(v) for v in _conf.values())}
(RESULTS_DIR / "verification_stats.json").write_text(json.dumps(VERIFY_STATS, indent=1, default=str))
print(json.dumps(VERIFY_STATS, indent=1, default=str))
