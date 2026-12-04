"""TEST-ONLY scripted LLM, injected by tests/run_smoke_test.py right after common/llm_runtime.py. NOT part of any pipeline.

Replaces LocalLLM._gen_batch: extraction prompts get the rule extractor's facts in the LLM's JSON format with injected errors
(dropped facts, hallucinated attribute values, another drug's strength, swapped medication actions, dropped negations, misquoted
evidence, malformed JSON), more errors for smaller "models" and fewer with a LoRA adapter, so the comparison and fine-tuning code
paths see differences. Summary prompts get claims built from the evidence lines plus deliberately invalid ones (invented values,
an invalid citation) that claim checking must reject. Every number it leads to is synthetic and meaningless.
"""
import random as _r, os as _os
_MR = _r.Random(7)
_CHUNK_BY_TEXT = None
_CALLS = {"n": 0}
def _chunk_for(text):
    global _CHUNK_BY_TEXT
    if _CHUNK_BY_TEXT is None:
        _CHUNK_BY_TEXT = {NOTE_TEXT[c["note_id"]][int(c["start"]):int(c["end"])]: c for c in CHUNKS.to_dict("records")}
    return _CHUNK_BY_TEXT.get(text)
def _quality(llm):
    m = re.search(r"(\d+(?:\.\d+)?)B", str(getattr(llm, "model_id", "")))
    size = float(m.group(1)) if m else 3.0
    k = {0.5: 2.0, 1.5: 1.4, 3.0: 1.0, 7.0: 0.6}.get(size, 1.0)
    return k * (0.5 if getattr(llm, "adapter_path", None) else 1.0)
_K = {"k": 1.0}
def _mock_extract(user):
    m = re.search(r"TEXT:\n<<<\n(.*)\n>>>", user, re.S)
    ch = _chunk_for(m.group(1)) if m else None
    if ch is None:
        return '{"facts": []}'
    if _os.environ.get("MOCK_FAIL_CHUNK") and ch["chunk_id"].endswith("k0") and _MR.random() < 0.5:
        raise RuntimeError("injected generation failure")
    out = []
    for f in rule_extract_chunk(ch):
        if _MR.random() < 0.08 * _K['k']:
            continue
        attrs = {k: v for k, v in (f.get("attributes") or {}).items() if v is not None}
        if f["event_type"] == "MEDICATION" and "frequency" not in attrs and _MR.random() < 0.15 * _K["k"]:
            attrs["frequency"] = "BID"                                  # hallucinated value -> must become EXTRACTION_FAILURE
        ev = f["evidence"]
        act, asr = f["action"], f["assertion"]
        texpr = f["time_expression"]
        if texpr is None and _MR.random() < 0.05 * _K["k"] and "months ago" not in ev:
            texpr = "2 months ago"                                      # invented time phrase -> must be removed
        if f["event_type"] == "MEDICATION":
            _others = [m.group(1) for m in STRENGTH_RE.finditer(ev) if m.group(1) != attrs.get("strength")]
            if _others and _MR.random() < min(0.9, 0.4 * _K["k"]):
                attrs["strength"] = _others[-1]                         # another drug's strength from the same sentence -> must be rejected
        if f["event_type"] == "MEDICATION" and act in ("STOPPED", "HELD", "RESTARTED") and _MR.random() < min(0.9, 0.3 * _K["k"]):
            act = "STARTED"                                             # swapped medication action -> must be quarantined
        if asr == "NEGATED" and _MR.random() < min(0.9, 0.3 * _K["k"]):
            asr = "AFFIRMED"                                            # dropped negation -> must be quarantined
        if _MR.random() < 0.05 * _K['k']:
            ev = "patient reports " + f["concept"] + " per family"       # misquoted evidence -> concept-sentence fallback
        out.append({"evidence": ev, "event_type": f["event_type"], "concept": f["concept"], "assertion": asr,
                    "experiencer": f["experiencer"], "action": act, "time_expression": texpr,
                    "attributes": attrs, "reason": f["reason"]})
    s = json.dumps({"facts": out})
    return s[:-7] if _MR.random() < 0.04 * _K["k"] else s                        # malformed JSON -> repair path
def _mock_summary(user, patient):
    items = re.findall(r"^\[(E\d+)\] ([^\n]*)", user, re.M)
    claims = []
    for sid, line in items[:7]:
        parts = [p.strip() for p in line.split("|")]
        when, concept, action = parts[0], parts[2], parts[3].lower()
        hedge = "possibly " if "POSSIBLE" in line or "CONDITIONAL" in line else ""
        neg = "no " if "NEGATED" in line else ""
        claims.append({"text": f"{neg}{hedge}{concept} ({action}), {when}." if not patient else f"Your record notes {neg}{hedge}{concept} ({action}) {when}.",
                       "evidence_ids": [sid]})
    if items:
        claims.append({"text": f"{items[0][1].split('|')[2].strip()} was given at 5 mg twice daily.", "evidence_ids": [items[0][0]]})   # invented values
        claims.append({"text": "The patient is currently taking warfarin.", "evidence_ids": ["E99999"]})                                  # invalid citation
    return json.dumps({"claims": claims, "unknowns": ["dose of one medication not documented"]})
def _mock_gen_batch(self, prompts, max_new_tokens):
    _CALLS["n"] += 1
    _K["k"] = _quality(self)
    if _os.environ.get("MOCK_CRASH_AFTER") and _CALLS["n"] > int(_os.environ["MOCK_CRASH_AFTER"]):
        _os._exit(1)                                                    # simulated kernel death mid-extraction
    outs = []
    for p in prompts:
        last_user = p.split("<|im_start|>user\n")[-1].split("<|im_end|>")[0]
        sysmsg = p.split("<|im_start|>system\n")[1].split("<|im_end|>")[0] if "<|im_start|>system" in p else ""
        if "NOTE TYPE:" in last_user:
            outs.append(_mock_extract(last_user))
        elif "EVIDENCE ITEMS:" in last_user:
            outs.append(_mock_summary(last_user, sysmsg.startswith("You explain")))
        elif sysmsg.startswith("You check whether"):
            outs.append("SUPPORTED" if _MR.random() < 0.9 else "INSUFFICIENT")
        elif sysmsg.startswith("You repair malformed JSON"):
            raw = last_user
            outs.append(json.dumps(parse_json_obj(raw + '"}]}') or parse_json_obj(raw + "]}") or parse_json_obj(raw + '"}}]}') or {"facts": []}))
        elif sysmsg.startswith("You fix one claim"):
            m = re.search(r"CITED EVIDENCE:\n\[(E\d+)\] [^|]*\|[^|]*\| ([^|]+)\|", last_user)
            outs.append(json.dumps({"text": f"{m.group(2).strip()} is documented.", "evidence_ids": [m.group(1)]}) if m and _MR.random() < 0.6 else '{"drop": true}')
        else:
            outs.append("")
    return outs
LocalLLM._gen_batch = _mock_gen_batch

