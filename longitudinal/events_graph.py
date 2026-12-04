"""§15: encounter-scoped events, episodes and the temporal patient graph (with as-of-time views).

Stage file (run by every pipeline through common/runner.py, in one shared namespace with the other stages).
Uses: FACTS, TIMES
Defines: consolidate, build_graph, build_view, proven_before, sort_date, EVENTS, EDGES, EV_BY_ID, GRAPH, GRAPH_CHECKS
"""

# ## 15. Events, episodes and the temporal patient graph (with as-of-time views)
#
# **Mentions are immutable.** `FACTS` (accepted mentions) is never modified after §14. Everything below is a *view* built from a set of mentions by `build_view(mentions)`.
#
# **Events are encounter-scoped.** Mentions merge into one event only if they share the patient, **the encounter** (one admission, or one note for encounters without a `hadm_id`), normalised concept, type, action, assertion and time key (lab results also key on the value). Repeats inside one admission (the HPI and the hospital course describing the same cough, a copied history line in a second note of the same stay) are one event. The same concept documented at a **different** encounter is always a separate event, even when both are undated: a cough reported in 2021 and again in 2024 stays two events, so recurrences, new episodes and treatment changes are not hidden. Possible continuity is recorded as a `REDOCUMENTED_LATER` relationship (HEURISTIC), never as a merge. An event's ID comes from its earliest-available mention (`E<fact number>`), so the same event keeps the same ID in every view. Attribute values that disagree across an event's mentions become CONFLICTING, with all values kept.
#
# **As-of views prevent future leakage.** The global view below (`EVENTS`) merges all documentation, including mentions written years later; it is used only for whole-record displays with no cutoff. Any time-restricted use (encounter-specific search, summaries "as of" an admission) builds a fresh view from **only the mentions available before the cutoff** (`view_as_of`, §16), so attributes, conflicts, source counts, episodes and relationships can never include later documents. Filtering events by their first-available date would not be enough, because a merged event can carry later mentions.
#
# **Episodes.** Only dated events are grouped: same patient + normalised concept (affirmed or historical, patient's own), split when consecutive dated events are more than 365 days apart. Undated events get no episode (undetermined). This is a heuristic grouping, not documented continuity.
#
# **Relationships are labelled by how they were established (`basis`).**
#
# | Edge | Basis | Meaning |
# |---|---|---|
# | `TREATS`, `STOPPED_DUE_TO` | **DOCUMENTED** | the medication mention states the indication/stop reason, and the target problem is documented in the same note |
# | `TREATS`, `STOPPED_DUE_TO` | **DOCUMENTED_RELATION_INFERRED_TARGET** | the relation is stated, but the problem event it points to was chosen as the latest matching problem available at that time (never a later one) |
# | `BEFORE` | **TEMPORAL_DERIVED** | the time bounds prove the order (`AFTER` = BEFORE read backwards) |
# | `OVERLAPS` | **TEMPORAL_DERIVED** | both events lie in the same admission interval (their known intervals overlap; actual overlap is not established) |
# | `SAME_EPISODE` | **HEURISTIC** | dated events of the same concept within the gap threshold; continuity is not documented |
# | `REDOCUMENTED_LATER` | **HEURISTIC** | the same concept is documented again at a later encounter (a separate event); whether it is the same ongoing problem, a recurrence or a new episode is not determined |
#
# Only DOCUMENTED edges are presented as clinical facts; the others are used for ordering and as retrieval hints. No causal edge is inferred from time order. Structural edges (`HAS_ENCOUNTER`, `DOCUMENTED_IN`, `SUPPORTED_BY` with character spans, `OCCURRED_DURING`) are added in the NetworkX graph.

def time_key(f):
    p = f.get("time_precision", "UNKNOWN")
    if p in ("DAY", "MONTH", "YEAR", "APPROXIMATE"):
        return f"{p}:{f.get('time_lb')}:{f.get('time_ub')}"
    if p == "ENCOUNTER":
        return f"ENC:{f['encounter_id']}"
    if p == "BOUNDED":
        return f"B:{f.get('time_lb')}:{f.get('time_ub')}"
    return "UNK"

TIME_FIELDS = ("event_start", "event_end", "time_precision", "time_basis", "time_anchor", "time_lb", "time_ub")

def consolidate(facts):
    """Pure function: mentions -> events. Does not modify the mentions."""
    groups = {}
    for f in facts:
        # Identity is encounter-scoped: mentions merge only within ONE encounter (an admission, or a single outpatient note).
        # The same concept documented at a later encounter is a separate event, linked by REDOCUMENTED_LATER (§ below).
        if f["assertion"] == "HISTORICAL" and f.get("time_precision") == "UNKNOWN":
            key = (f["patient_id"], f["encounter_id"], f["normalized_concept"], f["event_type"], "HISTORY")
        else:
            key = (f["patient_id"], f["encounter_id"], f["normalized_concept"], f["event_type"], f["action"], f["assertion"], time_key(f))
            if f["event_type"] == "INVESTIGATION":
                key = key + (norm_value("value", f["attributes"].get("value", {}).get("value")),)
        groups.setdefault(key, []).append(f)
    events = []
    for key, ms in groups.items():
        ms = sorted(ms, key=lambda x: (str(x["available_at"]), x["fact_id"]))
        f0 = ms[0]; pid = f0["patient_id"]; num = int(f0["fact_id"][1:])
        attrs, conflicts = {}, []
        for s in sorted(set().union(*[set(m["attributes"]) for m in ms])):
            vals = [m["attributes"][s] for m in ms if s in m["attributes"]]
            docv = sorted({str(v["value"]) for v in vals if v["status"] == "DOCUMENTED" and v["value"] is not None})
            if len({norm_value(s, v) for v in docv}) > 1:
                attrs[s] = {"value": " | ".join(docv), "status": "CONFLICTING", "values": docv}; conflicts.append(s)
            elif docv:
                attrs[s] = {"value": docv[0], "status": "DOCUMENTED"}
            else:
                sts = [v["status"] for v in vals]
                st = next((x for x in ("EXPLICIT_UNKNOWN", "REDACTED", "AMBIGUOUS", "EXTRACTION_FAILURE") if x in sts), "NOT_DOCUMENTED")
                attrs[s] = {"value": None, "status": st}
        dated = [m for m in ms if m.get("time_precision") != "UNKNOWN"]
        t = dated[0] if dated else f0
        events.append({"ev_id": f"{pid}:E{num}", "short_id": f"E{num}", "patient_id": pid,
                       "event_type": f0["event_type"], "concept": f0["concept"], "normalized_concept": f0["normalized_concept"],
                       "assertion": f0["assertion"], "experiencer": f0["experiencer"], "action": f0["action"],
                       **{k: t.get(k) for k in TIME_FIELDS},
                       "attributes": attrs, "conflicting_attributes": conflicts,
                       "missing_attributes": [s for s, v in attrs.items() if v["status"] in MISSING_LIKE and s not in ("duration", "unit")],
                       "flags": sorted({x for m in ms for x in (m.get("flags") or [])}),
                       "reason": next((m.get("normalized_reason") for m in ms if m.get("normalized_reason")), None),
                       "mention_ids": [m["fact_id"] for m in ms], "note_ids": list(dict.fromkeys(m["note_id"] for m in ms)),
                       "encounter_ids": list(dict.fromkeys(m["encounter_id"] for m in ms)),
                       "spans": [[m["note_id"], m["span_start"], m["span_end"]] for m in ms],
                       "evidence": f0.get("evidence") or "", "first_note_id": f0["note_id"],
                       "available_at": f0["available_at"], "complete_at": max(str(m["available_at"]) for m in ms),
                       "sections": sorted({m["section"] for m in ms}), "methods": sorted({m["extraction_method"] for m in ms}),
                       "review_flags": sorted({x for m in ms for x in m.get("review_flags", [])})})
    return events

def proven_before(a, b):
    """True only when the bounds prove a happened before b."""
    return bool(a.get("time_ub") and b.get("time_lb") and a["time_ub"] <= b["time_lb"] and not
                (a["time_precision"] == b["time_precision"] == "DAY" and a["time_ub"] == b["time_lb"]))

def sort_date(e):
    return e.get("event_start") or e.get("time_ub") or e.get("time_lb") or ""

def _edge(src, dst, typ, basis, note_id):
    return {"src": src, "dst": dst, "type": typ, "basis": basis, "note_id": note_id}

def build_graph(events):
    """Edges between events of one view. Sets episode_id on the (freshly built) events."""
    edges, by_pat = [], {}
    for e in events:
        by_pat.setdefault(e["patient_id"], []).append(e)
    for pid, evs in by_pat.items():
        own = [e for e in evs if e["assertion"] in ("AFFIRMED", "HISTORICAL") and e["experiencer"] == "PATIENT" and e["event_type"] != "INVESTIGATION"]
        by_c = {}
        for e in own:
            by_c.setdefault(e["normalized_concept"], []).append(e)
        for c, es in by_c.items():
            # (1) Possible continuity across encounters is a relationship, never a merge: consecutive events of the same concept
            #     (in documentation order) that belong to different encounters are linked REDOCUMENTED_LATER (HEURISTIC).
            docs = sorted(es, key=lambda x: (str(x["available_at"]), x["ev_id"]))
            for prev, cur in zip(docs, docs[1:]):
                if set(prev["encounter_ids"]).isdisjoint(cur["encounter_ids"]):
                    edges.append(_edge(prev["ev_id"], cur["ev_id"], "REDOCUMENTED_LATER", "HEURISTIC", cur["first_note_id"]))
            # (2) Episodes only between DATED events within the gap threshold; undated events get no episode (undetermined).
            dated = sorted([x for x in es if sort_date(x)], key=lambda x: (sort_date(x), x["ev_id"]))
            ep, last = 0, None
            for e in dated:
                if last is not None:
                    gap = (_d(sort_date(e)) - _d(sort_date(last))).days
                    if gap > CONFIG["episode_gap_days"] and not (e["event_type"] == "MEDICATION" and e["action"] == "RESTARTED"):
                        ep += 1
                e["episode_id"] = f"{pid}:{c}:ep{ep}"
                if last is not None and last.get("episode_id") == e["episode_id"]:
                    edges.append(_edge(last["ev_id"], e["ev_id"], "SAME_EPISODE", "HEURISTIC", e["first_note_id"]))
                    if proven_before(last, e):
                        edges.append(_edge(last["ev_id"], e["ev_id"], "BEFORE", "TEMPORAL_DERIVED", e["first_note_id"]))
                    elif last["time_precision"] == e["time_precision"] == "ENCOUNTER" and set(last["encounter_ids"]) & set(e["encounter_ids"]):
                        edges.append(_edge(last["ev_id"], e["ev_id"], "OVERLAPS", "TEMPORAL_DERIVED", e["first_note_id"]))
                last = e
        problems = [e for e in own if e["event_type"] in ("PROBLEM", "OUTCOME", "SYMPTOM", "FINDING")]
        for e in evs:
            if e["event_type"] != "MEDICATION":
                continue
            targets = []
            ind = e["attributes"].get("indication", {})
            if ind.get("status") == "DOCUMENTED" and ind.get("value"):
                targets.append(("TREATS", normalize_concept(ind["value"])))
            if e["action"] in ("STOPPED", "HELD") and e.get("reason"):
                targets.append(("STOPPED_DUE_TO", e["reason"]))
            for typ, concept in targets:
                cands = [p for p in problems if p["normalized_concept"] == concept]
                same_note = [p for p in cands if e["first_note_id"] in p["note_ids"]]
                if same_note:
                    edges.append(_edge(e["ev_id"], same_note[0]["ev_id"], typ, "DOCUMENTED", e["first_note_id"]))
                    continue
                earlier = [p for p in cands if str(p["available_at"]) <= str(e["available_at"])]   # never point to later documentation
                if earlier:
                    tgt = max(earlier, key=lambda p: (str(p["available_at"]), p["ev_id"]))
                    edges.append(_edge(e["ev_id"], tgt["ev_id"], typ, "DOCUMENTED_RELATION_INFERRED_TARGET", e["first_note_id"]))
    for e in events:
        e.setdefault("episode_id", None)
    return edges

EDGE_COLS = ["src", "dst", "type", "basis", "note_id"]
def build_view(mentions):
    """mentions -> (events, edges DataFrame). Used for the global view and for every as-of view."""
    evs = consolidate(mentions)
    return evs, pd.DataFrame(build_graph(evs), columns=EDGE_COLS)

def build_nx(events, edges):
    if nx is None:
        return None
    G = nx.MultiDiGraph()
    for r in ENCOUNTERS.itertuples():
        G.add_node(r.patient_id, kind="patient"); G.add_node(r.encounter_id, kind="encounter")
        G.add_edge(r.patient_id, r.encounter_id, type="HAS_ENCOUNTER")
    for r in NOTES.itertuples():
        G.add_node(r.note_id, kind="note", note_type=r.note_type); G.add_edge(r.note_id, r.encounter_id, type="DOCUMENTED_IN")
    for e in events:
        G.add_node(e["ev_id"], kind="event", event_type=e["event_type"], concept=e["normalized_concept"])
        for (nid, a, b) in e["spans"]:
            G.add_edge(e["ev_id"], nid, type="SUPPORTED_BY", span=(a, b))
        if e["time_precision"] == "ENCOUNTER":
            for enc in e["encounter_ids"]:
                G.add_edge(e["ev_id"], enc, type="OCCURRED_DURING")
    for x in edges:
        G.add_edge(x["src"], x["dst"], type=x["type"], basis=x["basis"], note_id=x["note_id"])
    return G

def _graph_step():
    evs, edges = build_view(FACTS)
    return {"events": evs, "edges": edges}

_g = run_step("15_events_graph", {"gap": CONFIG["episode_gap_days"], "v": 3}, ["14_temporal"], _graph_step)
EVENTS, EDGES = _g["events"], _g["edges"]
EV_BY_ID = {e["ev_id"]: e for e in EVENTS}
assert len(EV_BY_ID) == len(EVENTS), "event ids are not unique"
GRAPH = build_nx(EVENTS, EDGES.to_dict("records"))
GRAPH_CHECKS = {"events": len(EVENTS), "edges_by_type": EDGES.type.value_counts().to_dict(),
                "edges_by_type_and_basis": {f"{t}/{b}": int(n) for (t, b), n in EDGES.groupby(["type", "basis"]).size().items()},
                "graph_nodes": GRAPH.number_of_nodes() if GRAPH is not None else None, "graph_edges": GRAPH.number_of_edges() if GRAPH is not None else None,
                "events_merging_mentions_from_different_notes": sum(1 for e in EVENTS if len(e["note_ids"]) > 1),
                "events_spanning_more_than_one_encounter": sum(1 for e in EVENTS if len(e["encounter_ids"]) > 1),
                "before_cycles": 0, "events_after_note_available": sum(1 for e in EVENTS if e.get("time_lb") and e["time_lb"] > str(e["available_at"])[:10]),
                "stop_without_recorded_start": 0, "edges_crossing_patients": int(sum(EV_BY_ID[r.src]["patient_id"] != EV_BY_ID[r.dst]["patient_id"] for r in EDGES.itertuples())),
                "relation_edges_pointing_to_later_documentation": int(sum(str(EV_BY_ID[r.dst]["available_at"]) > str(EV_BY_ID[r.src]["available_at"])
                                                                          for r in EDGES.itertuples() if r.type in ("TREATS", "STOPPED_DUE_TO") and r.basis != "DOCUMENTED"))}
if nx is not None:
    B = nx.DiGraph([(r.src, r.dst) for r in EDGES.itertuples() if r.type == "BEFORE"])
    GRAPH_CHECKS["before_cycles"] = sum(1 for _ in nx.simple_cycles(B))
started = {(e["patient_id"], e["normalized_concept"]) for e in EVENTS if e["action"] in ("STARTED", "PRESCRIBED", "CONTINUED", "RESTARTED")}
GRAPH_CHECKS["stop_without_recorded_start"] = sum(1 for e in EVENTS if e["action"] in ("STOPPED", "HELD") and (e["patient_id"], e["normalized_concept"]) not in started)
assert GRAPH_CHECKS["edges_crossing_patients"] == 0 and GRAPH_CHECKS["before_cycles"] == 0
assert GRAPH_CHECKS["relation_edges_pointing_to_later_documentation"] == 0
assert GRAPH_CHECKS["events_spanning_more_than_one_encounter"] == 0, "an event merged mentions from different encounters"
_ = (RESULTS_DIR / "graph_checks.json").write_text(json.dumps(GRAPH_CHECKS, indent=1))
print(json.dumps(GRAPH_CHECKS, indent=1))
