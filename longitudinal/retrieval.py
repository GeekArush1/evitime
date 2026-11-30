"""§16: searchable event store, as-of views and hybrid retrieval (BM25 + dense + recency, RRF, reranker, graph expansion).

Stage file (run by every pipeline through common/runner.py, in one shared namespace with the other stages).
Uses: EVENTS, EDGES, build_view, encounter_cutoff
Defines: EVENT_STORE, EventView, GLOBAL_VIEW, view_as_of, event_is_before, retrieve, search, fmt_when, fmt_attrs, RETRIEVAL_STAGES, EMB
"""

# ## 16. Searchable event store and hybrid retrieval
#
# **Data structures.**
# * `EVENT_STORE` — one row per event of the global view (pandas, persisted as Parquet) with flat filter columns: patient, encounters, type, normalised concept, action, assertion, time precision and basis, `time_lb`/`time_ub`, missing and conflicting attributes, flags, `available_at` (first mention) and `complete_at` (last mention).
# * `EventView` — the events of one view with an inverted concept index `(patient, concept) → event ids`, adjacency lists (with edge basis) and cached event texts. `GLOBAL_VIEW` covers all documentation; `view_as_of(pid, cutoff)` rebuilds one patient's events from only the mentions available before the cutoff (cached per patient and cutoff).
# * Dense vectors — one BGE embedding per distinct event text, cached by text hash (exact inner product). As-of events whose text differs from the global view are encoded on demand.
# * BM25 — built per query over the selected patient's candidate events (a few hundred), so it always reflects the view and filters.
#
# **Retrieval pipeline.**
# 1. **Patient restriction and as-of view.** Only the queried patient's events are candidates. With a cutoff (explicit, or the encounter's earliest note time for `encounter:` queries), retrieval runs over `view_as_of(pid, cutoff)`. Every result is asserted to belong to the patient and, for a cutoff, to be built only from mentions available before it (`event_is_before`, checked mention by mention).
# 2. **Metadata filters** parsed from the query (each value is one token or a quoted phrase): `type:`, `concept:`, `encounter:`, `after:`/`before:` (date bounds; events whose bounds cannot satisfy the range are excluded), `status:` (action), `assertion:`, `missing:<slot>`, `conflict:<slot|any>`, `related:<event id>`, `note:<note id>`, `flag:abnormal`.
# 3. **BM25** (k1 = 1.2, b = 0.75) and **dense** (`BAAI/bge-base-en-v1.5`, CLS pooling, normalised, query instruction prefix) rankings, each to depth 30.
# 4. **Temporal relevance**: a third ranking by recency of the upper time bound (undated events are left out of this list, so they are neither rewarded nor penalised).
# 5. **Weighted Reciprocal Rank Fusion**: score = Σ wᵣ / (60 + rank); weights 1 (BM25), 1 (dense), 0.3 (recency). The 0.3 recency weight is an unvalidated default.
# 6. **Cross-encoder reranking** (`BAAI/bge-reranker-base`) of the top 40.
# 7. **Graph expansion**: one hop from the top 5 along SAME_EPISODE / REDOCUMENTED_LATER / TREATS / STOPPED_DUE_TO edges of the same view, at most 10 extra events at half the parent's score. This is a recall hint; heuristic edges are not presented as facts.
# 8. **Evidence selection** for generation is in §18.
#
# If the embedding or reranker model cannot be loaded, retrieval reports which stage is missing and continues with the remaining stages; it never substitutes a different method silently.

EVENT_STORE = pd.DataFrame([{
    "ev_id": e["ev_id"], "short_id": e["short_id"], "patient_id": e["patient_id"], "encounter_ids": "|".join(e["encounter_ids"]),
    "event_type": e["event_type"], "concept": e["normalized_concept"], "action": e["action"], "assertion": e["assertion"],
    "experiencer": e["experiencer"], "time_precision": e["time_precision"], "time_basis": e["time_basis"], "event_start": e["event_start"],
    "event_end": e["event_end"], "time_lb": e["time_lb"], "time_ub": e["time_ub"], "missing": "|".join(e["missing_attributes"]),
    "conflict": "|".join(e["conflicting_attributes"]), "flags": "|".join(e["flags"]), "n_sources": len(e["note_ids"]),
    "available_at": e["available_at"], "complete_at": e["complete_at"], "episode_id": e["episode_id"], "methods": "|".join(e["methods"])}
    for e in EVENTS])
EVENT_STORE.to_parquet(RESTRICTED_DIR / "event_store.parquet", index=False) if _version("pyarrow") else EVENT_STORE.to_pickle(RESTRICTED_DIR / "event_store.pkl")

FACTS_BY_PATIENT = {}
for _f in FACTS:
    FACTS_BY_PATIENT.setdefault(_f["patient_id"], []).append(_f)

class EventView:
    """Events, relationships and indexes built from one set of mentions (the whole record, or one patient as of a cutoff)."""
    def __init__(self, events, edges, label):
        self.label, self.events, self.edges = label, events, edges
        self.by_id = {e["ev_id"]: e for e in events}
        self.by_patient, self.concept_index, self.adj, self._text = {}, {}, {}, {}
        for e in events:
            self.by_patient.setdefault(e["patient_id"], []).append(e)
            self.concept_index.setdefault((e["patient_id"], e["normalized_concept"]), []).append(e["ev_id"])
        for r in edges.itertuples():
            self.adj.setdefault(r.src, []).append((r.dst, r.type, r.basis)); self.adj.setdefault(r.dst, []).append((r.src, r.type, r.basis))
    def patient_events(self, pid):
        return self.by_patient.get(pid, [])
    def text(self, ev_id):
        if ev_id not in self._text:
            self._text[ev_id] = event_text(self.by_id[ev_id])
        return self._text[ev_id]

GLOBAL_VIEW = None          # built below, after event_text is defined
_VIEW_CACHE = {}

def view_as_of(pid, cutoff):
    """One patient's events rebuilt from ONLY the mentions available before `cutoff` (immutable mentions -> fresh view).
    cutoff=None -> the global view of all documentation."""
    if cutoff is None:
        return GLOBAL_VIEW
    key = (pid, str(cutoff))
    if key not in _VIEW_CACHE:
        evs, edges = build_view([f for f in FACTS_BY_PATIENT.get(pid, []) if str(f["available_at"]) < str(cutoff)])
        _VIEW_CACHE[key] = EventView(evs, edges, f"patient {pid} as of {cutoff}")
    return _VIEW_CACHE[key]

def event_is_before(e, cutoff):
    """Every mention behind the event (not just its first one) must have been available before the cutoff."""
    return all(str(FACT_BY_ID[m]["available_at"]) < str(cutoff) for m in e["mention_ids"])

def event_text(e):
    parts = [e["event_type"].lower(), e["concept"], e["normalized_concept"], e["action"].lower()]
    if e["assertion"] != "AFFIRMED":
        parts.append(e["assertion"].lower().replace("_", " "))
    for s, v in e["attributes"].items():
        if v.get("status") == "DOCUMENTED" and v.get("value"):
            parts.append(f"{s} {v['value']}")
        elif v.get("status") in MISSING_LIKE and s in ("dose", "strength", "frequency", "route"):
            parts.append(f"{s} not documented")
    if e.get("reason"):
        parts.append(f"reason {e['reason']}")
    parts += e["flags"]
    return " | ".join(str(p) for p in parts) + " || " + (e.get("evidence") or "")[:400]

class BM25:
    STOP = set("the a an of and or to in on for with was were is are be by at as from this that patient history review relevant".split())
    def __init__(self, docs, k1, b):
        self.toks = [self.tokenize(d) for d in docs]; self.k1, self.b = k1, b
        self.avg = (sum(map(len, self.toks)) / len(self.toks)) if self.toks else 1.0
        df = Counter(t for d in self.toks for t in set(d)); n = len(self.toks)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(d) for d in self.toks]
    @classmethod
    def tokenize(cls, s):
        return [t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", s.lower()) if t not in cls.STOP]
    def scores(self, query):
        q = self.tokenize(query); out = np.zeros(len(self.toks))
        for i, tf in enumerate(self.tf):
            L = len(self.toks[i])
            for t in q:
                if t in tf:
                    out[i] += self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * L / self.avg))
        return out

class DenseEncoder:
    def __init__(self, model_id):
        from transformers import AutoTokenizer, AutoModel
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModel.from_pretrained(model_id, **_dtype_kwargs(self.dtype)).to(DEVICE).eval()
        self.info = {"model_id": model_id, "role": "dense retrieval embeddings", "parameters_million": round(sum(p.numel() for p in self.model.parameters()) / 1e6, 1),
                     "embedding_dim": self.model.config.hidden_size, "max_length": CONFIG["embed_max_length"], "pooling": "CLS, L2-normalised",
                     "dtype": str(self.dtype).replace("torch.", ""), "batch_size": CONFIG["embed_batch_size"], "query_prefix": CONFIG["embed_query_instruction"]}
    @torch.inference_mode()
    def encode(self, texts):
        out = []
        for i in range(0, len(texts), CONFIG["embed_batch_size"]):
            enc = self.tok(texts[i:i + CONFIG["embed_batch_size"]], padding=True, truncation=True, max_length=CONFIG["embed_max_length"], return_tensors="pt").to(DEVICE)
            out.append(torch.nn.functional.normalize(self.model(**enc).last_hidden_state[:, 0].float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.model.config.hidden_size), dtype=np.float32)

class CrossEncoderReranker:
    def __init__(self, model_id):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id, **_dtype_kwargs(self.dtype)).to(DEVICE).eval()
        self.info = {"model_id": model_id, "role": "cross-encoder reranking", "parameters_million": round(sum(p.numel() for p in self.model.parameters()) / 1e6, 1),
                     "max_length": CONFIG["rerank_max_length"], "dtype": str(self.dtype).replace("torch.", ""), "batch_size": CONFIG["rerank_batch_size"],
                     "rerank_depth": CONFIG["rerank_depth"]}
    @torch.inference_mode()
    def score(self, query, texts):
        out = []
        for i in range(0, len(texts), CONFIG["rerank_batch_size"]):
            b = texts[i:i + CONFIG["rerank_batch_size"]]
            enc = self.tok([query] * len(b), b, padding=True, truncation=True, max_length=CONFIG["rerank_max_length"], return_tensors="pt").to(DEVICE)
            out.append(self.model(**enc).logits.float().view(-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

def try_load(cls, model_id, what):
    try:
        m = cls(model_id); log(f"{what} loaded: {model_id}"); return m
    except Exception as e:
        log(f"{what} NOT available ({model_id}): {type(e).__name__}: {str(e)[:200]}. This retrieval stage is disabled and reported.")
        return None

GLOBAL_VIEW = EventView(EVENTS, EDGES, "all documentation")
EVENT_TEXT = {e["ev_id"]: GLOBAL_VIEW.text(e["ev_id"]) for e in EVENTS}
ENCODER = try_load(DenseEncoder, CONFIG["embed_model_id"], "embedding model")
def _embed_step():
    texts = sorted(set(EVENT_TEXT.values()))
    return {"emb": ENCODER.encode(texts).astype(np.float32), "hashes": {"hashes": [sha(t, 24) for t in texts]}}
if ENCODER is not None:
    _em = run_step("16_embeddings", {"model": CONFIG["embed_model_id"], "n": len(EVENTS), "texts": sha(sorted(set(EVENT_TEXT.values())))},
                   ["15_events_graph"], _embed_step)
    EMB = dict(zip(_em["hashes"]["hashes"], _em["emb"]))     # embedding cache keyed by event-text hash
else:
    EMB = {}

def embed_texts(texts):
    """Embeddings from the cache; texts of as-of events not seen before are encoded on the fly and cached."""
    missing = sorted({t for t in texts if sha(t, 24) not in EMB})
    if missing:
        for t, v in zip(missing, ENCODER.encode(missing).astype(np.float32)):
            EMB[sha(t, 24)] = v
    return np.stack([EMB[sha(t, 24)] for t in texts])
RERANKER = try_load(CrossEncoderReranker, CONFIG["rerank_model_id"], "reranker")
RETRIEVAL_STAGES = {"bm25": True, "dense": ENCODER is not None, "recency": CONFIG["recency_weight"] > 0, "rerank": RERANKER is not None, "graph": True}
print("retrieval stages available:", RETRIEVAL_STAGES)

FACET_KEYS = "type|concept|encounter|after|before|status|assertion|missing|conflict|related|note|flag"
FACET_RE = re.compile(rf"\b({FACET_KEYS}):(\"[^\"]+\"|\S+)")   # one token, or a "quoted phrase" (e.g. concept:"chest pain")

def parse_query(text):
    facets = {k: v.strip().strip('"') for k, v in FACET_RE.findall(text)}
    free = FACET_RE.sub(" ", text).strip()
    return facets, free

def apply_filters(evs, facets, pid, view):
    out = evs
    if "type" in facets:
        out = [e for e in out if e["event_type"] == facets["type"].upper()]
    if "concept" in facets:
        ids = set(view.concept_index.get((pid, normalize_concept(facets["concept"])), []))
        out = [e for e in out if e["ev_id"] in ids or facets["concept"].lower() in e["normalized_concept"]]
    if "encounter" in facets:
        out = [e for e in out if any(facets["encounter"] in x for x in e["encounter_ids"])]
    if "after" in facets:
        out = [e for e in out if e.get("time_lb") and e["time_lb"] >= facets["after"]]
    if "before" in facets:
        out = [e for e in out if e.get("time_ub") and e["time_ub"] <= facets["before"]]
    if "status" in facets:
        out = [e for e in out if e["action"] == facets["status"].upper()]
    if "assertion" in facets:
        out = [e for e in out if e["assertion"] == facets["assertion"].upper()]
    if "missing" in facets:
        out = [e for e in out if facets["missing"].lower() in e["missing_attributes"] or (facets["missing"] == "any" and e["missing_attributes"])]
    if "conflict" in facets:
        out = [e for e in out if (facets["conflict"] == "any" and e["conflicting_attributes"]) or facets["conflict"] in e["conflicting_attributes"]]
    if "related" in facets:
        root = facets["related"] if ":" in facets["related"] else f"{pid}:{facets['related']}"
        nb = {x for x, _, _ in view.adj.get(root, [])}
        out = [e for e in out if e["ev_id"] in nb]
    if "note" in facets:
        out = [e for e in out if facets["note"] in e["note_ids"]]
    if "flag" in facets:
        out = [e for e in out if facets["flag"].lower() in e["flags"]]
    return out

def retrieve(pid, query, cutoff=None, k=None, stages=None, return_trace=False):
    """Patient-restricted, cutoff-safe hybrid retrieval. With a cutoff, retrieval runs over an as-of view rebuilt from only the
    mentions available before the cutoff, so no part of a returned event comes from later documentation."""
    k = k or CONFIG["final_k"]
    st = dict(RETRIEVAL_STAGES, **(stages or {}))
    facets, free = parse_query(query)
    if "encounter" in facets and cutoff is None and facets.get("encounter", "").startswith(f"{pid}:"):
        cutoff = encounter_cutoff(pid, facets["encounter"])
    view = view_as_of(pid, cutoff)
    cands = apply_filters(list(view.patient_events(pid)), facets, pid, view)
    trace = {"patient_id": pid, "cutoff": cutoff or "none (all documentation)", "view": view.label, "facets": facets,
             "candidates_after_gate_and_filters": len(cands), "stages": st}
    if not cands:
        return ([], trace) if return_trace else []
    qtext = (free + " " + " ".join(v for kk, v in facets.items() if kk in ("type", "concept", "status", "missing"))).strip() or query
    ids = [e["ev_id"] for e in cands]
    by_id = {e["ev_id"]: e for e in cands}
    texts = {i: view.text(i) for i in ids}
    D = CONFIG["fusion_depth"]
    lists, weights = [], []
    bm = BM25([texts[i] for i in ids], CONFIG["bm25_k1"], CONFIG["bm25_b"]).scores(qtext)
    lists.append([ids[i] for i in np.argsort(-bm, kind="stable")][:D]); weights.append(1.0)
    if st["dense"] and ENCODER is not None:
        qv = ENCODER.encode([CONFIG["embed_query_instruction"] + qtext])[0]
        dn = embed_texts([texts[i] for i in ids]) @ qv
        lists.append([ids[i] for i in np.argsort(-dn, kind="stable")][:D]); weights.append(1.0)
    if st["recency"]:
        dated = sorted([i for i in ids if by_id[i].get("time_ub")], key=lambda i: by_id[i]["time_ub"], reverse=True)
        lists.append(dated[:D]); weights.append(CONFIG["recency_weight"])
    score = {}
    for lst, w in zip(lists, weights):
        for r, uid in enumerate(lst):
            score[uid] = score.get(uid, 0.0) + w / (CONFIG["rrf_k"] + r + 1)
    order = sorted(score, key=lambda x: -score[x]) + [i for i in ids if i not in score]
    if st["rerank"] and RERANKER is not None:
        R = CONFIG["rerank_depth"]; head = order[:R]
        rs = RERANKER.score(qtext, [texts[i] for i in head])
        order = [head[i] for i in np.argsort(-rs, kind="stable")] + order[R:]
    final = {uid: 1.0 / (r + 1) for r, uid in enumerate(order)}
    if st["graph"]:          # expansion is a recall hint only; heuristic edges are never shown as facts
        extra = {}
        for uid in order[:5]:
            for nb, typ, basis in view.adj.get(uid, []):
                if typ in ("SAME_EPISODE", "REDOCUMENTED_LATER", "TREATS", "STOPPED_DUE_TO") and nb in by_id and nb not in order[:k] and len(extra) < CONFIG["graph_max_extra"]:
                    extra[nb] = max(extra.get(nb, 0), CONFIG["graph_decay"] * final[uid])
        for nb, s_ in extra.items():
            final[nb] = max(final.get(nb, 0), s_)
        trace["graph_added"] = len(extra)
        order = sorted(final, key=lambda x: -final[x])
    res = [by_id[i] for i in order[:k]]
    for e in res:   # patient isolation and mention-level cutoff are asserted on every result
        assert e["patient_id"] == pid, "retrieval returned another patient's event"
        assert cutoff is None or event_is_before(e, cutoff), "retrieval returned an event containing later documentation"
    return (res, trace) if return_trace else res

def search(pid, query, cutoff=None, k=10):
    """Natural-language / faceted search over one patient's longitudinal history (display respects DISPLAY_LEVEL)."""
    t0 = time.perf_counter()
    res, tr = retrieve(pid, query, cutoff=cutoff, k=k, return_trace=True)
    ms = (time.perf_counter() - t0) * 1000
    rows = [{"id": e["short_id"], "when": fmt_when(e), "type": e["event_type"], "concept": e["normalized_concept"], "action": e["action"],
             "assertion": e["assertion"], "attributes": fmt_attrs(e), "missing": ",".join(e["missing_attributes"]),
             "sources": len(e["note_ids"]), "evidence": e["evidence"]} for e in res]
    print(f"query on patient {pid}: {len(res)} results in {ms:.0f} ms | cutoff {tr['cutoff']} | facets {tr['facets']} | "
          f"{tr['candidates_after_gate_and_filters']} candidates")
    df = pd.DataFrame(rows)
    if len(df):
        show(df, text_cols=("evidence",))
    return df

def fmt_when(e):
    p, lb, ub = e["time_precision"], e.get("time_lb"), e.get("time_ub")
    if p == "DAY":
        return lb
    if p in ("MONTH", "YEAR"):
        return f"{lb}…{ub}"
    if p == "APPROXIMATE":
        return f"about {lb}…{ub}"
    if p == "ENCOUNTER":
        return f"during admission ending {ub}" + (f" (after {lb})" if lb else "")
    if p == "BOUNDED":
        if e.get("time_basis") == "DOCUMENTED_AS_PRESENT":
            return f"present by {ub} (onset unknown)"
        return f"between {lb} and {ub}" if lb else f"on/before {ub}"
    return "undated"

def fmt_attrs(e):
    out = []
    for s, v in e["attributes"].items():
        if s in ("duration", "unit") and v["status"] == "NOT_DOCUMENTED":
            continue
        out.append(f"{s}={v['value']}" if v["status"] == "DOCUMENTED" else f"{s}:{v['status'].lower()}")
    return "; ".join(out + (["abnormal"] if "abnormal" in e["flags"] else []))
