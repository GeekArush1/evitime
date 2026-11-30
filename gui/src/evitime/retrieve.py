"""Stage 4: current-encounter-aware hybrid retrieval.
score(e,q) = l1*BM25 + l2*Dense + l3*Recency + l4*Episode  (each min-max normalised).
Dense = sentence-transformers if available offline, else TF-IDF cosine (flagged in results)."""
from __future__ import annotations
import math, re
from collections import Counter
import numpy as np

TOK = re.compile(r"[a-z0-9]+")
STOP = set("the a an of and or to in on for with was were is are patient chief complaint review".split())


def toks(s):
    return [t for t in TOK.findall(s.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [toks(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = (sum(map(len, self.docs)) / len(self.docs)) if docs else 0
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query):
        q = toks(query)
        out = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            tf = Counter(d)
            for t in q:
                if t in tf:
                    out[i] += self.idf[t] * tf[t] * (self.k1 + 1) / (
                        tf[t] + self.k1 * (1 - self.b + self.b * len(d) / (self.avg or 1)))
        return out


def dense_scores(docs, query, backend="tfidf"):
    if backend == "st":
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        e = m.encode(docs + [query], normalize_embeddings=True)
        return e[:-1] @ e[-1]
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(tokenizer=toks, lowercase=False, token_pattern=None).fit_transform(docs + [query])
    return (X[:-1] @ X[-1].T).toarray().ravel()


def _norm(x):
    x = np.asarray(x, float)
    return (x - x.min()) / (x.max() - x.min()) if len(x) and x.max() > x.min() else np.zeros_like(x)


def retrieve(events, query, k=8, lam=(1.0, 1.0, 0.3, 0.3), backend="tfidf", anchor_frac=0.0,
             mode="hybrid"):
    """Return top-k events. mode: hybrid | bm25 | dense | chrono (most recent k)."""
    if not events:
        return []
    docs = [f"{e.concept} {e.type.lower()} {e.change} {e.evidence_text}" for e in events]
    if mode == "chrono":
        return sorted(events, key=lambda e: e.time or query.time, reverse=True)[:k]
    bm = _norm(BM25(docs).scores(query.text))
    de = _norm(dense_scores(docs, query.text, backend))
    ages = np.array([(query.time - (e.time or query.time)).days for e in events], float)
    rec = 1 - _norm(ages)
    # Episode: an episode scores high if any of its members match the query lexically
    ep_best = {}
    for e, s in zip(events, bm):
        ep_best[e.episode_id] = max(ep_best.get(e.episode_id, 0), s)
    epi = np.array([ep_best[e.episode_id] for e in events])
    if mode == "bm25":
        score = bm
    elif mode == "dense":
        score = de
    else:
        score = lam[0] * bm + lam[1] * de + lam[2] * rec + lam[3] * epi
    order = list(np.argsort(-score))
    n_anchor = int(k * anchor_frac)
    chosen = order[: k - n_anchor]
    if n_anchor:  # reserve budget for oldest high-importance anchors (problems) to limit recency bias
        anchors = [i for i in np.argsort(ages)[::-1] if events[i].type == "PROBLEM" and i not in chosen]
        chosen += anchors[:n_anchor]
    return [events[i] for i in chosen]
