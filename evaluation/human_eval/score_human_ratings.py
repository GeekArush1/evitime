#!/usr/bin/env python3
"""Human evaluation, step 2: check, unblind and score the filled rating sheets.

Reads RUN_DIR/restricted/human_eval/key.csv and every filled packets/<rater>/ratings_<rater>.csv (made by make_rating_sheets.py)
and writes:

  results/human_eval_scores_by_system.csv   mean score per system x criterion (item score = mean over raters), 95% CI from a
                                            patient-level cluster bootstrap; aggregate only (no IDs, no text)
  results/human_eval_agreement.csv          inter-rater agreement per criterion: Krippendorff's alpha (ordinal and interval) and
                                            the mean pairwise quadratic-weighted kappa
  results/human_eval_pairwise.csv           paired differences for the same comparisons the LLM judge makes by default (adjacent
                                            model sizes, fine-tuned vs base, after vs before claim checking), with 95% CIs
  results/human_eval_report.txt             the above in words, plus missing/invalid score counts
  restricted/human_eval/human_ratings.csv   one consensus score per item x criterion (median over raters, halves rounded up) in the
                                            format of evitime_llm_judge.py --human-ratings (system,item_id,audience,criterion,score)

Missing or invalid scores are reported and left out; they are never filled in.

Example
  python evaluation/human_eval/score_human_ratings.py --run-dir evitime_mimic_runs/mimic_pilot
"""
import argparse
import importlib.util
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("evitime_llm_judge", HERE.parent / "llm_judge" / "evitime_llm_judge.py")
J = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(J)


def krippendorff_alpha(units, metric="interval"):
    """units: list of lists of the scores each item received (≥ 2 raters per item to count). metric: 'interval' or 'ordinal'."""
    units = [[float(v) for v in u if pd.notna(v)] for u in units]
    units = [u for u in units if len(u) >= 2]
    if not units:
        return float("nan")
    values = sorted({v for u in units for v in u})
    idx = {v: i for i, v in enumerate(values)}
    k = len(values)
    o = np.zeros((k, k))                               # coincidence matrix
    for u in units:
        m = len(u)
        for a, b in itertools.permutations(range(m), 2):
            o[idx[u[a]], idx[u[b]]] += 1.0 / (m - 1)
    n_c = o.sum(1); n = n_c.sum()
    if n <= 1 or k < 2:
        return float("nan")                            # no variation in the scores: alpha is undefined
    if metric == "interval":
        d = np.array([[(values[c] - values[e]) ** 2 for e in range(k)] for c in range(k)])
    else:                                              # ordinal: squared sum of the frequencies between the two ranks
        d = np.zeros((k, k))
        for c in range(k):
            for e in range(k):
                lo, hi = min(c, e), max(c, e)
                d[c, e] = (n_c[lo:hi + 1].sum() - (n_c[c] + n_c[e]) / 2) ** 2
    d_o = (o * d).sum() / n
    d_e = (np.outer(n_c, n_c) * d).sum() / (n * (n - 1))
    return float(1 - d_o / d_e) if d_e > 0 else float("nan")


def paired_diff(a, b, groups, B=1000, seed=0):
    """Mean of (b - a) over paired items with a patient-cluster bootstrap 95% interval."""
    df = pd.DataFrame({"d": np.asarray(b, float) - np.asarray(a, float), "g": groups}).dropna()
    if df.empty:
        return np.nan, np.nan, np.nan, 0
    m, lo, hi = J.bootstrap_mean(df.d, df.g, B, seed)
    return m, lo, hi, len(df)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, help="default: <run-dir>/results")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    he = args.run_dir / "restricted" / "human_eval"
    out_dir = args.out_dir or args.run_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    key = pd.read_csv(he / "key.csv", dtype=str).fillna({"audience": ""})
    files = sorted(he.glob("packets/*/ratings_*.csv"))
    if not files:
        raise SystemExit(f"no rating sheets under {he / 'packets'}")
    frames = []
    for f in files:
        r = pd.read_csv(f, dtype={"item_uid": str, "audience": str, "criterion": str, "score": str}).fillna({"audience": "", "score": ""})
        r["rater"] = f.stem.replace("ratings_", "")
        frames.append(r)
    R = pd.concat(frames, ignore_index=True)
    raw = R.score.str.strip()
    R["score"] = pd.to_numeric(raw, errors="coerce")
    valid = R.score.isin([1, 2, 3, 4, 5])
    n_missing, n_invalid = int((raw == "").sum()), int(((raw != "") & ~valid).sum())
    R = R[valid].copy()
    unknown = set(R.item_uid) - set(key.item_uid)
    if unknown:
        raise SystemExit(f"{len(unknown)} item ids in the sheets are not in key.csv (sheets from another packet set?)")
    R = R.drop(columns=["kind", "audience"]).merge(key, on="item_uid", how="left")
    raters = sorted(R.rater.unique())

    # ---- per item: mean over raters (scores) and the consensus score for the judge-agreement file
    item = R.groupby(["item_uid", "kind", "system", "item_id", "patient_id", "audience", "criterion"]).score.agg(["mean", "median", "count"]).reset_index()
    item["consensus"] = np.floor(item["median"] + 0.5).astype(int)
    item.rename(columns={"consensus": "score"})[["system", "item_id", "audience", "criterion", "score"]].to_csv(he / "human_ratings.csv", index=False)

    # ---- per system x criterion
    rows = []
    for (kind, system, crit), g in item.groupby(["kind", "system", "criterion"]):
        m, lo, hi = J.bootstrap_mean(g["mean"], g.patient_id, args.bootstrap, args.seed)
        rows.append({"kind": kind, "system": system, "criterion": crit, "mean_score": m, "ci_low": lo, "ci_high": hi,
                     "items": len(g), "patients": g.patient_id.nunique(), "ratings": int(g["count"].sum())})
    by_sys = pd.DataFrame(rows)
    by_sys.to_csv(out_dir / "human_eval_scores_by_system.csv", index=False)

    # ---- inter-rater agreement per criterion (items rated by ≥ 2 raters)
    agr = []
    for (kind, crit), g in R.groupby(["kind", "criterion"]):
        units = g.groupby("item_uid").score.apply(list).tolist()
        wide = g.pivot_table(index="item_uid", columns="rater", values="score")
        kappas = []
        for a, b in itertools.combinations(wide.columns, 2):
            both = wide[[a, b]].dropna()
            if len(both) >= 2:
                kappas.append(J.quadratic_kappa(both[a], both[b]))
        agr.append({"kind": kind, "criterion": crit, "items_with_2plus_raters": sum(len(u) >= 2 for u in units),
                    "krippendorff_alpha_ordinal": krippendorff_alpha(units, "ordinal"),
                    "krippendorff_alpha_interval": krippendorff_alpha(units, "interval"),
                    "mean_pairwise_quadratic_kappa": float(np.nanmean(kappas)) if kappas else float("nan"), "rater_pairs": len(kappas)})
    agr = pd.DataFrame(agr)
    agr.to_csv(out_dir / "human_eval_agreement.csv", index=False)

    # ---- paired system comparisons (same default pairs as the LLM judge)
    pairs = J.default_pairs(sorted(item.system.unique()))
    prow = []
    for a, b in pairs:
        A = item[item.system == a].set_index(["kind", "item_id", "audience", "criterion"])
        Bt = item[item.system == b].set_index(["kind", "item_id", "audience", "criterion"])
        common = A.index.intersection(Bt.index)
        if not len(common):
            continue
        for (kind, crit), idx in pd.Series(range(len(common)), index=common).groupby(level=["kind", "criterion"]):
            ix = idx.index
            m, lo, hi, n = paired_diff(A.loc[ix, "mean"], Bt.loc[ix, "mean"], A.loc[ix, "patient_id"].to_numpy(), args.bootstrap, args.seed)
            prow.append({"kind": kind, "criterion": crit, "system_a": a, "system_b": b, "mean_b_minus_a": m, "ci_low": lo, "ci_high": hi,
                         "paired_items": n,
                         "verdict": ("b better (interval excludes 0)" if np.isfinite(lo) and lo > 0 else
                                     "a better (interval excludes 0)" if np.isfinite(hi) and hi < 0 else "no reliable difference")})
    pw = pd.DataFrame(prow)
    pw.to_csv(out_dir / "human_eval_pairwise.csv", index=False)

    lines = [f"Human evaluation: {len(raters)} raters, {item.item_uid.nunique()} items, {len(R)} valid scores "
             f"({n_missing} missing and {n_invalid} invalid scores left out, never filled in).",
             "Scores 1-5; item score = mean over raters; 95% patient-bootstrap intervals.", ""]
    for kind in ("summary", "timeline"):
        sub = by_sys[by_sys.kind == kind]
        if len(sub):
            lines += [f"{kind.upper()} mean scores", sub.pivot_table(index="system", columns="criterion", values="mean_score").round(2).to_string(), ""]
    if len(agr):
        lines += ["INTER-RATER AGREEMENT (Krippendorff's alpha; > 0.667 is usually taken as acceptable for tentative conclusions)",
                  agr.round(3).to_string(index=False), ""]
    if len(pw):
        lines += ["PAIRED COMPARISONS (b − a)", pw.round(3).to_string(index=False), ""]
    if len(raters) < 2:
        lines.append("Only one rater: agreement cannot be estimated; use at least two raters per item.")
    (out_dir / "human_eval_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"consensus scores for the judge-agreement analysis: {he / 'human_ratings.csv'} (restricted)")


if __name__ == "__main__":
    main()
