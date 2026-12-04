"""Statistics shared by the model-comparison and fine-tuning stages: paired patient-level cluster bootstrap,
size-trend statements and metric plots.

Stage file (run by every pipeline through common/runner.py, in one shared namespace with the other stages).
Uses: numpy, pandas, matplotlib
Defines: cluster_bootstrap, trend_report, plot_metrics, verdict_vs_reference
"""

import matplotlib.ticker

def cluster_bootstrap(tables, metrics, B, seed, ref_label):
    """Paired patient-level bootstrap: point estimate, 95% CI, and difference vs. ref_label with its 95% CI."""
    labels = [l for l in tables if len(tables[l])]
    if not labels:
        return pd.DataFrame()
    pats = sorted(set.intersection(*[set(tables[l].index) for l in labels]))
    if not pats:
        return pd.DataFrame()
    idx = np.random.default_rng(seed).integers(0, len(pats), size=(B, len(pats)))
    out = []
    for name, num, den, better in metrics:
        have = [l for l in labels if num in tables[l].columns and den in tables[l].columns]   # e.g. teacher has no "agreement with teacher"
        if not have:
            continue
        reps, point = {}, {}
        for l in have:
            n = tables[l].loc[pats, num].to_numpy(float); d = tables[l].loc[pats, den].to_numpy(float)
            point[l] = n.sum() / d.sum() if d.sum() > 0 else np.nan
            with np.errstate(invalid="ignore", divide="ignore"):
                reps[l] = n[idx].sum(1) / d[idx].sum(1)
        if all(np.isnan(v) for v in point.values()):
            continue
        for l in have:
            lo, hi = np.nanpercentile(reps[l], [2.5, 97.5]) if np.isfinite(reps[l]).any() else (np.nan, np.nan)
            diff = reps[l] - reps[ref_label] if ref_label in reps else np.full(B, np.nan)
            dlo, dhi = np.nanpercentile(diff, [2.5, 97.5]) if np.isfinite(diff).any() else (np.nan, np.nan)
            out.append({"system": l, "metric": name, "higher_is_better": better, "value": point[l], "ci_low": lo, "ci_high": hi,
                        "reference": ref_label, "diff_vs_reference": point[l] - point.get(ref_label, np.nan), "diff_ci_low": dlo, "diff_ci_high": dhi,
                        "denominator": float(tables[l].loc[pats, den].sum()), "patients": len(pats)})
    return pd.DataFrame(out)

def _rank(x):
    return pd.Series(x).rank().to_numpy()

def trend_report(stats, size_of):
    """Plain statements per metric: values in size order, monotonic or not, largest-vs-smallest difference interval."""
    lines, rows = [], []
    for metric, g in stats.groupby("metric", sort=False):
        better = g.higher_is_better.iloc[0]
        g = g.assign(size=g.system.map(size_of)).dropna(subset=["size"]).sort_values("size")
        if len(g) < 2 or g.value.isna().all():
            continue
        vals = g.value.to_numpy()
        seq = " → ".join(f"{s}: {v:.3f}" for s, v in zip(g.system, vals))
        if better is None or (isinstance(better, float) and np.isnan(better)):
            lines.append(f"{metric} (descriptive): {seq}"); continue
        sign = 1 if better else -1
        mono = bool(np.all(sign * np.diff(vals) >= 0))
        rho = float(np.corrcoef(_rank(g["size"]), _rank(vals))[0, 1]) * sign if len(g) > 2 and np.nanstd(vals) > 0 else np.nan
        big, small = g.iloc[-1], g.iloc[0]
        # the paired difference largest − smallest, from the same bootstrap (reference = smallest model)
        d, lo, hi = big.diff_vs_reference, big.diff_ci_low, big.diff_ci_high
        sig = bool(np.isfinite(lo) and ((lo > 0) if better else (hi < 0)))
        worse = bool(np.isfinite(lo) and ((hi < 0) if better else (lo > 0)))
        verdict = ("larger is better, interval excludes 0" if sig else "larger is WORSE, interval excludes 0" if worse
                   else "no reliable difference (interval includes 0)")
        lines.append(f"{metric} ({'higher' if better else 'lower'} is better): {seq} | monotonic with size: {'yes' if mono else 'no'}"
                     f" | {big.system} − {small.system} = {d:+.3f} [{lo:+.3f}, {hi:+.3f}]: {verdict}")
        rows.append({"metric": metric, "monotonic": mono, "rank_correlation_with_size": rho, "largest_minus_smallest": d,
                     "ci_low": lo, "ci_high": hi, "verdict": verdict, "patients": int(g.patients.iloc[0])})
    return lines, pd.DataFrame(rows)

def plot_metrics(stats, size_of, path, title):
    show_m = [m for m in stats.metric.unique() if stats[stats.metric == m].higher_is_better.notna().any()
              and not stats[stats.metric == m].value.isna().all()][:9]
    if not show_m:
        return
    nc = 3; nr = math.ceil(len(show_m) / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.1 * nr), squeeze=False)
    for ax, m in zip(axes.flat, show_m):
        g = stats[stats.metric == m].assign(size=lambda d: d.system.map(size_of)).dropna(subset=["size"]).sort_values("size")
        ax.errorbar(g["size"], g.value, yerr=[g.value - g.ci_low, g.ci_high - g.value], fmt="-o", color="#1F6FB4", ecolor="#9db8d6",
                    capsize=3, lw=2, ms=5)
        ax.set_xscale("log"); ax.set_xticks(g["size"]); ax.set_xticklabels([f"{s:g}B" for s in g["size"]], fontsize=8)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(f"{m} ({'↑' if g.higher_is_better.iloc[0] else '↓'} better)", fontsize=9); ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)
    for ax in list(axes.flat)[len(show_m):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def verdict_vs_reference(stats, system, systems_in_order, what):
    """Plain statements comparing `system` with the bootstrap reference, one line per metric (used by the fine-tuning stages)."""
    lines = []
    for metric, g in stats.groupby("metric", sort=False):
        better = g.higher_is_better.iloc[0]
        row = g.set_index("system")
        if system not in row.index:
            continue
        vals = "; ".join(f"{s}: {row.loc[s, 'value']:.3f}" for s in systems_in_order if s in row.index)
        d, lo, hi = row.loc[system, "diff_vs_reference"], row.loc[system, "diff_ci_low"], row.loc[system, "diff_ci_high"]
        if better is None or (isinstance(better, float) and np.isnan(better)):
            lines.append(f"{metric} (descriptive): {vals}"); continue
        verdict = (f"improved by {what} (interval excludes 0)" if np.isfinite(lo) and ((lo > 0) if better else (hi < 0)) else
                   f"WORSE after {what} (interval excludes 0)" if np.isfinite(lo) and ((hi < 0) if better else (lo > 0)) else
                   "no reliable change (interval includes 0)")
        lines.append(f"{metric} ({'higher' if better else 'lower'} is better): {vals} | {system} − {g.reference.iloc[0]} = "
                     f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]: {verdict}")
    return lines
