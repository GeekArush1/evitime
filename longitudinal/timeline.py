"""§17: chronological timeline table and plot.

Stage file (run by every pipeline through common/runner.py, in one shared namespace with the other stages).
Uses: GLOBAL_VIEW, view_as_of, fmt_when, fmt_attrs
Defines: timeline_table, plot_timeline
"""

# ## 17. Chronological timeline
#
# Events are ordered by their best-known date (start, else upper bound). Admission-timed events are drawn as a hollow marker at the discharge date (with a bar back to the lower bound only when that bound is within 60 days); bounded events (BOUNDED: "on/before", "between … and …", "present by") as a left-pointing marker at their upper bound; **undated events are listed and drawn in a separate column**, never placed on a fabricated date. Hollow markers = interval or bounded time, filled = exact day, red ring = a missing medication attribute, black ring = conflicting attributes. Lab results are summarised (abnormal values only, unlabelled) to keep the plot readable.

TYPE_COLORS = {"PROBLEM": "#9B2335", "SYMPTOM": "#B5651D", "FINDING": "#7A5C9E", "MEDICATION": "#2E8B57", "INVESTIGATION": "#1F6FB4",
               "PROCEDURE": "#6A4C93", "TREATMENT": "#3D8B8B", "OUTCOME": "#D08A0A", "ALLERGY": "#555555"}

def timeline_table(pid, cutoff=None, include_labs="abnormal"):
    view = view_as_of(pid, cutoff)
    evs = list(view.patient_events(pid))
    if include_labs == "abnormal":
        evs = [e for e in evs if not ("regex_lab" in e["methods"] and "abnormal" not in e["flags"])]
    rows = []
    for e in evs:
        rel = [f"{t}→{view.by_id[d]['short_id']}" + ("" if b == "DOCUMENTED" else f" ({b.lower()})")
               for d, t, b in view.adj.get(e["ev_id"], []) if t in ("TREATS", "STOPPED_DUE_TO") and view.by_id[d] is not e][:3]
        rows.append({"id": e["short_id"], "when": fmt_when(e), "_sort": sort_date(e) or "9999", "precision": e["time_precision"], "basis": e["time_basis"],
                     "type": e["event_type"], "concept": e["normalized_concept"], "action": e["action"], "assertion": e["assertion"],
                     "attributes": fmt_attrs(e), "missing": ",".join(e["missing_attributes"]), "conflict": ",".join(e["conflicting_attributes"]),
                     "related": ", ".join(rel), "sources": ",".join(e["note_ids"][:3]), "evidence": e["evidence"]})
    df = pd.DataFrame(rows)
    return df.sort_values(["_sort", "type", "id"]).drop(columns="_sort") if len(df) else df

def plot_timeline(pid, path=None):
    evs = [e for e in GLOBAL_VIEW.patient_events(pid) if e["experiencer"] == "PATIENT" and e["assertion"] in ("AFFIRMED", "HISTORICAL", "POSSIBLE")
           and not ("regex_lab" in e["methods"] and "abnormal" not in e["flags"])]
    lanes = ["PROBLEM", "OUTCOME", "SYMPTOM", "FINDING", "MEDICATION", "INVESTIGATION", "PROCEDURE", "TREATMENT"]
    dated = [e for e in evs if sort_date(e)]
    fig, ax = plt.subplots(figsize=(14, 5))
    if dated:
        xs = [pd.Timestamp(sort_date(e)) for e in dated]; xmin, xmax = min(xs), max(xs)
        und_x = xmax + pd.Timedelta(days=int(max((xmax - xmin).days, 30) * 0.12))
    else:
        und_x = pd.Timestamp("2100-01-01")
    rng = np.random.default_rng(0)
    for e in evs:
        y = (lanes.index(e["event_type"]) if e["event_type"] in lanes else len(lanes) - 1) + rng.uniform(-0.25, 0.25)
        c = TYPE_COLORS.get(e["event_type"], "#555")
        p = e["time_precision"]
        if sort_date(e):
            x = pd.Timestamp(sort_date(e))
            if p == "ENCOUNTER" and e.get("time_lb") and (x - pd.Timestamp(e["time_lb"])).days <= 60:
                ax.plot([pd.Timestamp(e["time_lb"]), x], [y, y], color=c, lw=4, alpha=0.25)   # short admissions only; long bounds would mislead
            marker = "<" if p == "BOUNDED" else "o"
            ax.scatter([x], [y], s=55, marker=marker, facecolors=c if p == "DAY" else "white", edgecolors=c, linewidths=1.8, zorder=3)
        else:
            x = und_x; ax.scatter([x], [y], s=55, marker="D", facecolors="white", edgecolors=c, linewidths=1.8, zorder=3)
        if e["event_type"] == "MEDICATION" and e["missing_attributes"]:
            ax.scatter([x], [y], s=160, facecolors="none", edgecolors="#B3261E", linewidths=1.2, zorder=2)
        if e["conflicting_attributes"]:
            ax.scatter([x], [y], s=240, facecolors="none", edgecolors="black", linewidths=1.0, zorder=2)
        if DISPLAY_LEVEL != "aggregate" and e["event_type"] != "INVESTIGATION" and len(evs) <= 120:
            ax.annotate(e["short_id"], (x, y), xytext=(0, 5), textcoords="offset points", fontsize=6, ha="center")
    for r in ENCOUNTERS[(ENCOUNTERS.patient_id == pid) & ENCOUNTERS.discharge_time.notna()].itertuples():
        ax.axvline(pd.Timestamp(r.discharge_time), color="#bbb", lw=0.8, ls="--")
    ax.set_yticks(range(len(lanes))); ax.set_yticklabels(lanes, fontsize=8)
    ax.set_ylim(-0.7, len(lanes) - 0.3)
    ax.text(und_x, len(lanes) - 0.55, "undated", ha="center", fontsize=8, color="#555")
    ax.set_title(f"Patient {pid}: evidence-grounded timeline (dashed lines = discharge summaries; ◁ = bounded; ◇ = undated)", fontsize=9)
    ax.grid(axis="x", alpha=0.25); fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig
