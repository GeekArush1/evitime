#!/usr/bin/env python3
"""Human evaluation, step 1: blinded rating packets and score sheets for each rater.

Reads the judge inputs that the pipelines exported (RUN_DIR/restricted/judge_inputs/: cases, sources, summaries, timelines of every
system that was run) and writes, under RUN_DIR/restricted/human_eval/ (restricted: the packets contain clinical text):

  packets/<rater>/packet.md          rubric + every item in a rater-specific random order: the note excerpts, the evidence lines
                                     the system was given (summaries), and the output to rate. System names are hidden.
  packets/<rater>/ratings_<rater>.csv one row per (item, criterion) with an empty `score` (1-5) and `comment` column to fill in.
  key.csv                            item -> system (the unblinding key). Do NOT give it to raters.
  manifest.json                      settings, counts, seed.

Every rater rates every item (needed for inter-rater agreement), and all systems of a sampled case are included (paired
comparisons). The criteria and 1-5 level descriptions are the same as the LLM judge's (evitime_llm_judge.py), so human scores and
judge scores can be compared (score_human_ratings.py writes the file for the judge's --human-ratings option).

Only people with their own credentialed PhysioNet access may rate MIMIC-derived packets, on the approved machine.

Example
  python evaluation/human_eval/make_rating_sheets.py --run-dir evitime_mimic_runs/mimic_pilot --raters R1 R2 R3 \
         --approval-basis "local workstation; raters individually credentialed on PhysioNet" --max-cases 10
"""
import argparse
import csv
import importlib.util
import json
import random
import secrets
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_judge_module():
    spec = importlib.util.spec_from_file_location("evitime_llm_judge", HERE.parent / "llm_judge" / "evitime_llm_judge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


J = load_judge_module()


def criteria_for(kind, audience=""):
    if kind == "summary":
        return list(J.SUMMARY_RUBRICS.items()) + [("audience", J.AUDIENCE_RUBRIC[audience])]
    return list(J.TIMELINE_RUBRICS.items())


def rubric_text():
    out = ["## Rating scale (1-5) — identical to the LLM judge's rubric", "",
           "Rate each criterion independently. Use only the notes shown with the item. If the output says something the notes do not",
           "support, that is a faithfulness error even if it might be true. The EVIDENCE LINES are what the system was given (extracted",
           "facts); a claim that copies a WRONG evidence line is still unfaithful to the notes.", ""]
    for title, rubs in (("Summaries", list(J.SUMMARY_RUBRICS.items()) + [("audience (doctor)", J.AUDIENCE_RUBRIC["doctor"]),
                                                                        ("audience (patient)", J.AUDIENCE_RUBRIC["patient"])]),
                        ("Timelines", list(J.TIMELINE_RUBRICS.items()))):
        out.append(f"### {title}")
        for name, rub in rubs:
            out.append(f"**{name}** — " + rub.replace("\n", "  \n"))
            out.append("")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--raters", nargs="+", required=True, help="rater codes (no names needed), e.g. R1 R2 R3")
    ap.add_argument("--approval-basis", default="", help="required: who approved this machine and these raters for MIMIC-derived text")
    ap.add_argument("--kinds", nargs="+", choices=["summary", "timeline"], default=["summary", "timeline"])
    ap.add_argument("--systems", nargs="*", help="only these systems (default: every system in the judge inputs)")
    ap.add_argument("--max-cases", type=int, default=0, help="sample this many summary cases / timeline patients (0 = all)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--force", action="store_true", help="overwrite an existing packet set (the old key is kept as key.<time>.csv)")
    args = ap.parse_args(argv)
    if len(args.approval_basis.strip()) < 15:
        ap.error("--approval-basis is required: rating packets contain MIMIC-derived clinical text")
    jd = args.run_dir / "restricted" / "judge_inputs"
    if not (jd / "cases.jsonl").exists():
        ap.error(f"{jd} has no judge inputs: run evaluation/run_evaluation.py for this RUN_DIR first")
    out = args.run_dir / "restricted" / "human_eval"
    if (out / "key.csv").exists() and not args.force:
        ap.error(f"{out / 'key.csv'} exists (ratings may be in progress); use --force to make a new packet set")
    if (out / "key.csv").exists():
        (out / "key.csv").rename(out / f"key.{int(Path(out / 'key.csv').stat().st_mtime)}.csv")

    cases = {c["case_id"]: c for c in J.read_jsonl(jd / "cases.jsonl")}
    sources = {s["patient_id"]: s["excerpts"] for s in J.read_jsonl(jd / "sources.jsonl")}
    keep = set(args.systems) if args.systems else None
    summaries = [s for s in J.read_jsonl(jd / "summaries.jsonl") if s["summary"].strip() and s["case_id"] in cases and (keep is None or s["system"] in keep)]
    timelines = [t for t in J.read_jsonl(jd / "timelines.jsonl") if t["events"] and (keep is None or t["system"] in keep)]
    rng = random.Random(args.seed)
    if args.max_cases:
        sc = sorted({s["case_id"] for s in summaries}); rng.shuffle(sc); sc = set(sc[:args.max_cases])
        tp = sorted({t["patient_id"] for t in timelines}); rng.shuffle(tp); tp = set(tp[:args.max_cases])
        summaries = [s for s in summaries if s["case_id"] in sc]; timelines = [t for t in timelines if t["patient_id"] in tp]

    items = []
    if "summary" in args.kinds:
        for s in summaries:
            c = cases[s["case_id"]]
            items.append({"uid": "S-" + secrets.token_hex(4), "kind": "summary", "system": s["system"], "item_id": s["case_id"],
                          "patient_id": s["patient_id"], "audience": s["audience"],
                          "context": f"QUESTION: {c['question']}\nRECORDS AVAILABLE BEFORE: {str(c['cutoff'])[:10]}\n\n"
                                     f"NOTE EXCERPTS (available before the cutoff):\n{J.excerpts_to_text(sources.get(s['patient_id'], []), c['cutoff'])}\n\n"
                                     "EVIDENCE LINES GIVEN TO THE SYSTEM:\n" + "\n".join(c["evidence_lines"]),
                          "output": f"{s['audience'].upper()}-FACING SUMMARY:\n{s['summary']}"})
    if "timeline" in args.kinds:
        for t in timelines:
            items.append({"uid": "T-" + secrets.token_hex(4), "kind": "timeline", "system": t["system"], "item_id": t["patient_id"],
                          "patient_id": t["patient_id"], "audience": "",
                          "context": "NOTE EXCERPTS:\n" + J.excerpts_to_text(sources.get(t["patient_id"], [])),
                          "output": "TIMELINE (time | type | concept | action | status | attributes):\n" + J.timeline_rows_to_text(t["events"])})
    if not items:
        sys.exit("no items to rate (no summaries/timelines in the judge inputs for the chosen systems)")

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "key.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["item_uid", "kind", "system", "item_id", "patient_id", "audience"])
        w.writeheader()
        for it in items:
            w.writerow({"item_uid": it["uid"], "kind": it["kind"], "system": it["system"], "item_id": it["item_id"],
                        "patient_id": it["patient_id"], "audience": it["audience"]})
    rub = rubric_text()
    for rater in args.raters:
        order = list(items)
        random.Random(f"{args.seed}:{rater}").shuffle(order)          # each rater sees a different order (no position effects)
        d = out / "packets" / rater
        d.mkdir(parents=True, exist_ok=True)
        md = [f"# EviTime human evaluation — rater {rater}", "",
              "Restricted: contains MIMIC-derived clinical text. Keep on the approved machine; do not copy, upload or share.",
              f"Items: {len(order)}. System names are hidden; items are in random order. Fill `ratings_{rater}.csv` (score 1-5 for every row;",
              "optional comment without quoting the notes). Do not discuss items with other raters before everyone has finished.", "", rub, ""]
        rows = []
        for n, it in enumerate(order, 1):
            md += ["---", f"## Item {n} of {len(order)} — `{it['uid']}` ({it['kind']}{', ' + it['audience'] + ' audience' if it['audience'] else ''})",
                   "", "```text", it["context"], "```", "", "```text", it["output"], "```", ""]
            for crit, _ in criteria_for(it["kind"], it["audience"]):
                rows.append({"item_uid": it["uid"], "kind": it["kind"], "audience": it["audience"], "criterion": crit, "score": "", "comment": ""})
        (d / "packet.md").write_text("\n".join(md), encoding="utf-8")
        with open(d / f"ratings_{rater}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, ["item_uid", "kind", "audience", "criterion", "score", "comment"])
            w.writeheader(); w.writerows(rows)
    n_s, n_t = sum(i["kind"] == "summary" for i in items), sum(i["kind"] == "timeline" for i in items)
    (out / "manifest.json").write_text(json.dumps({"raters": args.raters, "seed": args.seed, "summary_items": n_s, "timeline_items": n_t,
                                                   "systems": sorted({i["system"] for i in items}), "max_cases": args.max_cases,
                                                   "approval_basis_given": True}, indent=1))
    print(f"{len(items)} items ({n_s} summaries, {n_t} timelines) from {len({i['system'] for i in items})} systems; "
          f"packets for {len(args.raters)} raters -> {out} (restricted). Keep key.csv away from the raters.")


if __name__ == "__main__":
    main()
