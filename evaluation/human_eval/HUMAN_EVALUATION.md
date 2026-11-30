# Human evaluation protocol

Human ratings are the reference standard for the summaries and timelines; the LLM judge (`../llm_judge/`) is an automated
proxy whose agreement with the human ratings is measured, not assumed.

## Who may rate, and where

* MIMIC-derived packets contain clinical text. Every rater needs **their own credentialed PhysioNet access** for MIMIC-IV-Note
  and must rate **on the approved machine**. Do not email, upload, print or photograph packets.
* Prefer raters with clinical training for faithfulness and coverage. At least **two raters per item** (three is better);
  agreement cannot be estimated with one.
* Raters work independently and do not discuss items until everyone has finished.

## What is rated

Every system exported to `RUN_DIR/restricted/judge_inputs/` by the pipelines:

| System name | Produced by |
|---|---|
| `pipeline:<model>\|after-checking` | main summaries after claim checking and repair (summarization pipeline) |
| `pipeline:<model>\|before-checking` | the same summaries before claim checking |
| `pipeline:<model>` | main timeline (longitudinal pipeline) |
| `size:<model>` | model-size comparison (timelines: longitudinal `--compare-models`; summaries: summarization `--compare-models`) |
| `finetune:<...>` | base / LoRA / teacher systems of the fine-tuning experiments |

System names are hidden from raters (blinded item codes, a different random order per rater). All systems of a sampled case
are included, so systems can be compared on the same items.

## Criteria and scale (1-5)

The criteria and level descriptions are **identical to the LLM judge's rubric** (they are read from
`../llm_judge/evitime_llm_judge.py`) and are printed at the top of every packet.

* Summaries: **faithfulness**, **coverage**, **temporal**, **uncertainty**, **audience** (doctor- or patient-facing version).
* Timelines: **event_accuracy**, **temporal_accuracy**, **completeness**.

Rate against the **note excerpts**. The *evidence lines* shown with a summary are what the system was given (extracted facts);
a claim that faithfully copies a wrong evidence line is still unfaithful to the notes. (The LLM judge grades summaries against
the evidence lines, so a difference between human and judge scores can point to an extraction error.)

Rules: every row gets an integer 1-5; leave a score blank only if the item cannot be judged (it is then counted as missing,
never filled in); comments must not quote the notes.

## Steps

```bash
RUN=evitime_mimic_runs/mimic_pilot     # the RUN_DIR of your pipeline runs

# 1. after the pipelines and evaluation/run_evaluation.py have run:
python evaluation/human_eval/make_rating_sheets.py --run-dir $RUN --raters R1 R2 R3 \
       --approval-basis "local workstation; raters individually credentialed on PhysioNet" --max-cases 10

# 2. each rater opens  $RUN/restricted/human_eval/packets/<rater>/packet.md  and fills  ratings_<rater>.csv  in place
#    (keep $RUN/restricted/human_eval/key.csv away from the raters: it unblinds the systems)

# 3. score, agreement, paired comparisons
python evaluation/human_eval/score_human_ratings.py --run-dir $RUN

# 4. agreement between the LLM judge and the humans
python evaluation/llm_judge/evitime_llm_judge.py --run-dir $RUN --approval-basis "..." \
       --human-ratings $RUN/restricted/human_eval/human_ratings.csv
```

`--max-cases N` samples N summary cases and N timeline patients (all systems of each); `0` = everything. Estimate the workload
first: items = (summary cases × 2 audiences + timeline patients) × systems, and every rater rates every item.

## Outputs

| File | Content |
|---|---|
| `results/human_eval_scores_by_system.csv` | mean score per system × criterion; item score = mean over raters; 95% patient-level bootstrap CI |
| `results/human_eval_agreement.csv` | Krippendorff's alpha (ordinal and interval) and mean pairwise quadratic-weighted kappa per criterion |
| `results/human_eval_pairwise.csv` | paired differences (adjacent sizes, fine-tuned vs base, after vs before checking) with 95% CIs |
| `results/human_eval_report.txt` | the above in words, with missing/invalid score counts |
| `restricted/human_eval/human_ratings.csv` | consensus score per item × criterion (median over raters, halves rounded up), the judge's `--human-ratings` input |

The `results/` files are aggregates (no text, no patient IDs). Report alpha with the scores: below about 0.67 the criterion is
not rated reliably enough to support conclusions, and the rubric or rater training should be revisited.
