# Annotation guide: Kamineni gold timelines

One file per demo patient on Ada: `data/kamineni_gold/Patient N.jsonl` (never committed).
One JSON object per line:

    {"report_file": "MultipleEpisode-PAT1-File1.pdf", "concept": "cellulitis", "type": "PROBLEM", "date": "2026-05-13", "evidence": "Cellulitis of other parts of limb"}

**What counts as an event.** A clinical fact a doctor would want on the timeline:
- PROBLEM: a diagnosis or active condition (ICD diagnoses, "known case of hypertension").
- INVESTIGATION: a test, scan or lab result that was done (ordered and not done does not count).
- TREATMENT: a drug started, stopped or changed, a procedure, a diet only if clinically specific.
- OUTCOME: improvement, worsening, discharge, death, transfer.

Skip negated findings ("no fever"), billing and nursing workflow lines ("Bill ready"), and repeated
orders that add nothing new. Record each fact once per report, at its first mention.

**Concept.** Short, lower-case clinical name as written (`type 2 diabetes mellitus`, `cefazolin`).

**Date.** The day the event happened, as `YYYY-MM-DD`, read day-first from the report (12/05/2026 is
12 May). Use the order or result date if that is the only date. If the report gives no date for the
event, write `null`; do not guess.

**Evidence.** Copy the shortest phrase from the report that shows the event.

Examples by report type:
- Case sheet: `Essential (primary) hypertension ICD-I10 Final` -> PROBLEM `essential hypertension`, date of the encounter.
- Discharge summary: `H/O burning micturition since 10 days` -> PROBLEM `burning micturition`, date null unless the admission date is given (then admission minus 10 days is allowed only if the summary states the admission date).
- Radiology: `IMPRESSION: Normal study` -> INVESTIGATION `ultrasound kub`, the study date.
- Lab: `Haemoglobin 9.8 g/dL` -> INVESTIGATION `haemoglobin` with the value in the evidence.

Also fill `data/kamineni_gold/report_types.json` with `{filename: type}` for every file.
