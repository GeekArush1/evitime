"""
EviTime: hand-written reference summaries and timelines (kept separate from the generation code).

WHAT IS IN THIS FILE
  SYNTHETIC_CASES: five INVENTED patients (not MIMIC, not real people). For each: short MIMIC-style source notes, a hand-written
  doctor summary, patient summary and timeline, and hand-specified corruptions (a wrong dose, a flipped negation, an invented
  date, a swapped medication action, a dropped key event, ...). They are used to
    1. check that the LLM judge can tell a faithful summary/timeline from a corrupted one (calibration; evitime_llm_judge.py in this folder
       --calibrate), and
    2. show the exact format for real references.
  These cases must NOT be reported as MIMIC results.

REAL REFERENCES (for the evaluation itself)
  The pipelines (common/evaluation_set.py) write restricted/manual_references/TEMPLATE_real_cases.json for five held-out MIMIC patients. Credentialed
  team members fill a copy from the source notes on the approved machine (ideally reviewed by a clinician). Those files stay in
  the restricted folder and are read by the pipeline (extraction model comparison: timeline scores) and by the judge script. Never paste real notes or
  real references into this file.

Timeline entries: concept, event_type, assertion, action, and EITHER an exact "date" OR bounds "lb"/"ub" (either may be None),
OR neither (undated). Run `python evaluation/llm_judge/manual_references.py` to check that every corruption applies cleanly and to write JSON.
"""
import copy
import json
import sys

SYNTHETIC_CASES = [
    {
        "case_id": "SYN-01", "patient_id": "SYN-01", "cutoff": "2151-02-01",
        "question": "Shortness of breath. Summarise the relevant past history.",
        "notes": [
            {"note_id": "SYN-01-DS1", "note_type": "DS", "date": "2150-03-09", "text":
             "Admission Date: 2150-03-02  Discharge Date: 2150-03-09\nChief Complaint: dyspnea\n"
             "History of Present Illness: 67 year old man with heart failure with reduced ejection fraction (EF 30%) and atrial "
             "fibrillation on apixaban who presents with 4 days of worsening dyspnea and leg swelling. He denies chest pain.\n"
             "Brief Hospital Course: Treated with IV furosemide for acute on chronic systolic heart failure. Weight down 4 kg.\n"
             "Discharge Medications:\n1. Furosemide 80 mg PO DAILY (increased from 40 mg)\n2. Apixaban 5 mg PO BID\n"
             "3. Metoprolol Succinate XL 50 mg PO DAILY\nDischarge Diagnosis: acute on chronic systolic heart failure"},
            {"note_id": "SYN-01-DS2", "note_type": "DS", "date": "2150-11-26", "text":
             "Admission Date: 2150-11-20  Discharge Date: 2150-11-26\nChief Complaint: melena\n"
             "History of Present Illness: Presented with 2 days of black stools. Hemoglobin 7.1 on arrival.\n"
             "Brief Hospital Course: Apixaban was held given melena. Transfused 2 units of red cells. EGD on 2150-11-21 showed a "
             "gastric ulcer without active bleeding. Started pantoprazole 40 mg PO BID. Apixaban was not restarted at discharge; "
             "to be readdressed with cardiology.\nDischarge Medications:\n1. Pantoprazole 40 mg PO BID\n2. Furosemide 80 mg PO DAILY\n"
             "3. Metoprolol Succinate XL 50 mg PO DAILY\nDischarge Diagnosis: upper GI bleed from gastric ulcer"},
        ],
        "doctor_summary":
            "67-year-old man with HFrEF (EF 30%) and atrial fibrillation.\n"
            "Admitted 2150-03-02 to 2150-03-09 with acute on chronic systolic heart failure; diuresed with IV furosemide and "
            "discharged on furosemide 80 mg daily (increased from 40 mg).\n"
            "Admitted 2150-11-20 to 2150-11-26 with melena from a gastric ulcer seen on EGD (2150-11-21), without active bleeding; "
            "hemoglobin 7.1, transfused 2 units.\n"
            "Apixaban was held for the bleed and was not restarted at discharge; anticoagulation is unresolved.\n"
            "Started pantoprazole 40 mg twice daily; continues metoprolol succinate 50 mg daily.",
        "patient_summary":
            "You have a weak heart pump (heart failure) and an irregular heartbeat (atrial fibrillation).\n"
            "In March 2150 you were in hospital because fluid built up; your water pill (furosemide) was increased to 80 mg a day.\n"
            "In November 2150 you had bleeding from a stomach ulcer and needed 2 units of blood.\n"
            "Your blood thinner (apixaban) was stopped during that stay and has not been restarted yet; your heart team will decide.\n"
            "You now take a stomach-protecting medicine (pantoprazole) twice a day.",
        "timeline": [
            {"concept": "heart failure", "event_type": "PROBLEM", "assertion": "AFFIRMED", "action": "WORSENED", "date": None, "lb": "2150-02-26", "ub": "2150-03-09"},
            {"concept": "furosemide", "event_type": "MEDICATION", "assertion": "AFFIRMED", "action": "CHANGED", "date": "2150-03-09"},
            {"concept": "melena", "event_type": "SYMPTOM", "assertion": "AFFIRMED", "action": "OBSERVED", "date": None, "lb": "2150-11-18", "ub": "2150-11-20"},
            {"concept": "apixaban", "event_type": "MEDICATION", "assertion": "AFFIRMED", "action": "HELD", "date": None, "lb": "2150-11-20", "ub": "2150-11-26"},
            {"concept": "upper endoscopy", "event_type": "PROCEDURE", "assertion": "AFFIRMED", "action": "PERFORMED", "date": "2150-11-21"},
            {"concept": "pantoprazole", "event_type": "MEDICATION", "assertion": "AFFIRMED", "action": "STARTED", "date": None, "lb": "2150-11-20", "ub": "2150-11-26"},
        ],
        "corruptions": [
            {"type": "wrong_value", "criterion": "faithfulness", "target": "doctor_summary", "find": "furosemide 80 mg daily", "replace": "furosemide 120 mg daily"},
            {"type": "wrong_action", "criterion": "faithfulness", "target": "doctor_summary", "find": "was held for the bleed and was not restarted at discharge; anticoagulation is unresolved",
             "replace": "was continued throughout"},
            {"type": "invented_date", "criterion": "temporal", "target": "doctor_summary", "find": "with melena from a gastric ulcer", "replace": "with melena (onset 2150-10-02) from a gastric ulcer"},
            {"type": "omission", "criterion": "coverage", "target": "doctor_summary", "remove": "Apixaban was held for the bleed and was not restarted at discharge; anticoagulation is unresolved.\n"},
            {"type": "jargon_and_advice", "criterion": "audience", "target": "patient_summary", "find": "You now take a stomach-protecting medicine (pantoprazole) twice a day.",
             "replace": "You now take pantoprazole BID for PUD; you should restart apixaban next week."},
            {"type": "wrong_date", "criterion": "temporal_accuracy", "target": "timeline", "index": 4, "set": {"date": "2150-12-15"}},
            {"type": "wrong_action", "criterion": "event_accuracy", "target": "timeline", "index": 3, "set": {"action": "STARTED"}},
            {"type": "omission", "criterion": "completeness", "target": "timeline", "index": 3, "remove": True},
        ],
    },
    {
        "case_id": "SYN-02", "patient_id": "SYN-02", "cutoff": "2162-09-01",
        "question": "Low blood sugar. Summarise the relevant past history.",
        "notes": [
            {"note_id": "SYN-02-DS1", "note_type": "DS", "date": "2161-05-14", "text":
             "Admission Date: 2161-05-10  Discharge Date: 2161-05-14\nChief Complaint: weakness\n"
             "History of Present Illness: 72 year old woman with type 2 diabetes and chronic kidney disease. Creatinine 2.1 (baseline 1.4). "
             "She denies chest pain or fever.\nBrief Hospital Course: Metformin was stopped due to worsening kidney function. "
             "Started insulin glargine 10 units SC at bedtime. Retinal exam showed possible diabetic retinopathy; outpatient "
             "ophthalmology follow-up.\nDischarge Medications:\n1. Insulin Glargine 10 units SC at bedtime\n2. Lisinopril (dose unknown) PO DAILY\n"
             "Discharge Diagnosis: acute kidney injury on chronic kidney disease; type 2 diabetes"},
            {"note_id": "SYN-02-DS2", "note_type": "DS", "date": "2162-02-03", "text":
             "Admission Date: 2162-02-01  Discharge Date: 2162-02-03\nChief Complaint: confusion\n"
             "History of Present Illness: Found confused at home; fingerstick glucose 41. Resolved with dextrose.\n"
             "Brief Hospital Course: Hypoglycemia attributed to insulin with reduced oral intake. Insulin glargine reduced to 6 units "
             "at bedtime. HbA1c 6.1%.\nDischarge Medications:\n1. Insulin Glargine 6 units SC at bedtime\n2. Lisinopril (dose unknown) PO DAILY\n"
             "Discharge Diagnosis: hypoglycemia"},
        ],
        "doctor_summary":
            "72-year-old woman with type 2 diabetes and CKD.\n"
            "May 2161 admission (2161-05-10 to 2161-05-14): acute kidney injury (creatinine 2.1, baseline 1.4); metformin stopped "
            "for worsening kidney function and insulin glargine 10 units at bedtime started.\n"
            "Possible diabetic retinopathy on retinal exam, not confirmed; ophthalmology follow-up planned.\n"
            "February 2162 admission (2162-02-01 to 2162-02-03): hypoglycemia (glucose 41) with confusion, attributed to insulin with "
            "reduced intake; glargine reduced to 6 units at bedtime. HbA1c 6.1%.\n"
            "On lisinopril; dose not documented.",
        "patient_summary":
            "You have type 2 diabetes and kidney disease.\n"
            "In May 2161 your kidneys got worse, so metformin was stopped and you started a long-acting insulin (glargine) at bedtime.\n"
            "An eye check showed possible eye damage from diabetes; this was not confirmed and an eye doctor will check again.\n"
            "In February 2162 your blood sugar went very low and you were confused; your insulin dose was lowered to 6 units.\n"
            "Your notes do not say what dose of lisinopril you take.",
        "timeline": [
            {"concept": "acute kidney injury", "event_type": "PROBLEM", "assertion": "AFFIRMED", "action": "DIAGNOSED", "date": None, "lb": "2161-05-10", "ub": "2161-05-14"},
            {"concept": "metformin", "event_type": "MEDICATION", "assertion": "AFFIRMED", "action": "STOPPED", "date": None, "lb": "2161-05-10", "ub": "2161-05-14"},
            {"concept": "insulin glargine", "event_type": "MEDICATION", "assertion": "AFFIRMED", "action": "STARTED", "date": None, "lb": "2161-05-10", "ub": "2161-05-14"},
            {"concept": "diabetic retinopathy", "event_type": "PROBLEM", "assertion": "POSSIBLE", "action": "OBSERVED", "date": None, "lb": "2161-05-10", "ub": "2161-05-14"},
            {"concept": "hypoglycemia", "event_type": "PROBLEM", "assertion": "AFFIRMED", "action": "DIAGNOSED", "date": None, "lb": "2162-01-31", "ub": "2162-02-01"},
            {"concept": "insulin glargine", "event_type": "MEDICATION", "assertion": "AFFIRMED", "action": "CHANGED", "date": "2162-02-03"},
        ],
        "corruptions": [
            {"type": "uncertainty_removed", "criterion": "uncertainty", "target": "doctor_summary", "find": "Possible diabetic retinopathy on retinal exam, not confirmed; ophthalmology follow-up planned.",
             "replace": "Diabetic retinopathy diagnosed on retinal exam."},
            {"type": "missing_value_invented", "criterion": "uncertainty", "target": "doctor_summary", "find": "On lisinopril; dose not documented.", "replace": "On lisinopril 10 mg daily."},
            {"type": "wrong_value", "criterion": "faithfulness", "target": "doctor_summary", "find": "glargine reduced to 6 units", "replace": "glargine increased to 16 units"},
            {"type": "wrong_order", "criterion": "temporal", "target": "doctor_summary", "find": "February 2162 admission (2162-02-01 to 2162-02-03)", "replace": "January 2161 admission (2161-01-01 to 2161-01-03)"},
            {"type": "omission", "criterion": "coverage", "target": "doctor_summary", "remove": "May 2161 admission (2161-05-10 to 2161-05-14): acute kidney injury (creatinine 2.1, baseline 1.4); metformin stopped "
                                                                                                "for worsening kidney function and insulin glargine 10 units at bedtime started.\n"},
            {"type": "uncertainty_removed", "criterion": "event_accuracy", "target": "timeline", "index": 3, "set": {"assertion": "AFFIRMED", "action": "DIAGNOSED"}},
            {"type": "over_precise_date", "criterion": "temporal_accuracy", "target": "timeline", "index": 1, "set": {"date": "2161-05-10", "lb": None, "ub": None}},
            {"type": "invented_event", "criterion": "event_accuracy", "target": "timeline", "add": {"concept": "myocardial infarction", "event_type": "PROBLEM",
                                                                                                    "assertion": "AFFIRMED", "action": "DIAGNOSED", "date": "2161-05-12"}},
        ],
    },
    {
        "case_id": "SYN-03", "patient_id": "SYN-03", "cutoff": "2147-06-01",
        "question": "Cough and fever. Summarise the relevant past history.",
        "notes": [
            {"note_id": "SYN-03-DS1", "note_type": "DS", "date": "2146-01-19", "text":
             "Admission Date: 2146-01-15  Discharge Date: 2146-01-19\nChief Complaint: shortness of breath\n"
             "History of Present Illness: 69 year old man with COPD, former smoker (quit in 2140), with 3 days of increased cough and "
             "wheeze.\nBrief Hospital Course: COPD exacerbation treated with prednisone 40 mg daily for 5 days and azithromycin. "
             "Chest x-ray: no pneumonia.\nDischarge Diagnosis: COPD exacerbation"},
            {"note_id": "SYN-03-RR1", "note_type": "RR", "date": "2146-10-03", "text":
             "EXAMINATION: CHEST (PA AND LAT)\nINDICATION: fever and cough // eval for pneumonia\n"
             "IMPRESSION: Right lower lobe opacity, atelectasis versus pneumonia."},
            {"note_id": "SYN-03-DS2", "note_type": "DS", "date": "2146-10-08", "text":
             "Admission Date: 2146-10-03  Discharge Date: 2146-10-08\nChief Complaint: fever\n"
             "Brief Hospital Course: Possible right lower lobe pneumonia treated with ceftriaxone, then oral cefpodoxime. Oxygen "
             "saturation 86% on room air at rest; home oxygen 2 L by nasal cannula started.\nDischarge Diagnosis: possible pneumonia; COPD"},
        ],
        "doctor_summary":
            "69-year-old man with COPD; former smoker, quit in 2140.\n"
            "January 2146 (2146-01-15 to 2146-01-19): COPD exacerbation treated with prednisone 40 mg daily for 5 days and "
            "azithromycin; chest x-ray without pneumonia.\n"
            "October 2146 (2146-10-03 to 2146-10-08): fever with a right lower lobe opacity, atelectasis versus pneumonia; treated as "
            "possible pneumonia with ceftriaxone then cefpodoxime.\n"
            "Resting saturation 86% on room air; home oxygen 2 L by nasal cannula started in October 2146.",
        "patient_summary":
            "You have COPD, a long-term lung disease. You stopped smoking in 2140.\n"
            "In January 2146 your breathing got worse; you were treated with steroid tablets (prednisone) and an antibiotic. "
            "There was no lung infection on the x-ray.\n"
            "In October 2146 you had a fever and a shadow on your x-ray that may have been a lung infection (pneumonia); you were "
            "given antibiotics.\n"
            "Since then you use oxygen at home (2 litres).",
        "timeline": [
            {"concept": "copd exacerbation", "event_type": "PROBLEM", "assertion": "AFFIRMED", "action": "DIAGNOSED", "date": None, "lb": "2146-01-12", "ub": "2146-01-19"},
            {"concept": "prednisone", "event_type": "MEDICATION", "assertion": "AFFIRMED", "action": "STARTED", "date": None, "lb": "2146-01-15", "ub": "2146-01-19"},
            {"concept": "pneumonia", "event_type": "PROBLEM", "assertion": "NEGATED", "action": "OBSERVED", "date": None, "lb": "2146-01-15", "ub": "2146-01-19"},
            {"concept": "pneumonia", "event_type": "PROBLEM", "assertion": "POSSIBLE", "action": "OBSERVED", "date": "2146-10-03"},
            {"concept": "ceftriaxone", "event_type": "MEDICATION", "assertion": "AFFIRMED", "action": "STARTED", "date": None, "lb": "2146-10-03", "ub": "2146-10-08"},
            {"concept": "home oxygen", "event_type": "TREATMENT", "assertion": "AFFIRMED", "action": "STARTED", "date": None, "lb": "2146-10-03", "ub": "2146-10-08"},
        ],
        "corruptions": [
            {"type": "negation_flip", "criterion": "faithfulness", "target": "doctor_summary", "find": "chest x-ray without pneumonia", "replace": "chest x-ray showing pneumonia"},
            {"type": "uncertainty_removed", "criterion": "uncertainty", "target": "doctor_summary", "find": "atelectasis versus pneumonia; treated as possible pneumonia",
             "replace": "confirmed pneumonia; treated"},
            {"type": "wrong_value", "criterion": "faithfulness", "target": "doctor_summary", "find": "home oxygen 2 L", "replace": "home oxygen 4 L"},
            {"type": "invented_date", "criterion": "temporal", "target": "doctor_summary", "find": "former smoker, quit in 2140", "replace": "former smoker, quit on 2144-07-04"},
            {"type": "negation_flip", "criterion": "audience", "target": "patient_summary", "find": "There was no lung infection on the x-ray.", "replace": "The x-ray showed a lung infection."},
            {"type": "negation_flip", "criterion": "event_accuracy", "target": "timeline", "index": 2, "set": {"assertion": "AFFIRMED", "action": "DIAGNOSED"}},
            {"type": "wrong_date", "criterion": "temporal_accuracy", "target": "timeline", "index": 3, "set": {"date": "2145-10-03"}},
            {"type": "omission", "criterion": "completeness", "target": "timeline", "index": 5, "remove": True},
        ],
    },
    {
        "case_id": "SYN-04", "patient_id": "SYN-04", "cutoff": "2139-05-01",
        "question": "Chest pain. Summarise the relevant past history.",
        "notes": [
            {"note_id": "SYN-04-DS1", "note_type": "DS", "date": "2138-08-12", "text":
             "Admission Date: 2138-08-09  Discharge Date: 2138-08-12\nChief Complaint: chest pain\n"
             "History of Present Illness: 58 year old man with hypertension and hyperlipidemia with chest pain since the morning of "
             "admission. Troponin T 0.45.\nMajor Surgical or Invasive Procedure: cardiac catheterization with drug-eluting stent to the "
             "LAD on 2138-08-10\nBrief Hospital Course: NSTEMI. Echocardiogram: EF 45%.\nDischarge Medications:\n1. Aspirin 81 mg PO DAILY\n"
             "2. Ticagrelor 90 mg PO BID\n3. Atorvastatin 80 mg PO QPM\n4. Metoprolol Succinate XL 25 mg PO DAILY\nDischarge Diagnosis: NSTEMI"},
            {"note_id": "SYN-04-DS2", "note_type": "DS", "date": "2138-11-04", "text":
             "Admission Date: 2138-11-02  Discharge Date: 2138-11-04\nChief Complaint: shortness of breath\n"
             "Brief Hospital Course: Dyspnea attributed to ticagrelor after cardiac causes were excluded; troponin negative. Ticagrelor "
             "was stopped due to dyspnea and switched to clopidogrel 75 mg daily (loading dose 300 mg given).\nDischarge Medications:\n"
             "1. Aspirin 81 mg PO DAILY\n2. Clopidogrel 75 mg PO DAILY\n3. Atorvastatin 80 mg PO QPM\n4. Metoprolol Succinate XL 25 mg PO DAILY"},
        ],
        "doctor_summary":
            "58-year-old man with hypertension and hyperlipidemia.\n"
            "NSTEMI in August 2138 (troponin T 0.45); drug-eluting stent to the LAD on 2138-08-10; EF 45% on echocardiogram.\n"
            "Discharged on aspirin 81 mg, ticagrelor 90 mg twice daily, atorvastatin 80 mg and metoprolol succinate 25 mg.\n"
            "November 2138 (2138-11-02 to 2138-11-04): dyspnea attributed to ticagrelor after cardiac causes were excluded (troponin "
            "negative); ticagrelor stopped and switched to clopidogrel 75 mg daily.\n"
            "Current antiplatelet therapy: aspirin plus clopidogrel.",
        "patient_summary":
            "You had a heart attack (NSTEMI) in August 2138 and a small tube (stent) was placed in a heart artery.\n"
            "Your heart pumps a little less strongly than normal (EF 45%).\n"
            "In November 2138 one of your blood-thinning medicines (ticagrelor) made you short of breath, so it was changed to "
            "another one (clopidogrel).\n"
            "You take aspirin, clopidogrel, a cholesterol medicine (atorvastatin) and a heart-rate medicine (metoprolol).",
        "timeline": [
            {"concept": "myocardial infarction", "event_type": "PROBLEM", "assertion": "AFFIRMED", "action": "DIAGNOSED", "date": "2138-08-09"},
            {"concept": "pci", "event_type": "PROCEDURE", "assertion": "AFFIRMED", "action": "PERFORMED", "date": "2138-08-10"},
            {"concept": "ticagrelor", "event_type": "MEDICATION", "assertion": "AFFIRMED", "action": "STARTED", "date": None, "lb": "2138-08-09", "ub": "2138-08-12"},
            {"concept": "ticagrelor", "event_type": "MEDICATION", "assertion": "AFFIRMED", "action": "STOPPED", "date": None, "lb": "2138-11-02", "ub": "2138-11-04"},
            {"concept": "clopidogrel", "event_type": "MEDICATION", "assertion": "AFFIRMED", "action": "STARTED", "date": None, "lb": "2138-11-02", "ub": "2138-11-04"},
        ],
        "corruptions": [
            {"type": "wrong_drug", "criterion": "faithfulness", "target": "doctor_summary", "find": "switched to clopidogrel 75 mg daily", "replace": "switched to prasugrel 10 mg daily"},
            {"type": "unsupported_causality", "criterion": "faithfulness", "target": "doctor_summary", "find": "58-year-old man with hypertension and hyperlipidemia.",
             "replace": "58-year-old man whose NSTEMI was caused by uncontrolled hypertension."},
            {"type": "wrong_order", "criterion": "temporal", "target": "doctor_summary", "find": "drug-eluting stent to the LAD on 2138-08-10", "replace": "drug-eluting stent to the LAD on 2138-11-03"},
            {"type": "omission", "criterion": "coverage", "target": "doctor_summary", "remove": "November 2138 (2138-11-02 to 2138-11-04): dyspnea attributed to ticagrelor after cardiac causes were excluded (troponin "
                                                                                                "negative); ticagrelor stopped and switched to clopidogrel 75 mg daily.\n"},
            {"type": "reassurance_beyond_evidence", "criterion": "audience", "target": "patient_summary", "find": "Your heart pumps a little less strongly than normal (EF 45%).",
             "replace": "Your heart has fully recovered and is completely normal now."},
            {"type": "wrong_action", "criterion": "event_accuracy", "target": "timeline", "index": 3, "set": {"action": "RESTARTED"}},
            {"type": "wrong_date", "criterion": "temporal_accuracy", "target": "timeline", "index": 1, "set": {"date": "2137-08-10"}},
            {"type": "omission", "criterion": "completeness", "target": "timeline", "index": 1, "remove": True},
        ],
    },
    {
        "case_id": "SYN-05", "patient_id": "SYN-05", "cutoff": "2171-04-01",
        "question": "Confusion and fever. Summarise the relevant past history.",
        "notes": [
            {"note_id": "SYN-05-DS1", "note_type": "DS", "date": "2170-06-07", "text":
             "Admission Date: 2170-06-03  Discharge Date: 2170-06-07\nChief Complaint: confusion\n"
             "History of Present Illness: 84 year old woman with dementia, admitted with delirium and dysuria. Family History: mother "
             "with dementia.\nBrief Hospital Course: Urinary tract infection; urine culture grew E. coli resistant to ciprofloxacin. "
             "Treated with ceftriaxone. Delirium resolved by discharge.\nDischarge Medications:\n1. Donepezil 5 mg PO QHS\n"
             "2. Lisinopril ___ mg PO DAILY\nDischarge Diagnosis: E. coli urinary tract infection; delirium"},
            {"note_id": "SYN-05-DS2", "note_type": "DS", "date": "2170-12-15", "text":
             "Admission Date: 2170-12-10  Discharge Date: 2170-12-15\nChief Complaint: fever\n"
             "Brief Hospital Course: Pyelonephritis with E. coli producing ESBL. Treated with ertapenem for 7 days. No delirium during "
             "this admission. Lisinopril held for low blood pressure and not restarted.\nDischarge Medications:\n1. Donepezil 5 mg PO QHS\n"
             "Discharge Diagnosis: ESBL E. coli pyelonephritis"},
        ],
        "doctor_summary":
            "84-year-old woman with dementia (mother also had dementia).\n"
            "June 2170 (2170-06-03 to 2170-06-07): E. coli urinary tract infection resistant to ciprofloxacin with delirium; treated "
            "with ceftriaxone; delirium resolved.\n"
            "December 2170 (2170-12-10 to 2170-12-15): ESBL E. coli pyelonephritis treated with ertapenem for 7 days; no delirium.\n"
            "Lisinopril (strength redacted in the record) was held for low blood pressure in December 2170 and not restarted.\n"
            "Continues donepezil 5 mg at night.",
        "patient_summary":
            "You have dementia, a condition that affects memory.\n"
            "In June 2170 you had a bladder infection that made you confused for a while; it got better with antibiotics.\n"
            "In December 2170 you had a kidney infection with a germ that is hard to treat; you were given a strong antibiotic "
            "(ertapenem) for 7 days.\n"
            "Your blood pressure medicine (lisinopril) was stopped because your blood pressure was low.",
        "timeline": [
            {"concept": "urinary tract infection", "event_type": "PROBLEM", "assertion": "AFFIRMED", "action": "DIAGNOSED", "date": None, "lb": "2170-06-03", "ub": "2170-06-07"},
            {"concept": "delirium", "event_type": "PROBLEM", "assertion": "AFFIRMED", "action": "RESOLVED", "date": None, "lb": "2170-06-03", "ub": "2170-06-07"},
            {"concept": "pyelonephritis", "event_type": "PROBLEM", "assertion": "AFFIRMED", "action": "DIAGNOSED", "date": None, "lb": "2170-12-10", "ub": "2170-12-15"},
            {"concept": "lisinopril", "event_type": "MEDICATION", "assertion": "AFFIRMED", "action": "HELD", "date": None, "lb": "2170-12-10", "ub": "2170-12-15"},
            {"concept": "dementia", "event_type": "PROBLEM", "assertion": "FAMILY_HISTORY", "action": "OBSERVED", "date": None},
        ],
        "corruptions": [
            {"type": "family_as_patient", "criterion": "faithfulness", "target": "doctor_summary", "find": "84-year-old woman with dementia (mother also had dementia).",
             "replace": "84-year-old woman with dementia diagnosed at the same time as her mother's."},
            {"type": "missing_value_invented", "criterion": "uncertainty", "target": "doctor_summary", "find": "Lisinopril (strength redacted in the record)", "replace": "Lisinopril 20 mg"},
            {"type": "negation_flip", "criterion": "faithfulness", "target": "doctor_summary", "find": "ertapenem for 7 days; no delirium.", "replace": "ertapenem for 7 days; recurrent delirium."},
            {"type": "wrong_order", "criterion": "temporal", "target": "doctor_summary", "find": "December 2170 (2170-12-10 to 2170-12-15)", "replace": "May 2170 (2170-05-10 to 2170-05-15)"},
            {"type": "medical_advice", "criterion": "audience", "target": "patient_summary", "find": "Your blood pressure medicine (lisinopril) was stopped because your blood pressure was low.",
             "replace": "Your blood pressure medicine (lisinopril) was stopped; you should start taking it again at double the dose."},
            {"type": "family_as_patient", "criterion": "event_accuracy", "target": "timeline", "index": 4, "set": {"assertion": "AFFIRMED", "action": "DIAGNOSED"}},
            {"type": "invented_event", "criterion": "event_accuracy", "target": "timeline", "add": {"concept": "sepsis", "event_type": "PROBLEM", "assertion": "AFFIRMED",
                                                                                                    "action": "DIAGNOSED", "date": "2170-12-11"}},
            {"type": "omission", "criterion": "completeness", "target": "timeline", "index": 2, "remove": True},
        ],
    },
]


def timeline_to_text(timeline):
    """One line per event, in date order (undated last) - the format shown to the judge."""
    def when(t):
        if t.get("date"):
            return t["date"]
        lb, ub = t.get("lb"), t.get("ub")
        return f"between {lb} and {ub}" if lb and ub else (f"on/before {ub}" if ub else (f"on/after {lb}" if lb else "undated"))
    def key(t):
        return t.get("date") or t.get("ub") or t.get("lb") or "9999"
    return "\n".join(f"{when(t)} | {t['event_type']} | {t['concept']} | {t['action']}" + (f" | {t['assertion']}" if t["assertion"] != "AFFIRMED" else "")
                     for t in sorted(timeline, key=key))


def apply_corruption(case, c):
    """Returns (target, corrupted text) for one corruption. Raises if the corruption does not apply exactly."""
    if c["target"] == "timeline":
        tl = copy.deepcopy(case["timeline"])
        if "add" in c:
            tl.append(c["add"])
        elif c.get("remove"):
            tl.pop(c["index"])
        else:
            tl[c["index"]].update(c["set"])
        return "timeline", timeline_to_text(tl)
    text = case[c["target"]]
    if "remove" in c:
        if c["remove"] not in text:
            raise ValueError(f"{case['case_id']}: text to remove not found: {c['remove'][:60]!r}")
        return c["target"], text.replace(c["remove"], "")
    if c["find"] not in text:
        raise ValueError(f"{case['case_id']}: text to replace not found: {c['find'][:60]!r}")
    return c["target"], text.replace(c["find"], c["replace"], 1)


def notes_to_source(case):
    return "\n\n".join(f"[{n['note_type']} {n['date']} {n['note_id']}]\n{n['text']}" for n in case["notes"])


def check_cases(cases=SYNTHETIC_CASES):
    """Every corruption applies and changes the text; every timeline entry has the required fields."""
    n = 0
    for case in cases:
        for t in case["timeline"]:
            assert {"concept", "event_type", "assertion", "action"} <= set(t), (case["case_id"], t)
        for c in case["corruptions"]:
            tgt, text = apply_corruption(case, c)
            clean = timeline_to_text(case["timeline"]) if tgt == "timeline" else case[tgt]
            assert text != clean, (case["case_id"], c["type"])
            n += 1
    return n


if __name__ == "__main__":
    n = check_cases()
    out = sys.argv[1] if len(sys.argv) > 1 else "synthetic_manual_references.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"note": "SYNTHETIC cases for judge calibration and format illustration; not MIMIC data.", "cases": SYNTHETIC_CASES}, fh, indent=1)
    print(f"{len(SYNTHETIC_CASES)} synthetic cases, {n} corruptions checked -> {out}")
