"""TEST-ONLY: writes invented MIMIC-IV-Note-format files (same columns, MIMIC-style layout, ___ redactions).
No real patient data; every sentence is generated from the templates below.

Usage: python tests/make_fake_mimic.py <root>   ->  <root>/physionet.org/files/mimic-iv-note/2.2/note/{discharge,radiology}*.csv*
"""
import os, random, sys, pandas as pd
from datetime import datetime, timedelta
R = random.Random(11)
root = sys.argv[1] if len(sys.argv) > 1 else "fake_mimic"
out = os.path.join(root, "physionet.org", "files", "mimic-iv-note", "2.2", "note")
os.makedirs(out, exist_ok=True)

PROBS = [("HTN", "hypertension"), ("HLD", "hyperlipidemia"), ("DM2", "type 2 diabetes"), ("CAD s/p CABG", None), ("AFib", None), ("CKD stage 3", None),
         ("COPD", None), ("HFrEF (EF 30%)", None), ("GERD", None), ("hypothyroidism", None), ("OSA", None), ("BPH", None)]
MEDS = [("Aspirin", "81 mg", "PO", "DAILY"), ("Atorvastatin", "40 mg", "PO", "QPM"), ("Metoprolol Succinate XL", "50 mg", "PO", "DAILY"),
        ("Lisinopril", "10 mg", "PO", "DAILY"), ("Furosemide", "40 mg", "PO", "DAILY"), ("Apixaban", "5 mg", "PO", "BID"),
        ("Metformin (Glucophage)", "500 mg", "PO", "BID"), ("Levothyroxine Sodium", "75 mcg", "PO", "DAILY"), ("Omeprazole", "20 mg", "PO", "DAILY"),
        ("Insulin Glargine", "100 unit/mL", "SC", "at bedtime"), ("Tamsulosin", "0.4 mg", "PO", "QHS"), ("Albuterol Inhaler", "2 PUFF", "IH", "Q6H:PRN")]
CC = [("shortness of breath", "dyspnea"), ("chest pain", "chest pain"), ("melena", "GI bleed"), ("fever", "pneumonia"), ("leg swelling", "CHF exacerbation"),
      ("confusion", "UTI"), ("abdominal pain", "pancreatitis")]

def lab_line(t, abn):
    w = f"{R.uniform(4, 15):.1f}"; h = f"{R.uniform(7, 15):.1f}"; p = str(R.randint(90, 400)); cr = f"{R.uniform(0.6, 2.8):.1f}"
    return (f"___ {t}AM BLOOD WBC-{w}{'*' if float(w) > 11 else ''} RBC-{R.uniform(3, 5):.2f}* Hgb-{h}{'*' if float(h) < 12 else ''} Hct-{R.uniform(25, 45):.1f}* "
            f"Plt Ct-{p}\n___ {t}AM BLOOD Glucose-{R.randint(70, 250)}* UreaN-{R.randint(8, 60)}* Creat-{cr}{'*' if float(cr) > 1.2 else ''} Na-{R.randint(128, 145)} "
            f"K-{R.uniform(3.2, 5.6):.1f} Cl-{R.randint(95, 108)} HCO3-{R.randint(18, 30)} AnGap-{R.randint(8, 18)}")

def discharge(pmh, meds, cc, dx, k):
    held = R.choice(meds)
    lines = ["", "Name:  ___                    Unit No:   ___", "", "Admission Date:  ___              Discharge Date:   ___", "",
             "Date of Birth:  ___             Sex:   " + R.choice(["M", "F"]), "", "Service: MEDICINE", "", "Allergies: ", R.choice(["Patient recorded as having No Known Allergies to Drugs", "Penicillins"]), "",
             "Attending: ___.", "", "Chief Complaint:", cc[0], "", "Major Surgical or Invasive Procedure:", R.choice(["None", "EGD ___", "Thoracentesis"]), "",
             "History of Present Illness:",
             f"Mr. ___ is a ___ y/o man with h/o {', '.join(p for p, _ in pmh[:3])} who presents with {R.randint(2, 5)} days of {cc[0]}. "
             f"He denies {R.choice(['chest pain', 'fevers', 'nausea'])}. {held[0].split()[0]} was {R.choice(['increased', 'started'])} {R.randint(1, 3)} weeks prior to admission. "
             f"In the ED, initial vitals were ___. Labs notable for Hgb {R.uniform(7, 11):.1f}. CXR showed possible {R.choice(['pneumonia', 'pulmonary edema'])}.",
             "", "Past Medical History:"] + [f"- {p}" for p, _ in pmh] + ["", "Social History:", "___", "Family History:",
             f"{R.choice(['Mother', 'Father'])} with {R.choice(['breast cancer', 'MI at age ___', 'diabetes'])}.", "", "Physical Exam:", "ADMISSION PHYSICAL EXAM:",
             "VS: ___ GENERAL: NAD", "LUNGS: Crackles at bases bilaterally", "EXTREMITIES: 2+ pitting edema to knees", "", "Pertinent Results:", "ADMISSION LABS:",
             lab_line("07:20", True), "", "DISCHARGE LABS:", lab_line("06:05", False), "", "Brief Hospital Course:",
             f"Mr. ___ is a ___ y/o man with {pmh[0][0]} admitted with {dx}.", "", "ACTIVE ISSUES:",
             f"# {dx}: Treated with IV furosemide on HD1, transitioned to PO on HD3. Possible contribution from dietary indiscretion.",
             f"# {held[0].split()[0]}: held given {R.choice(['melena', 'AKI', 'hypotension'])}, restarted at discharge." if k % 2 else
             f"# {held[0].split()[0]}: discontinued due to {R.choice(['bradycardia', 'hyperkalemia'])}.",
             "# HTN: {} {} was stopped, and {} {} was started.".format(*[x for m in R.sample(MEDS[:7], 2) for x in (m[0].split()[0], m[1])]),
             "", "Medications on Admission:", "The Preadmission Medication list is accurate and complete."] + \
            [f"{i + 1}. {m} {s} {r} {f}" for i, (m, s, r, f) in enumerate(meds)] + ["", "Discharge Medications:"] + \
            [f"{i + 1}. {m} {'___' if (i == 2 and k % 3 == 0) else s} {r} {f}" for i, (m, s, r, f) in enumerate(meds[:-1])] + \
            [f"{len(meds)}. Paracetamol 750 mg", "", "Discharge Disposition:", "Home", "", "Discharge Diagnosis:", f"Primary: {dx}", "Secondary: " + ", ".join(p for p, _ in pmh[:2]),
             "", "Discharge Condition:", "Mental Status: Clear and coherent.", "", "Discharge Instructions:", f"You were admitted for {dx}. Please weigh yourself every morning.",
             "", "Followup Instructions:", "___", ""]
    return "\n".join(lines)

def radiology(cc):
    return "\n".join(["EXAMINATION:  CHEST (PA AND LAT)", "", f"INDICATION:  ___ year old man with {cc[0]}  // eval for pneumonia", "",
                      "TECHNIQUE:  Chest PA and lateral", "", "COMPARISON:  ___", "", "FINDINGS: ", "",
                      R.choice(["Small bilateral pleural effusions with adjacent atelectasis.", "No focal consolidation. No pleural effusion.",
                                "Mild pulmonary edema, improved compared to 2 weeks ago."]), "", "IMPRESSION: ", "",
                      R.choice(["No acute cardiopulmonary process.", "Small left pleural effusion with atelectasis versus consolidation.",
                                "Mild pulmonary edema."])])

ds_rows, rr_rows, rd_rows = [], [], []
nid = 0
for s in range(60):
    subj = str(10000000 + s * 37)
    n_adm = R.choice([1, 1, 2, 2, 3, 4, 6]) if s % 5 else 6
    pmh = R.sample(PROBS, 5); meds = R.sample(MEDS, 6)
    t = datetime(2110 + R.randint(0, 60), R.randint(1, 12), R.randint(1, 28), 10)
    for a in range(n_adm):
        hadm = str(20000000 + s * 100 + a)
        cc = R.choice(CC)
        los = R.randint(2, 9)
        for j in range(R.randint(0, 3)):
            rt = t + timedelta(hours=6 + 20 * j)
            rid = f"{subj}-RR-{len(rr_rows) + 1}"
            rr_rows.append({"note_id": rid, "subject_id": subj, "hadm_id": hadm if j < 2 else None, "note_type": "RR", "note_seq": j + 1,
                            "charttime": rt, "storetime": rt + timedelta(hours=2) if j else None, "text": radiology(cc)})
            rd_rows.append({"note_id": rid, "subject_id": subj, "field_name": "exam_name", "field_value": "CHEST (PA AND LAT)", "field_ordinal": 1})
        dt = t + timedelta(days=los)
        ds_rows.append({"note_id": f"{subj}-DS-{a + 1}", "subject_id": subj, "hadm_id": hadm, "note_type": "DS", "note_seq": a + 1,
                        "charttime": dt, "storetime": dt + timedelta(hours=R.randint(1, 30)), "text": discharge(pmh, meds, cc, cc[1], a)})
        t = dt + timedelta(days=R.randint(20, 500))
        if R.random() < 0.3:
            meds = meds[1:] + [R.choice(MEDS)]
    # an outpatient radiology study without hadm_id
    rid = f"{subj}-RR-{len(rr_rows) + 1}"
    rr_rows.append({"note_id": rid, "subject_id": subj, "hadm_id": None, "note_type": "RR", "note_seq": 9, "charttime": t, "storetime": t + timedelta(hours=1), "text": radiology(R.choice(CC))})

pd.DataFrame(ds_rows).to_csv(f"{out}/discharge.csv.gz", index=False, compression="gzip")
pd.DataFrame(rr_rows).to_csv(f"{out}/radiology.csv", index=False)
pd.DataFrame([{"note_id": d["note_id"], "subject_id": d["subject_id"], "field_name": "author", "field_value": "___", "field_ordinal": 1} for d in ds_rows]).to_csv(f"{out}/discharge_detail.csv", index=False)
pd.DataFrame(rd_rows).to_csv(f"{out}/radiology_detail.csv", index=False)
# a decoy copy elsewhere, to test the file-preference rule
os.makedirs(os.path.join(root, "decoy"), exist_ok=True)
print(f"fake MIMIC-format files: {len(ds_rows)} discharge, {len(rr_rows)} radiology -> {out}")
