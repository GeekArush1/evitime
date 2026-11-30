import json
import pymupdf
import pytest

LINES = ["DISCHARGE SUMMARY Date of Admit: 02/03/2026",
         "DIAGNOSIS: Cellulitis of left leg.",
         "Started on cefazolin 3 days ago.",
         "COURSE IN HOSPITAL: improved with antibiotics.",
         "Patient was advised follow up after one week in OPD."]


@pytest.fixture
def report_pdf(tmp_path):
    def make(lines=LINES, name="r.pdf"):
        doc = pymupdf.open(); p = doc.new_page()
        for i, l in enumerate(lines):
            p.insert_text((40, 60 + 18 * i), l, fontsize=10)
        path = tmp_path / name; doc.save(path); return str(path)
    return make


def llm_reply(*evs):
    return json.dumps([dict(concept=c, type=t, change=ch, value=None, evidence=ev) for c, t, ch, ev in evs])
