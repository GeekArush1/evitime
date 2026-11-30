"""Inventory and usability check of the Kamineni hospital data (run on ada; data never leaves the cluster).
Writes data/kamineni_report/report.json, page previews and, with --asr, transcripts."""
import argparse, json, re, subprocess, sys, wave
from pathlib import Path
from tqdm import tqdm
import pymupdf

ROOT = Path("data/kamineni"); OUT = Path("data/kamineni_report"); OUT.mkdir(exist_ok=True)
DATE = re.compile(r"\b(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|\d{4}-\d{2}-\d{2}|\d{1,2}\s*(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s*,?\s*\d{2,4})\b", re.I)
PHI = {"phone": re.compile(r"\b[6-9]\d{9}\b"), "id_label": re.compile(r"\b(UHID|MRN|IP\s*No|OP\s*No|Reg(istration)?\s*No|Aadhaar)\b", re.I),
       "name_label": re.compile(r"\b(Patient\s*Name|Name)\s*[:\-]", re.I), "age_sex": re.compile(r"\b\d{1,3}\s*(Y|Yrs|years)\s*/?\s*(M|F|Male|Female)\b", re.I)}
SECT = re.compile(r"^\s*(chief complaints?|history of present illness|hopi|past history|diagnosis|final diagnosis|investigations?|treatment|course in (the )?hospital|hospital course|medications?|advice|follow[- ]?up|impression|findings|examination|vitals)\b", re.I | re.M)

def mask(s): return re.sub(r"\d", "#", s)

ap = argparse.ArgumentParser(); ap.add_argument("--asr", default=""); a = ap.parse_args()
report = {}
for f in tqdm(sorted(p for p in ROOT.rglob("*") if p.is_file()), desc="files"):
    key = str(f.relative_to(ROOT)); kind = subprocess.run(["file", "-b", str(f)], capture_output=True, text=True).stdout.strip()
    r = {"bytes": f.stat().st_size, "type": kind[:60]}
    if "PDF" in kind:
        doc = pymupdf.open(f); texts = [p.get_text() for p in doc]
        r.update(pages=len(doc), text_chars=[len(t.strip()) for t in texts], images=[len(p.get_images()) for p in doc])
        full = "\n".join(texts)
        r["has_text_layer"] = sum(r["text_chars"]) > 200 * len(doc)
        r["dates_found"] = len(DATE.findall(full)); r["sections"] = sorted({m.group(1).lower() for m in SECT.finditer(full)})
        r["phi_signals"] = {k: len(p.findall(full)) for k, p in PHI.items()}
        r["excerpt_masked"] = mask(" ".join(full.split())[:300])
        pix = doc[0].get_pixmap(dpi=40); pix.save(OUT / (key.replace("/", "__") + ".p1.png"))
    elif "WAVE" in kind:
        with wave.open(str(f)) as w: r["seconds"] = round(w.getnframes() / w.getframerate())
    elif "AAC" in kind or "Audio" in kind:
        r["seconds"] = None
    report[key] = r
if a.asr:
    from faster_whisper import WhisperModel
    try:
        m = WhisperModel(a.asr, device="cuda", compute_type="float16")
    except ValueError:  # older GPUs (e.g. GTX 1080 Ti) lack fast fp16 in CTranslate2
        m = WhisperModel(a.asr, device="cuda", compute_type="int8_float32")
    for key, r in tqdm([(k, v) for k, v in report.items() if "WAVE" in v["type"] or "AAC" in v["type"]], desc="asr"):
        segs, info = m.transcribe(str(ROOT / key), beam_size=5, vad_filter=True)
        text = " ".join(s.text.strip() for s in segs)
        r["asr_language"] = info.language; r["seconds"] = round(info.duration); r["asr_words"] = len(text.split())
        (OUT / (key.replace("/", "__") + ".txt")).write_text(text)
        r["asr_dates_found"] = len(DATE.findall(text)); r["asr_excerpt_masked"] = mask(text[:300])
(OUT / "report.json").write_text(json.dumps(report, indent=1)); print(json.dumps(report, indent=1))
