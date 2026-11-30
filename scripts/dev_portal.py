"""Run the portal locally. Uses a real model server when EVITIME_LLM_URL is set, otherwise a small
keyword stand-in that is good enough to click through the UI (not for results).

    EVITIME_DEMO_PW=... python scripts/dev_portal.py      # http://127.0.0.1:8000
"""
import json, os, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import uvicorn
from evitime.extract import split_sentences
from evitime.lexicon import LEXICON
from evitime.portal.app import create_app
from evitime.portal.llm import VLLMClient

KEYWORDS = {**{k: v[0] for k, v in LEXICON.items()}, "cellulitis": "PROBLEM", "hypertension": "PROBLEM",
            "diabetes": "PROBLEM", "dermatitis": "PROBLEM", "parkinson": "PROBLEM", "ultrasound": "INVESTIGATION",
            "creatinine": "INVESTIGATION", "cefazolin": "TREATMENT", "insulin": "TREATMENT", "discharged": "OUTCOME"}


class KeywordLLM:
    """Stand-in for UI work only: finds lexicon words, answers questions with the matching events."""
    def complete(self, prompt: str) -> str:
        if prompt.startswith("Extract clinical events"):
            text = prompt.split("Text:\n", 1)[1]
            out = []
            for _, _, s in split_sentences(text):
                for k, t in KEYWORDS.items():
                    if k in s.lower():
                        out.append(dict(concept=k, type=t, change="noted", value=None, evidence=s))
            return json.dumps(out)
        if prompt.startswith("Classify"):
            return "other"
        lines = re.findall(r"\[E([0-9a-f]{12})\] ([^:]+): (.+?) noted \((\w+)\)", prompt)
        q = prompt.rsplit("Question:", 1)[-1].lower()
        hits = [l for l in lines if "Summarize" in prompt or l[2] in q]
        return " ".join(f"{c.capitalize()} noted{'' if d.startswith('date uncertain') else ' on ' + d} [E{i}]." for i, d, c, _ in hits) or "NONE"


def main():
    data = Path(os.environ.get("EVITIME_PORTAL_DATA", "portal_data")); data.mkdir(exist_ok=True)
    url = os.environ.get("EVITIME_LLM_URL")
    llm = VLLMClient(url, os.environ.get("EVITIME_LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")) if url else KeywordLLM()
    ocr = None
    if os.environ.get("EVITIME_OCR") == "1":
        from evitime.portal.ocr import doctr_ocr as ocr
    app = create_app(str(data / "portal.db"), str(data / "uploads"), llm, ocr=ocr,
                     secret=os.environ.get("EVITIME_SECRET", os.urandom(16).hex()))
    uvicorn.run(app, host=os.environ.get("EVITIME_HOST", "127.0.0.1"), port=int(os.environ.get("EVITIME_PORT", 8000)))


if __name__ == "__main__":
    main()
