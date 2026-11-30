"""docTR OCR wrapper. Loaded lazily so the portal starts without torch/docTR installed."""
from __future__ import annotations

_model = None


def doctr_ocr(images: list[bytes]) -> list[str]:
    global _model
    from doctr.io import DocumentFile
    from doctr.models import ocr_predictor
    if _model is None:
        import torch
        _model = ocr_predictor(pretrained=True)
        if torch.cuda.is_available():
            _model = _model.cuda()
    pages = DocumentFile.from_images(images)
    result = _model(pages)
    out = []
    for page in result.pages:
        lines = [" ".join(w.value for w in line.words) for block in page.blocks for line in block.lines]
        out.append("\n".join(lines))
    return out
