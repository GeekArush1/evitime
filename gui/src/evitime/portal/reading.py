"""Turn an uploaded file into text: PDF text layer first, OCR for scans and photos."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

PAGE_SEP = "\n\f\n"
MIN_CHARS_PER_PAGE = 200
IMAGE_EXT = {".png", ".jpg", ".jpeg"}
OCR = Callable[[list[bytes]], list[str]]


class UnreadableDocument(Exception):
    """The file cannot be turned into text; the message is shown to the uploader."""


@dataclass
class Document:
    text: str
    source: Literal["text", "ocr"]
    page_starts: list[int] = field(default_factory=list)


def _join(pages: list[str], source) -> Document:
    starts, pos = [], 0
    for p in pages:
        starts.append(pos); pos += len(p) + len(PAGE_SEP)
    return Document(PAGE_SEP.join(pages), source, starts)


def _ocr(images: list[bytes], ocr: OCR | None) -> Document:
    if ocr is None:
        raise UnreadableDocument("This file has no text layer and OCR is not available.")
    pages = ocr(images)
    if not any(p.strip() for p in pages):
        raise UnreadableDocument("OCR found no text in this file.")
    return _join([p.strip() for p in pages], "ocr")


def read_document(path: str, ocr: OCR | None = None) -> Document:
    import pymupdf
    p = Path(path); ext = p.suffix.lower()
    if not p.exists() or p.stat().st_size == 0:
        raise UnreadableDocument("The file is empty.")
    if ext in IMAGE_EXT:
        return _ocr([p.read_bytes()], ocr)
    if ext != ".pdf":
        raise UnreadableDocument(f"Unsupported file type '{ext or 'none'}'. Upload a PDF, PNG or JPG.")
    try:
        doc = pymupdf.open(p)
    except Exception:
        raise UnreadableDocument("The PDF is damaged and cannot be opened.")
    if doc.page_count == 0:
        raise UnreadableDocument("The PDF has no pages.")
    pages = [pg.get_text() for pg in doc]
    if sum(len(t.strip()) for t in pages) >= MIN_CHARS_PER_PAGE * len(pages):
        return _join([t.strip() for t in pages], "text")
    return _ocr([pg.get_pixmap(dpi=200).tobytes("png") for pg in doc], ocr)
