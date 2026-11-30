import pymupdf, pytest
from evitime.portal.reading import read_document, UnreadableDocument

SENT = "Patient was diagnosed with type 2 diabetes mellitus on 12/05/2026."


def typed_pdf(path, pages=1):
    doc = pymupdf.open()
    for _ in range(pages):
        p = doc.new_page()
        for i in range(6):
            p.insert_text((50, 80 + 20 * i), SENT)
    doc.save(path)


def image_pdf(path):
    src = pymupdf.open(); p = src.new_page(); p.insert_text((50, 80), "Impression: normal study")
    png = p.get_pixmap(dpi=100).tobytes("png")
    doc = pymupdf.open(); q = doc.new_page(); q.insert_image(q.rect, stream=png); doc.save(path)


def test_typed_pdf_uses_text_layer(tmp_path):
    f = tmp_path / "a.pdf"; typed_pdf(f, pages=2)
    d = read_document(str(f))
    assert d.source == "text" and SENT in d.text
    assert d.page_starts[0] == 0 and len(d.page_starts) == 2 and d.text[d.page_starts[1]:].startswith("Patient")


def test_image_pdf_calls_ocr(tmp_path):
    f = tmp_path / "scan.pdf"; image_pdf(f)
    seen = []
    def fake_ocr(images):
        seen.append(len(images)); assert images[0][:4] == b"\x89PNG"
        return ["Impression: normal study"]
    d = read_document(str(f), ocr=fake_ocr)
    assert d.source == "ocr" and d.text == "Impression: normal study" and seen == [1]


def test_photo_goes_to_ocr(tmp_path):
    f = tmp_path / "photo.jpg"
    doc = pymupdf.open(); p = doc.new_page(); p.insert_text((50, 80), "x")
    f.write_bytes(p.get_pixmap(dpi=50).tobytes("jpg"))
    assert read_document(str(f), ocr=lambda imgs: ["hello"]).text == "hello"


@pytest.mark.parametrize("name,data", [("empty.pdf", b""), ("note.docx", b"PK\x03\x04abc"), ("bad.pdf", b"not a pdf at all")])
def test_unreadable_inputs(tmp_path, name, data):
    f = tmp_path / name; f.write_bytes(data)
    with pytest.raises(UnreadableDocument):
        read_document(str(f), ocr=lambda imgs: ["x"])


def test_scan_without_ocr_is_unreadable(tmp_path):
    f = tmp_path / "scan.pdf"; image_pdf(f)
    with pytest.raises(UnreadableDocument) as e:
        read_document(str(f), ocr=None)
    assert "OCR" in str(e.value)
