from pathlib import Path
from types import SimpleNamespace

from app.ingestion.extractors import extract_document, file_format
from app.ingestion.extractors.pdf import extract_page


def test_native_pdf_text_avoids_ocr():
    page = SimpleNamespace(get_text=lambda mode: "  " + "x" * 40 + "  ")
    text, method = extract_page(page)
    assert text == "x" * 40
    assert method == "native"


def test_pdf_ocr_fallback(monkeypatch):
    import pytesseract

    class Pixmap:
        width = 1
        height = 1
        samples = b"\x00\x00\x00"

    page = SimpleNamespace(get_text=lambda mode: "short", get_pixmap=lambda **kwargs: Pixmap())
    monkeypatch.setattr(pytesseract, "image_to_string", lambda image, lang: " OCR text ")
    text, method = extract_page(page)
    assert (text, method) == ("OCR text", "ocr")


def test_text_extraction_strips_bom_and_whitespace(tmp_path: Path):
    source = tmp_path / "sample.md"
    source.write_text("\ufeff  body text  ", encoding="utf-8")
    records, method = extract_document(source)
    assert method == "md"
    assert records == [{"page_number": None, "extraction_method": "md", "text": "body text"}]


def test_markdown_extension_normalization():
    assert file_format("policy.MARKDOWN") == "markdown"


def test_unsupported_format_is_rejected(tmp_path: Path):
    source = tmp_path / "notes.csv"
    source.write_text("a,b", encoding="utf-8")
    try:
        extract_document(source)
    except ValueError as error:
        assert "Unsupported file format" in str(error)
    else:
        raise AssertionError("Expected unsupported format error")


def test_docx_extraction_preserves_paragraph_and_table_content(tmp_path: Path):
    from docx import Document

    source = tmp_path / "sample.docx"
    document = Document()
    document.add_paragraph("Before table")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Left"
    table.cell(0, 1).text = "Right"
    document.add_paragraph("After table")
    document.save(source)

    records, method = extract_document(source)
    assert method == "docx"
    assert records[0]["page_number"] is None
    assert records[0]["extraction_method"] == "docx"
    assert records[0]["text"] == "Before table\n\nLeft | Right\n\nAfter table"


def test_real_pdf_native_text_extraction(tmp_path: Path):
    import pymupdf

    from app.ingestion.extractors.pdf import extract_pdf

    source = tmp_path / "native.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "This is a native text PDF page with enough characters.")
    document.save(source)
    document.close()

    records, method = extract_pdf(source)
    assert method == "native"
    assert len(records) == 1
    assert records[0]["page_number"] == 1
    assert records[0]["extraction_method"] == "native"
    assert "native text PDF" in records[0]["text"]


def test_real_pdf_ocr_fallback_path(tmp_path: Path, monkeypatch):
    import fitz
    import pytesseract

    from app.ingestion.extractors.pdf import extract_pdf

    source = tmp_path / "scanned.pdf"
    document = fitz.open()
    document.new_page()
    document.save(source)
    document.close()

    monkeypatch.setattr(pytesseract, "image_to_string", lambda image, lang: "Recognized scanned text")
    records, method = extract_pdf(source)
    assert method == "ocr"
    assert len(records) == 1
    assert records[0]["extraction_method"] == "ocr"
    assert records[0]["text"] == "Recognized scanned text"
