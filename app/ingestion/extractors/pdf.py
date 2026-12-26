"""PDF text extraction with native-text preference and OCR fallback."""
from __future__ import annotations

from typing import Any


def extract_page(
    page: Any,
    *,
    min_native_chars: int = 40,
    dpi: int = 300,
    language: str = "eng",
    tesseract_cmd: str | None = None,
) -> tuple[str, str]:
    """Return stripped page text and its extraction method (native or ocr)."""
    if min_native_chars < 0:
        raise ValueError("min_native_chars cannot be negative.")
    if dpi < 1:
        raise ValueError("dpi must be positive.")

    text = page.get_text("text").strip()
    if len(text) >= min_native_chars:
        return text, "native"

    import pytesseract
    from PIL import Image

    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    pixmap = page.get_pixmap(dpi=dpi, alpha=False)
    image = Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)
    text = pytesseract.image_to_string(image, lang=language).strip()
    return text, "ocr"


def extract_pdf(path, *, min_native_chars: int = 40, dpi: int = 300,
                language: str = "eng", tesseract_cmd: str | None = None):
    """Extract one record per PDF page; caller owns the source path."""
    import pymupdf

    records = []
    methods = set()
    with pymupdf.open(path) as document:
        for index, page in enumerate(document):
            text, method = extract_page(
                page, min_native_chars=min_native_chars, dpi=dpi,
                language=language, tesseract_cmd=tesseract_cmd,
            )
            methods.add(method)
            records.append({
                "page_number": index + 1,
                "extraction_method": method,
                "text": text,
            })
    return records, ",".join(sorted(methods))
