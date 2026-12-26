"""Document format extractors."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from app.ingestion.extractors.docx import extract_docx
from app.ingestion.extractors.pdf import extract_pdf
from app.ingestion.extractors.text import extract_text


def file_format(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    return "markdown" if suffix == ".markdown" else suffix.lstrip(".")


def extract_document(path: str | Path) -> tuple[list[dict[str, Any]], str]:
    fmt = file_format(path)
    if fmt == "pdf":
        return extract_pdf(path)
    if fmt == "docx":
        return extract_docx(path), "docx"
    if fmt in {"txt", "md", "markdown"}:
        return extract_text(path, fmt), fmt
    raise ValueError(f"Unsupported file format for {path}")


__all__ = ["extract_document", "file_format"]
