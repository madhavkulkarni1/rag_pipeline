"""UTF-8 plain-text, Markdown, and text-like document extraction."""
from __future__ import annotations

from pathlib import Path


def extract_text(path: str | Path, fmt: str) -> list[dict]:
    if fmt not in {"txt", "md", "markdown"}:
        raise ValueError(f"Unsupported text format: {fmt}")
    text = Path(path).read_text(encoding="utf-8").lstrip("\\ufeff").strip()
    return [{
        "page_number": None,
        "extraction_method": fmt,
        "text": text,
    }]
