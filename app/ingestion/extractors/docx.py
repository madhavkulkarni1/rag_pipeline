"""DOCX extraction preserving paragraph/table body order."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def extract_docx(path: str | Path) -> list[dict[str, Any]]:
    from docx import Document
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = Document(str(path))
    blocks: list[str] = []
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            text = Paragraph(child, document).text.strip()
            if text:
                blocks.append(text)
        elif child.tag == qn("w:tbl"):
            table = Table(child, document)
            rows: list[str] = []
            for row in table.rows:
                cells: list[str] = []
                seen_cells: set[Any] = set()
                for cell in row.cells:
                    if cell._tc in seen_cells:
                        continue
                    seen_cells.add(cell._tc)
                    cells.append(" ".join(cell.text.split()))
                row_text = " | ".join(cells).strip()
                if row_text:
                    rows.append(row_text)
            if rows:
                blocks.append("\\n".join(rows))

    return [{
        "page_number": None,
        "extraction_method": "docx",
        "text": "\\n\\n".join(blocks),
    }]
