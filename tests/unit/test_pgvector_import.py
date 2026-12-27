from __future__ import annotations

import pytest

from app.db.models import GEMINI_MODEL, NOMIC_MODEL
from app.ingestion.load_to_postgres import build_chunk_rows, build_embedding_rows


def test_chunk_rows_assign_stable_page_local_indexes():
    chunks = [
        {"chunk_id": "a1", "document_id": "doc_a", "source_file": "a.pdf",
         "page_number": 1, "text": "one", "relative_path": "a.pdf",
         "format": "pdf", "extraction_method": "native"},
        {"chunk_id": "a2", "document_id": "doc_a", "source_file": "a.pdf",
         "page_number": 1, "text": "two", "relative_path": "a.pdf",
         "format": "pdf", "extraction_method": "native"},
        {"chunk_id": "a3", "document_id": "doc_a", "source_file": "a.pdf",
         "page_number": 2, "text": "three", "relative_path": "a.pdf",
         "format": "pdf", "extraction_method": "native"},
    ]
    rows = build_chunk_rows(chunks)
    assert [row["chunk_index"] for row in rows] == [1, 2, 1]


@pytest.mark.parametrize("model,task", [
    (GEMINI_MODEL, "RETRIEVAL_DOCUMENT"),
    (NOMIC_MODEL, "search_document"),
])
def test_embedding_rows_validate_model_and_task(model, task):
    record = {
        "chunk_id": "c1",
        "embedding_model": model,
        "embedding_dimensions": 768,
        "embedding": [0.1] * 768,
    }
    rows = build_embedding_rows([record], model)
    assert rows[0]["task_type"] == task
    assert len(rows[0]["embedding"]) == 768


def test_embedding_rows_reject_model_mismatch():
    with pytest.raises(ValueError, match="expected model"):
        build_embedding_rows(
            [{"chunk_id": "c1", "embedding_model": NOMIC_MODEL}],
            GEMINI_MODEL,
        )
