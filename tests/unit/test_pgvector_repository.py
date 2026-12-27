from __future__ import annotations

import pytest

from app.db.models import (
    ChunkEmbedding,
    EMBEDDING_DIMENSIONS,
    GEMINI_MODEL,
    NOMIC_MODEL,
)
from app.db.repository import validate_embedding


def test_embedding_column_has_expected_dimensions():
    column = ChunkEmbedding.__table__.c.embedding
    assert column.type.dim == EMBEDDING_DIMENSIONS


def test_embedding_primary_key_is_chunk_and_model():
    primary_key = [column.name for column in ChunkEmbedding.__table__.primary_key.columns]
    assert primary_key == ["chunk_id", "embedding_model"]


def test_model_specific_partial_vector_indexes_exist():
    indexes = {index.name: str(index.dialect_options["postgresql"].get("where")) for index in ChunkEmbedding.__table__.indexes}
    assert "models/gemini-embedding-001" in indexes["ix_chunk_embeddings_gemini_cosine"]
    assert "nomic-embed-text" in indexes["ix_chunk_embeddings_nomic_cosine"]


@pytest.mark.parametrize("model", [GEMINI_MODEL, NOMIC_MODEL])
def test_valid_embedding_is_accepted(model):
    validate_embedding(model, [0.1] * EMBEDDING_DIMENSIONS)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        validate_embedding("another-model", [0.1] * EMBEDDING_DIMENSIONS)


def test_wrong_dimension_is_rejected():
    with pytest.raises(ValueError, match="768-dimensional"):
        validate_embedding(GEMINI_MODEL, [0.1])


def test_non_finite_embedding_is_rejected():
    vector = [0.1] * EMBEDDING_DIMENSIONS
    vector[5] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_embedding(NOMIC_MODEL, vector)
