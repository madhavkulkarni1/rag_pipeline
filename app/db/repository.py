"""Small pgvector repository primitives with strict embedding-model isolation."""

from __future__ import annotations

import math
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import (
    Chunk,
    ChunkEmbedding,
    EMBEDDING_DIMENSIONS,
    GEMINI_MODEL,
    NOMIC_MODEL,
    SUPPORTED_EMBEDDING_MODELS,
)


def validate_embedding(model: str, vector: list[float]) -> None:
    if model not in SUPPORTED_EMBEDDING_MODELS:
        raise ValueError(f"Unsupported embedding model: {model}")
    if not isinstance(vector, list) or len(vector) != EMBEDDING_DIMENSIONS:
        raise ValueError(f"Expected a {EMBEDDING_DIMENSIONS}-dimensional embedding.")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in vector
    ):
        raise ValueError("Embedding values must be finite numbers.")


def upsert_embedding(
    session: Session,
    *,
    chunk_id: str,
    model: str,
    task_type: str,
    vector: list[float],
) -> None:
    """Insert or replace one model-specific vector for an existing chunk."""
    validate_embedding(model, vector)
    if not task_type or not task_type.strip():
        raise ValueError("task_type must be non-empty.")

    row = session.get(ChunkEmbedding, (chunk_id, model))
    if row is None:
        session.add(
            ChunkEmbedding(
                chunk_id=chunk_id,
                embedding_model=model,
                embedding_dimensions=EMBEDDING_DIMENSIONS,
                task_type=task_type,
                embedding=[float(value) for value in vector],
            )
        )
    else:
        row.embedding_dimensions = EMBEDDING_DIMENSIONS
        row.task_type = task_type
        row.embedding = [float(value) for value in vector]


def similarity_search(
    session: Session,
    *,
    model: str,
    query_vector: list[float],
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Cosine-ranked chunks from exactly one embedding space."""
    validate_embedding(model, query_vector)
    if limit < 1:
        raise ValueError("limit must be positive.")

    distance = ChunkEmbedding.embedding.cosine_distance(query_vector)
    statement = (
        select(Chunk, ChunkEmbedding, distance.label("cosine_distance"))
        .join(ChunkEmbedding, Chunk.chunk_id == ChunkEmbedding.chunk_id)
        .where(ChunkEmbedding.embedding_model == model)
        .order_by(distance.asc(), Chunk.chunk_id.asc())
        .limit(limit)
    )
    rows = session.execute(statement).all()
    return [
        {
            "chunk": chunk,
            "embedding_model": embedding.embedding_model,
            "task_type": embedding.task_type,
            "cosine_distance": float(distance_value),
            "similarity": 1.0 - float(distance_value),
        }
        for chunk, embedding, distance_value in rows
    ]


def supported_models() -> tuple[str, str]:
    return GEMINI_MODEL, NOMIC_MODEL
