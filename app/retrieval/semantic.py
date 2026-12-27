"""Cosine ranking helpers retained from the original semantic retriever."""

from __future__ import annotations

import math
from typing import Any


def vector_norm(vector: list[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def cosine_similarity(query: list[float], document: list[float]) -> float:
    if len(query) != len(document):
        raise ValueError(
            f"Vector dimension mismatch: query has {len(query)} dims, document has {len(document)} dims."
        )
    dot = sum(q * d for q, d in zip(query, document))
    query_norm, document_norm = vector_norm(query), vector_norm(document)
    if query_norm == 0.0 or document_norm == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (query_norm * document_norm)))


def rank_chunks(
    query_embedding: list[float],
    chunks: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    scored = [
        {"score": cosine_similarity(query_embedding, chunk["embedding"]), "chunk": chunk}
        for chunk in chunks
    ]
    scored.sort(key=lambda item: (-item["score"], str(item["chunk"].get("chunk_id", ""))))
    return scored[:top_k]
