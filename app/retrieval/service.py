"""Hybrid retrieval orchestration over pgvector and the preserved BM25 ranker."""

from __future__ import annotations

import os
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Chunk, GEMINI_MODEL, NOMIC_MODEL
from app.db.repository import similarity_search
from app.embeddings import gemini, ollama
from app.retrieval.bm25 import build_lexical_index, lexical_search
from app.retrieval.fusion import rrf_fuse_rankings


def retrieve_hybrid(
    session: Session,
    query_text: str,
    *,
    top_k: int = 5,
    rrf_k: int = 60,
    gemini_weight: float = 1.0,
    nomic_weight: float = 1.0,
    lexical_weight: float = 1.0,
    include_gemini: bool = True,
    include_nomic: bool = True,
) -> list[dict[str, Any]]:
    """Retrieve across Gemini, Nomic, and BM25; fuse ranks, never raw scores."""
    if not isinstance(query_text, str) or not query_text.strip():
        raise ValueError("Query text must be non-empty.")
    if top_k < 1:
        raise ValueError("top_k must be positive.")

    chunks = list(session.scalars(select(Chunk)).all())
    if not chunks:
        return []

    lexical_chunks = [
        {
            "chunk_id": row.chunk_id,
            "text": row.text,
            "source_file": row.source_file,
            "page_number": row.page_number,
        }
        for row in chunks
    ]
    lexical_ranked = lexical_search(
        query_text, build_lexical_index(lexical_chunks)
    )

    rankings: dict[str, list[dict[str, Any]]] = {"bm25": lexical_ranked}
    weights = {"bm25": lexical_weight}

    if include_gemini:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required when include_gemini=True.")
        gemini_query = gemini.embed_query(query_text, api_key)
        gemini_rows = similarity_search(
            session, model=GEMINI_MODEL, query_vector=gemini_query, limit=len(chunks)
        )
        rankings["gemini"] = [
            {
                "score": row["similarity"],
                "chunk": {
                    "chunk_id": row["chunk"].chunk_id,
                    "text": row["chunk"].text,
                    "source_file": row["chunk"].source_file,
                    "page_number": row["chunk"].page_number,
                },
            }
            for row in gemini_rows
        ]
        weights["gemini"] = gemini_weight

    if include_nomic:
        nomic_query = ollama.embed_query(query_text)
        nomic_rows = similarity_search(
            session, model=NOMIC_MODEL, query_vector=nomic_query, limit=len(chunks)
        )
        rankings["nomic"] = [
            {
                "score": row["similarity"],
                "chunk": {
                    "chunk_id": row["chunk"].chunk_id,
                    "text": row["chunk"].text,
                    "source_file": row["chunk"].source_file,
                    "page_number": row["chunk"].page_number,
                },
            }
            for row in nomic_rows
        ]
        weights["nomic"] = nomic_weight

    fused = rrf_fuse_rankings(rankings, rrf_k=rrf_k, weights=weights)
    return fused[:top_k]
