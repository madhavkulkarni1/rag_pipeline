"""Hybrid retrieval endpoint backed by PostgreSQL and pgvector."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.session import get_db_session
from app.retrieval.service import retrieve_hybrid

router = APIRouter(tags=["retrieval"])


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    include_gemini: bool = True
    include_nomic: bool = True


@router.post("/search", summary="Hybrid semantic and lexical retrieval")
def search_documents(
    request: SearchRequest,
    session: Session = Depends(get_db_session),
) -> dict[str, Any]:
    try:
        results = retrieve_hybrid(
            session,
            request.query,
            top_k=request.top_k,
            include_gemini=request.include_gemini,
            include_nomic=request.include_nomic,
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="Database retrieval failed.") from exc

    return {
        "query": request.query,
        "count": len(results),
        "results": [
            {
                "chunk_id": item["chunk"]["chunk_id"],
                "source_file": item["chunk"]["source_file"],
                "page_number": item["chunk"]["page_number"],
                "text": item["chunk"]["text"],
                "rrf_score": item["score"],
                "ranks": item["ranks"],
                "source_scores": item["source_scores"],
            }
            for item in results
        ],
    }
