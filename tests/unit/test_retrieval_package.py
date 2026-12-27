from __future__ import annotations

import pytest

from app.retrieval.bm25 import build_lexical_index, lexical_search, tokenize
from app.retrieval.fusion import rrf_fuse_rankings
from app.retrieval.semantic import cosine_similarity, rank_chunks


def chunk(chunk_id: str, text: str = "policy access control") -> dict:
    return {"chunk_id": chunk_id, "text": text}


def test_tokenizer_and_bm25_are_deterministic():
    assert tokenize("The policy and access control") == ["policy", "access", "control"]
    chunks = [chunk("b", "access policy"), chunk("a", "access control policy")]
    index = build_lexical_index(chunks)
    first = lexical_search("access policy", index)
    second = lexical_search("access policy", index)
    assert [row["chunk"]["chunk_id"] for row in first] == [
        row["chunk"]["chunk_id"] for row in second
    ]


def test_bm25_parameter_validation():
    with pytest.raises(ValueError):
        build_lexical_index([chunk("a")], k1=0)
    with pytest.raises(ValueError):
        build_lexical_index([chunk("a")], b=1.1)


def test_cosine_similarity_and_rank_tie_break():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    rows = [
        {"chunk_id": "b", "embedding": [1.0, 0.0]},
        {"chunk_id": "a", "embedding": [1.0, 0.0]},
    ]
    ranked = rank_chunks([1.0, 0.0], rows, 2)
    assert [row["chunk"]["chunk_id"] for row in ranked] == ["a", "b"]


def test_rrf_fuses_gemini_nomic_and_bm25_by_rank_only():
    a, b, c = chunk("a"), chunk("b"), chunk("c")
    rankings = {
        "gemini": [{"chunk": a, "score": 0.99}, {"chunk": b, "score": 0.2}],
        "nomic": [{"chunk": b, "score": 0.7}, {"chunk": c, "score": 0.1}],
        "bm25": [{"chunk": b, "score": 1000.0}, {"chunk": a, "score": 0.01}],
    }
    fused = rrf_fuse_rankings(rankings, rrf_k=60)
    assert [row["chunk"]["chunk_id"] for row in fused] == ["b", "a", "c"]
    assert fused[0]["ranks"] == {"gemini": 2, "nomic": 1, "bm25": 1}


def test_rrf_rejects_duplicate_ids_within_one_source():
    a = chunk("a")
    with pytest.raises(ValueError, match="Duplicate"):
        rrf_fuse_rankings({"bm25": [{"chunk": a, "score": 1}, {"chunk": a, "score": 0}]})


def test_rrf_rejects_zero_weights():
    with pytest.raises(ValueError, match="positive"):
        rrf_fuse_rankings({"bm25": [{"chunk": chunk("a"), "score": 1}]}, weights={"bm25": 0})
