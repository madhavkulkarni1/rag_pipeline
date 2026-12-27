"""Rank-only Reciprocal Rank Fusion across independent retrieval systems."""

from __future__ import annotations

from typing import Any


def rrf_fuse_rankings(
    rankings: dict[str, list[dict[str, Any]]],
    *,
    rrf_k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Fuse ranked lists without comparing their raw scores.

    Each item must contain a chunk with chunk_id and a diagnostic score.
    Scores are retained for diagnostics only; only rank positions affect RRF.
    """
    if rrf_k <= 0:
        raise ValueError("RRF k must be positive.")
    active_weights = weights or {name: 1.0 for name in rankings}
    if set(active_weights) - set(rankings):
        raise ValueError("Weights contain a source that has no ranking.")
    if any(value < 0 for value in active_weights.values()):
        raise ValueError("RRF weights must be non-negative.")
    if not any(value > 0 for value in active_weights.values()):
        raise ValueError("At least one RRF weight must be positive.")

    fused_by_id: dict[str, dict[str, Any]] = {}
    for source, items in rankings.items():
        seen: set[str] = set()
        weight = active_weights.get(source, 1.0)
        for rank, item in enumerate(items, start=1):
            chunk = item["chunk"]
            chunk_id = chunk["chunk_id"]
            if chunk_id in seen:
                raise ValueError(f"Duplicate chunk_id '{chunk_id}' in ranking '{source}'.")
            seen.add(chunk_id)
            entry = fused_by_id.setdefault(
                chunk_id,
                {"score": 0.0, "chunk": chunk, "ranks": {}, "source_scores": {}},
            )
            entry["ranks"][source] = rank
            entry["source_scores"][source] = float(item["score"])
            entry["score"] += weight / (rrf_k + rank)

    result = list(fused_by_id.values())
    result.sort(key=lambda item: (-item["score"], str(item["chunk"]["chunk_id"])))
    return result
