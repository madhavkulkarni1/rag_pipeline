#!/usr/bin/env python3
"""Hybrid semantic + lexical retrieval with Reciprocal Rank Fusion (RRF).

Separate experiment built on top of semantic_search.py: semantic rankings come
from the existing Gemini query embeddings and cosine similarity, lexical
rankings come from an in-memory BM25 index over the stored chunk text, and the
two ranked lists are fused by RRF (ranks only, not raw scores).

Fused RRF scores and cosine similarity are ranking signals, not confidence
scores or calibrated probabilities. Relevance judgements remain manual labels
from retrieval_eval.json and are never inferred from scores.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import semantic_search

DEFAULT_TOP_K = 5
DEFAULT_RRF_K = 60
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    """
    a an and are as at be by can do does for from has have how in into is it its
    may must of on or our should that the their them there these this to was were
    what when where which who whom why will with would you your
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer; preserves original chunk text."""
    return [token for token in TOKEN_PATTERN.findall(text.lower()) if token not in STOPWORDS and len(token) > 1]


def build_lexical_index(
    chunks: list[dict[str, Any]],
    k1: float = DEFAULT_BM25_K1,
    b: float = DEFAULT_BM25_B,
) -> dict[str, Any]:
    if k1 <= 0:
        raise ValueError("BM25 k1 must be positive.")
    if not 0.0 <= b <= 1.0:
        raise ValueError("BM25 b must be between 0 and 1.")

    doc_tokens = [tokenize(str(chunk["text"])) for chunk in chunks]
    doc_lengths = [len(tokens) for tokens in doc_tokens]
    doc_count = len(doc_tokens)
    avg_doc_length = sum(doc_lengths) / doc_count if doc_count else 0.0
    df: Counter[str] = Counter()
    for tokens in doc_tokens:
        df.update(set(tokens))

    return {
        "chunks": chunks,
        "doc_tokens": doc_tokens,
        "doc_lengths": doc_lengths,
        "doc_count": doc_count,
        "avg_doc_length": avg_doc_length,
        "df": df,
        "k1": k1,
        "b": b,
    }


def lexical_search(
    query_text: str,
    index: dict[str, Any],
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Return BM25-ranked chunks (descending score, deterministic chunk_id tie-break)."""
    query_tokens = tokenize(query_text)
    if not query_tokens:
        # No usable query terms: emit a deterministic neutral lexical ranking.
        return [{"score": 0.0, "chunk": chunk} for chunk in index["chunks"]]

    k1 = index["k1"]
    b = index["b"]
    n = index["doc_count"]
    avgdl = index["avg_doc_length"]
    df = index["df"]

    scored: list[dict[str, Any]] = []
    for tokens, doc_length, chunk in zip(
        index["doc_tokens"], index["doc_lengths"], index["chunks"]
    ):
        tf = Counter(tokens)
        score = 0.0
        for term in query_tokens:
            term_freq = tf.get(term, 0)
            if term_freq == 0:
                continue
            term_df = df.get(term, 0)
            idf = math.log(1.0 + (n - term_df + 0.5) / (term_df + 0.5))
            denominator = term_freq + k1 * (1.0 - b + b * doc_length / avgdl if avgdl else 1.0)
            score += idf * (term_freq * (k1 + 1.0)) / denominator
        scored.append({"score": score, "chunk": chunk})

    scored.sort(key=lambda item: (-item["score"], str(item["chunk"]["chunk_id"])))
    return scored[:top_k] if top_k is not None else scored


def rrf_fuse(
    semantic_ranked: list[dict[str, Any]],
    lexical_ranked: list[dict[str, Any]],
    rrf_k: int = DEFAULT_RRF_K,
    semantic_weight: float = 1.0,
    lexical_weight: float = 1.0,
) -> list[dict[str, Any]]:
    """Fuse two full ranked lists by Reciprocal Rank Fusion.

    RRF(d) = semantic_weight / (rrf_k + rank_semantic(d))
           + lexical_weight  / (rrf_k + rank_lexical(d))

    Only ranks enter the formula; raw cosine similarities and BM25 scores are
    retained for display and diagnostics, never mixed on incomparable scales.
    """
    if rrf_k <= 0:
        raise ValueError("RRF k must be positive.")
    if semantic_weight < 0 or lexical_weight < 0:
        raise ValueError("RRF weights must be non-negative.")
    if semantic_weight == 0 and lexical_weight == 0:
        raise ValueError("At least one RRF weight must be positive.")

    semantic_ranks = {
        item["chunk"]["chunk_id"]: (rank, float(item["score"]))
        for rank, item in enumerate(semantic_ranked, start=1)
    }
    lexical_ranks = {
        item["chunk"]["chunk_id"]: (rank, float(item["score"]))
        for rank, item in enumerate(lexical_ranked, start=1)
    }
    chunks_by_id = {item["chunk"]["chunk_id"]: item["chunk"] for item in semantic_ranked}
    chunks_by_id.update({item["chunk"]["chunk_id"]: item["chunk"] for item in lexical_ranked})

    fused: list[dict[str, Any]] = []
    for chunk_id, chunk in chunks_by_id.items():
        sem_rank, sem_similarity = semantic_ranks.get(chunk_id, (None, None))
        lex_rank, lex_score = lexical_ranks.get(chunk_id, (None, None))
        score = 0.0
        if sem_rank is not None:
            score += semantic_weight / (rrf_k + sem_rank)
        if lex_rank is not None:
            score += lexical_weight / (rrf_k + lex_rank)
        fused.append(
            {
                "score": score,
                "chunk": chunk,
                "semantic_rank": sem_rank,
                "semantic_similarity": sem_similarity,
                "lexical_rank": lex_rank,
                "lexical_score": lex_score,
            }
        )

    fused.sort(key=lambda item: (-item["score"], str(item["chunk"]["chunk_id"])))
    return fused


def retrieve_hybrid(
    query_text: str,
    api_key: str,
    chunks: list[dict[str, Any]],
    top_k: int = DEFAULT_TOP_K,
    lexical_index: dict[str, Any] | None = None,
    rrf_k: int = DEFAULT_RRF_K,
    semantic_weight: float = 1.0,
    lexical_weight: float = 1.0,
) -> list[dict[str, Any]]:
    """Retrieve top_k chunks using fused semantic + BM25 rankings."""
    query_embedding = semantic_search.embed_query(query_text, api_key)
    semantic_ranked = semantic_search.rank_chunks(query_embedding, chunks, len(chunks))
    index = lexical_index if lexical_index is not None else build_lexical_index(chunks)
    lexical_ranked = lexical_search(query_text, index)
    fused = rrf_fuse(
        semantic_ranked,
        lexical_ranked,
        rrf_k=rrf_k,
        semantic_weight=semantic_weight,
        lexical_weight=lexical_weight,
    )
    return fused[:top_k]


def format_hybrid_result(rank: int, item: dict[str, Any]) -> str:
    chunk = item["chunk"]
    sem_rank = item["semantic_rank"]
    sem_sim = item["semantic_similarity"]
    lex_rank = item["lexical_rank"]
    lex_score = item["lexical_score"]
    return (
        f"Result {rank}\n"
        f"  RRF fusion score (ranking signal): {item['score']:.6f}\n"
        f"  Semantic rank: {sem_rank} | cosine similarity (ranking signal): "
        f"{'n/a' if sem_sim is None else f'{sem_sim:.6f}'}\n"
        f"  Lexical rank: {lex_rank} | BM25 score: "
        f"{'n/a' if lex_score is None else f'{lex_score:.6f}'}\n"
        f"  Source: {chunk['source_file']}\n"
        f"  Page: {chunk['page_number']}\n"
        f"  Chunk ID: {chunk['chunk_id']}\n"
        f"  Text:\n{chunk['text']}\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive hybrid (semantic + BM25, RRF) retrieval against embedded_chunks.jsonl."
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of results (default: 5).")
    parser.add_argument(
        "--data",
        default=str(semantic_search.EMBEDDED_CHUNKS_PATH),
        help="Path to embedded chunks JSONL.",
    )
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K, help="RRF constant (default: 60).")
    return parser.parse_args()


def prompt_loop(
    chunks: list[dict[str, Any]],
    api_key: str,
    index: dict[str, Any],
    top_k: int,
    rrf_k: int,
) -> int:
    while True:
        try:
            query = input("\nQuery> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not query:
            print("Please enter a non-empty question, or type 'exit' to quit.")
            continue
        if query.lower() in {"exit", "quit"}:
            print("Goodbye.")
            return 0

        try:
            query_embedding = semantic_search.embed_query(query, api_key)
            semantic_ranked = semantic_search.rank_chunks(query_embedding, chunks, len(chunks))
        except (RuntimeError, ValueError, OSError) as error:
            print(f"Retrieval error: {error}", file=sys.stderr)
            continue

        lexical_ranked = lexical_search(query, index)
        results = rrf_fuse(semantic_ranked, lexical_ranked, rrf_k=rrf_k)[:top_k]

        print(f"\nTop {len(results)} hybrid results (RRF of semantic + BM25; ranking signals only):")
        print("-" * 72)
        for rank, item in enumerate(results, start=1):
            print(format_hybrid_result(rank, item))
            if rank < len(results):
                print("-" * 72)


def main() -> int:
    args = parse_args()
    if args.top_k < 1:
        print("--top-k must be a positive integer.", file=sys.stderr)
        return 2

    try:
        chunks = semantic_search.load_embedded_chunks(Path(args.data))
        index = build_lexical_index(chunks)
    except (FileNotFoundError, ValueError, OSError, KeyError) as error:
        print(f"Failed to load embedded chunks: {error}", file=sys.stderr)
        return 1

    try:
        api_key = semantic_search.load_api_key()
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 1

    print("Hybrid Semantic Search (Gemini + BM25, RRF)")
    print(f"Loaded {len(chunks)} embedded chunks from {args.data}")
    print(
        f"Semantic: {semantic_search.MODEL} ({semantic_search.TASK_TYPE}, "
        f"{semantic_search.EXPECTED_DIMENSIONS} dims) | Lexical: BM25 "
        f"(k1={DEFAULT_BM25_K1}, b={DEFAULT_BM25_B}) | RRF k={args.rrf_k}"
    )
    print(f"Returning top {args.top_k} results per query.")
    print("Type a question to search. Type 'exit' or 'quit' to stop.")
    return prompt_loop(chunks, api_key, index, args.top_k, args.rrf_k)


if __name__ == "__main__":
    raise SystemExit(main())
