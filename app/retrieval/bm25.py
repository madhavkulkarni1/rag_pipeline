"""BM25 lexical retrieval; parameters and tokenization preserve the legacy baseline."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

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
    return [
        token for token in TOKEN_PATTERN.findall(text.lower())
        if token not in STOPWORDS and len(token) > 1
    ]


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
    """Return BM25-ranked chunks with deterministic chunk-ID tie-breaking."""
    query_tokens = tokenize(query_text)
    if not query_tokens:
        ranked = [{"score": 0.0, "chunk": chunk} for chunk in index["chunks"]]
        ranked.sort(key=lambda item: str(item["chunk"]["chunk_id"]))
        return ranked[:top_k] if top_k is not None else ranked

    k1, b = index["k1"], index["b"]
    n, avgdl, df = index["doc_count"], index["avg_doc_length"], index["df"]
    scored: list[dict[str, Any]] = []
    for tokens, doc_length, chunk in zip(
        index["doc_tokens"], index["doc_lengths"], index["chunks"]
    ):
        tf = Counter(tokens)
        score = 0.0
        for term in query_tokens:
            term_freq = tf.get(term, 0)
            if not term_freq:
                continue
            term_df = df.get(term, 0)
            idf = math.log(1.0 + (n - term_df + 0.5) / (term_df + 0.5))
            norm = 1.0 - b + b * doc_length / avgdl if avgdl else 1.0
            score += idf * (term_freq * (k1 + 1.0)) / (term_freq + k1 * norm)
        scored.append({"score": score, "chunk": chunk})
    scored.sort(key=lambda item: (-item["score"], str(item["chunk"]["chunk_id"])))
    return scored[:top_k] if top_k is not None else scored
