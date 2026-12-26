#!/usr/bin/env python3
"""Interactive semantic search over precomputed Gemini document embeddings.

Loads document chunks and embeddings from embedded_chunks.jsonl, embeds a user
query with Gemini (RETRIEVAL_QUERY), ranks chunks by cosine similarity, and
shows the top matches with source/page citations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

EMBEDDED_CHUNKS_PATH = Path("embedded_chunks.jsonl")
MODEL = "models/gemini-embedding-001"
ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/"
    "models/gemini-embedding-001:embedContent"
)
TASK_TYPE = "RETRIEVAL_QUERY"
EXPECTED_DIMENSIONS = 768
DEFAULT_TOP_K = 5
REQUEST_TIMEOUT_SECONDS = 60

REQUIRED_FIELDS = (
    "chunk_id",
    "source_file",
    "page_number",
    "text",
    "embedding",
    "embedding_dimensions",
)


def eprint(message: str) -> None:
    print(message, file=sys.stderr)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Semantic search over embedded_chunks.jsonl using Gemini query embeddings."
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of results to return (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--data",
        default=str(EMBEDDED_CHUNKS_PATH),
        help="Path to embedded chunks JSONL file (default: embedded_chunks.jsonl).",
    )
    return parser.parse_args()


def load_api_key() -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Set it in your environment before running semantic search."
        )
    return api_key


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def validate_record(obj: Any, line_number: int) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError(f"Line {line_number}: record must be a JSON object.")

    missing = [field for field in REQUIRED_FIELDS if field not in obj]
    if missing:
        raise ValueError(
            f"Line {line_number}: missing required field(s): {', '.join(missing)}."
        )

    chunk_id = obj["chunk_id"]
    source_file = obj["source_file"]
    page_number = obj["page_number"]
    text = obj["text"]
    embedding = obj["embedding"]
    embedding_dimensions = obj["embedding_dimensions"]

    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError(f"Line {line_number}: 'chunk_id' must be a non-empty string.")
    if not isinstance(source_file, str) or not source_file.strip():
        raise ValueError(f"Line {line_number}: 'source_file' must be a non-empty string.")
    if page_number is not None and (
        isinstance(page_number, bool) or not isinstance(page_number, int) or page_number < 1
    ):
        raise ValueError(f"Line {line_number}: 'page_number' must be a positive integer or null.")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Line {line_number}: 'text' must be a non-empty string.")
    if not isinstance(embedding_dimensions, int) or isinstance(embedding_dimensions, bool):
        raise ValueError(f"Line {line_number}: 'embedding_dimensions' must be an integer.")
    if embedding_dimensions != EXPECTED_DIMENSIONS:
        raise ValueError(
            f"Line {line_number}: expected embedding_dimensions={EXPECTED_DIMENSIONS}, "
            f"got {embedding_dimensions}."
        )
    if not isinstance(embedding, list):
        raise ValueError(f"Line {line_number}: 'embedding' must be a list of numbers.")
    if len(embedding) != EXPECTED_DIMENSIONS:
        raise ValueError(
            f"Line {line_number}: embedding length {len(embedding)} does not match "
            f"expected {EXPECTED_DIMENSIONS}."
        )
    if not all(is_number(value) for value in embedding):
        raise ValueError(f"Line {line_number}: embedding contains non-numeric or non-finite values.")

    # Normalize to floats for consistent math.
    obj["embedding"] = [float(value) for value in embedding]
    return obj


def load_embedded_chunks(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Embedded chunks file not found: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Embedded chunks path is not a file: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_number}: invalid JSON ({exc.msg}).") from exc
            records.append(validate_record(obj, line_number))

    if not records:
        raise ValueError(f"No valid chunk records found in {path}.")

    return records


def vector_norm(vector: list[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def cosine_similarity(query: list[float], document: list[float]) -> float:
    """Return cosine similarity as a ranking signal (not a calibrated probability)."""
    if len(query) != len(document):
        raise ValueError(
            f"Vector dimension mismatch: query has {len(query)} dims, document has {len(document)} dims."
        )

    dot_product = sum(q * d for q, d in zip(query, document))
    query_norm = vector_norm(query)
    document_norm = vector_norm(document)

    if query_norm == 0.0 or document_norm == 0.0:
        # Zero-length vectors have undefined direction; treat as no similarity.
        return 0.0

    similarity = dot_product / (query_norm * document_norm)
    # Guard against tiny floating-point drift outside [-1, 1].
    return max(-1.0, min(1.0, similarity))


def embed_query(query_text: str, api_key: str) -> list[float]:
    payload = {
        "model": MODEL,
        "content": {"parts": [{"text": query_text}]},
        "taskType": TASK_TYPE,
        "outputDimensionality": EXPECTED_DIMENSIONS,
    }

    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            raw_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        detail = ""
        try:
            detail = error.read().decode("utf-8", errors="replace").strip()
        except Exception:
            detail = ""
        message = f"Gemini API HTTP error {error.code}."
        if detail:
            # Include API error body for debugging, but it should not contain the key.
            message += f" Response: {detail}"
        raise RuntimeError(message) from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Network error while calling Gemini API: {error.reason}") from error
    except TimeoutError as error:
        raise RuntimeError("Gemini API request timed out.") from error

    try:
        result = json.loads(raw_body)
    except json.JSONDecodeError as error:
        raise RuntimeError("Gemini API returned malformed JSON.") from error

    embedding_obj = result.get("embedding")
    if not isinstance(embedding_obj, dict):
        raise RuntimeError("Gemini API response missing 'embedding' object.")
    values = embedding_obj.get("values")
    if not isinstance(values, list):
        raise RuntimeError("Gemini API response missing 'embedding.values' list.")
    if len(values) != EXPECTED_DIMENSIONS:
        raise RuntimeError(
            f"Query embedding dimension mismatch: expected {EXPECTED_DIMENSIONS}, got {len(values)}."
        )
    if not all(is_number(value) for value in values):
        raise RuntimeError("Query embedding contains non-numeric or non-finite values.")

    return [float(value) for value in values]


def rank_chunks(
    query_embedding: list[float],
    chunks: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for chunk in chunks:
        score = cosine_similarity(query_embedding, chunk["embedding"])
        scored.append({"score": score, "chunk": chunk})

    # Descending similarity; stable tie-breaker on chunk_id for deterministic output.
    scored.sort(key=lambda item: (-item["score"], str(item["chunk"].get("chunk_id", ""))))
    return scored[:top_k]


def format_result(rank: int, score: float, chunk: dict[str, Any]) -> str:
    source_file = chunk["source_file"]
    page_number = chunk["page_number"]
    chunk_id = chunk["chunk_id"]
    text = chunk["text"]
    return (
        f"Result {rank}\n"
        f"  Cosine similarity (ranking signal): {score:.6f}\n"
        f"  Source: {source_file}\n"
        f"  Page: {'N/A' if page_number is None else page_number}\n"
        f"  Chunk ID: {chunk_id}\n"
        f"  Text:\n{text}\n"
    )


def print_startup(data_path: Path, chunk_count: int, top_k: int) -> None:
    print("Semantic Search (Gemini embeddings)")
    print(f"Loaded {chunk_count} embedded chunks from {data_path}")
    print(f"Model: {MODEL} | Task: {TASK_TYPE} | Dimensions: {EXPECTED_DIMENSIONS}")
    print(f"Returning top {top_k} results per query.")
    print("Type a question to search. Type 'exit' or 'quit' to stop.")


def prompt_loop(chunks: list[dict[str, Any]], api_key: str, top_k: int) -> int:
    while True:
        try:
            query = input("\nQuery> ").strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print("\nExiting.")
            return 0

        if not query:
            print("Please enter a non-empty question, or type 'exit' to quit.")
            continue

        if query.lower() in {"exit", "quit"}:
            print("Goodbye.")
            return 0

        try:
            query_embedding = embed_query(query, api_key)
        except RuntimeError as error:
            eprint(f"Query embedding failed: {error}")
            continue

        try:
            results = rank_chunks(query_embedding, chunks, top_k)
        except ValueError as error:
            eprint(f"Ranking failed due to invalid data: {error}")
            continue

        if not results:
            print("No results found.")
            continue

        print(f"\nTop {len(results)} relevant chunks (cosine similarity is a ranking signal):")
        print("-" * 72)
        for index, item in enumerate(results, start=1):
            print(format_result(index, item["score"], item["chunk"]))
            if index < len(results):
                print("-" * 72)


def main() -> int:
    args = parse_args()
    top_k = args.top_k
    if top_k < 1:
        eprint("--top-k must be a positive integer.")
        return 2

    data_path = Path(args.data)

    try:
        api_key = load_api_key()
    except RuntimeError as error:
        eprint(str(error))
        return 1

    try:
        chunks = load_embedded_chunks(data_path)
    except (FileNotFoundError, ValueError, OSError) as error:
        eprint(f"Failed to load embedded chunks: {error}")
        return 1

    print_startup(data_path, len(chunks), top_k)
    return prompt_loop(chunks, api_key, top_k)


if __name__ == "__main__":
    raise SystemExit(main())
