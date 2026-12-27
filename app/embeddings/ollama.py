#!/usr/bin/env python3
"""Local Ollama embedding provider with a resumable, content-addressed cache.

By default, only chunks absent from the Gemini document-embedding cache are
embedded. Nomic document/query prefixes are applied consistently for retrieval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_INPUT = Path("data/processed/chunks.jsonl")
DEFAULT_OUTPUT = Path("data/processed_migrated/nomic_embedded_chunks.jsonl")
DEFAULT_CACHE = Path("data/processed_migrated/nomic_embedding_cache.jsonl")
DEFAULT_EXCLUDE_CACHE = Path("data/processed_migrated/embedding_cache.jsonl")
MODEL = "nomic-embed-text"
DIMENSIONS = 768
TASK_TYPE = "search_document"
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
DEFAULT_URL = "http://localhost:11434/api/embed"
BATCH_SIZE = 32
TIMEOUT_SECONDS = 180
REQUIRED_FIELDS = ("chunk_id", "source_file", "page_number", "text")


def eprint(message: str) -> None:
    print(message, file=sys.stderr)


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def content_key(text: str, model: str, dimensions: int, task_type: str) -> str:
    payload = json.dumps(
        {"model": model, "dimensions": dimensions, "task_type": task_type, "text": text},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def gemini_content_key(text: str) -> str:
    # Must match app.embeddings.gemini.cache_key exactly to identify completed chunks.
    return content_key(text, "models/gemini-embedding-001", 768, "RETRIEVAL_DOCUMENT")


def validate_vector(values: Any, dimensions: int, context: str) -> list[float]:
    if not isinstance(values, list) or len(values) != dimensions:
        actual = len(values) if isinstance(values, list) else "non-list"
        raise RuntimeError(f"{context}: expected {dimensions} dimensions, got {actual}.")
    if not all(is_number(value) for value in values):
        raise RuntimeError(f"{context}: embedding contains non-numeric or non-finite values.")
    return [float(value) for value in values]


def load_chunks(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input chunks file not found: {path}")
    chunks: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Input line {line_no}: invalid JSON.") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Input line {line_no}: expected an object.")
            missing = [field for field in REQUIRED_FIELDS if field not in row]
            if missing:
                raise ValueError(f"Input line {line_no}: missing {', '.join(missing)}.")
            if not isinstance(row["chunk_id"], str) or not row["chunk_id"].strip():
                raise ValueError(f"Input line {line_no}: invalid chunk_id.")
            if row["chunk_id"] in seen:
                raise ValueError(f"Duplicate chunk_id: {row['chunk_id']}")
            if not isinstance(row["text"], str) or not row["text"].strip():
                raise ValueError(f"Input line {line_no}: empty text.")
            seen.add(row["chunk_id"])
            chunks.append(row)
    if not chunks:
        raise ValueError(f"No chunks found in {path}.")
    return chunks


def load_gemini_excluded_keys(path: Path) -> set[str]:
    """Load completed Gemini cache keys; fail closed if the cache is unavailable."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Gemini exclusion cache not found: {path}. Refusing to embed the full corpus."
        )
    keys: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                isinstance(row, dict)
                and row.get("model") == "models/gemini-embedding-001"
                and row.get("dimensions") == 768
                and row.get("task_type") == "RETRIEVAL_DOCUMENT"
                and isinstance(row.get("key"), str)
            ):
                keys.add(row["key"])
    if not keys:
        raise ValueError(f"No valid Gemini cache entries found in {path}.")
    return keys


def load_local_cache(path: Path, model: str, dimensions: int) -> dict[str, list[float]]:
    cache: dict[str, list[float]] = {}
    if not path.is_file():
        return cache
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key, values = row.get("key"), row.get("values")
                if (
                    row.get("model") == model
                    and row.get("dimensions") == dimensions
                    and row.get("task_type") == TASK_TYPE
                    and isinstance(key, str)
                ):
                    cache[key] = validate_vector(values, dimensions, f"Cache entry {key[:12]}")
            except (json.JSONDecodeError, AttributeError, RuntimeError):
                continue
    return cache


def write_cache(path: Path, cache: dict[str, list[float]], model: str, dimensions: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {"key": key, "model": model, "dimensions": dimensions, "task_type": TASK_TYPE, "values": values},
            ensure_ascii=False,
        )
        for key, values in sorted(cache.items())
    ]
    atomic_write(path, "".join(line + "\n" for line in lines))


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def embed_batch(
    chunks: list[dict[str, Any]],
    model: str = MODEL,
    dimensions: int = DIMENSIONS,
    url: str = DEFAULT_URL,
    timeout: int = TIMEOUT_SECONDS,
) -> list[list[float]]:
    if not chunks:
        return []
    payload = {
        "model": model,
        "input": [DOCUMENT_PREFIX + chunk["text"] for chunk in chunks],
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {url}. Confirm Ollama is running: {exc.reason}"
        ) from exc
    except TimeoutError as exc:
        raise RuntimeError("Ollama embedding request timed out.") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Ollama returned malformed JSON.") from exc

    embeddings = result.get("embeddings") if isinstance(result, dict) else None
    if not isinstance(embeddings, list) or len(embeddings) != len(chunks):
        raise RuntimeError("Ollama response embedding count does not match batch size.")
    return [
        validate_vector(vector, dimensions, f"Chunk {chunk['chunk_id']}")
        for chunk, vector in zip(chunks, embeddings)
    ]


def embed_query(query_text: str, model: str = MODEL, dimensions: int = DIMENSIONS, url: str = DEFAULT_URL) -> list[float]:
    """Embed a search query in the same Nomic space using its query prefix."""
    if not isinstance(query_text, str) or not query_text.strip():
        raise ValueError("Query text must be a non-empty string.")
    payload = {"model": model, "input": [QUERY_PREFIX + query_text]}
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach Ollama at {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError("Ollama query embedding request timed out.") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Ollama returned malformed JSON.") from exc
    embeddings = result.get("embeddings") if isinstance(result, dict) else None
    if not isinstance(embeddings, list) or len(embeddings) != 1:
        raise RuntimeError("Ollama query response must contain exactly one embedding.")
    return validate_vector(embeddings[0], dimensions, "Query embedding")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Embed chunks missing from the Gemini cache using Ollama.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--exclude-gemini-cache", default=str(DEFAULT_EXCLUDE_CACHE))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--dimensions", type=int, default=DIMENSIONS)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.batch_size < 1 or args.dimensions < 1:
        eprint("Batch size and dimensions must be positive.")
        return 1
    try:
        chunks = load_chunks(Path(args.input))
        gemini_keys = load_gemini_excluded_keys(Path(args.exclude_gemini_cache))
        pending = [row for row in chunks if gemini_content_key(row["text"]) not in gemini_keys]
        if not pending:
            print("No chunks are missing from the Gemini cache.")
            return 0
        cache = load_local_cache(Path(args.cache), args.model, args.dimensions)
        keys = [content_key(row["text"], args.model, args.dimensions, TASK_TYPE) for row in pending]
        missing = [(row, key) for row, key in zip(pending, keys) if key not in cache]
        print(f"Source chunks: {len(chunks)}")
        print(f"Already embedded with Gemini: {len(chunks) - len(pending)}")
        print(f"Chunks assigned to local embedding: {len(pending)}")
        print(f"Local cache hits: {len(pending) - len(missing)}")

        for start in range(0, len(missing), args.batch_size):
            batch = missing[start : start + args.batch_size]
            vectors = embed_batch([row for row, _ in batch], args.model, args.dimensions, args.url)
            for (_, key), vector in zip(batch, vectors):
                cache[key] = vector
            write_cache(Path(args.cache), cache, args.model, args.dimensions)
            print(f"Local cache saved: {len(cache)} vectors")

        records = []
        for row, key in zip(pending, keys):
            records.append({
                **row,
                "embedding_model": args.model,
                "embedding_dimensions": args.dimensions,
                "embedding_task_type": TASK_TYPE,
                "embedding_prefix": DOCUMENT_PREFIX,
                "embedding": cache[key],
            })
        output = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
        atomic_write(Path(args.output), output)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        eprint(f"Local embedding failed: {exc}")
        return 1

    print("\nLocal embedding completed.")
    print(f"Chunks embedded locally: {len(records)}")
    print(f"Model: {args.model} | Dimensions: {args.dimensions}")
    print(f"Output: {Path(args.output).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
