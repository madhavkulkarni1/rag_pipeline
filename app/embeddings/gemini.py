#!/usr/bin/env python3
"""Gemini document-embedding provider and validated corpus pipeline.

Reads data/processed/chunks.jsonl (configurable), embeds chunk text with
models/gemini-embedding-001 (RETRIEVAL_DOCUMENT, 768 dimensions) in batches of
10, validates every vector, and atomically writes
data/processed/embedded_chunks.jsonl (configurable).

A content-addressed cache keyed by (text, model, dimensions, task type) avoids
re-embedding unchanged chunks on reruns. Successful batches are persisted to
that cache atomically after every batch. Requests are paced to at most 80
embedding inputs per rolling 60-second window, and HTTP 429 retryDelay values
are respected. API keys are read from GEMINI_API_KEY only when the CLI runs and are never printed or logged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable


DEFAULT_INPUT = Path("data/processed/chunks.jsonl")
DEFAULT_OUTPUT = Path("data/processed/embedded_chunks.jsonl")
DEFAULT_CACHE = Path("data/processed/embedding_cache.jsonl")

MODEL = "models/gemini-embedding-001"
DIMENSIONS = 768
TASK_TYPE = "RETRIEVAL_DOCUMENT"
QUERY_TASK_TYPE = "RETRIEVAL_QUERY"
BATCH_SIZE = 10
REQUEST_TIMEOUT_SECONDS = 90
MAX_ATTEMPTS = 3
MAX_BACKOFF_SECONDS = 30
MAX_INPUTS_PER_WINDOW = 80
WINDOW_SECONDS = 60.0
MAX_RATE_LIMIT_ATTEMPTS = 4
RETRY_DELAY_MARGIN_SECONDS = 1.0
MAX_RETRY_DELAY_SECONDS = 120.0
URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
    "models/gemini-embedding-001:batchEmbedContents"
)
REQUIRED_INPUT_FIELDS = ("chunk_id", "source_file", "page_number", "text")


def eprint(message: str) -> None:
    print(message, file=sys.stderr)


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def load_api_key() -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    return api_key


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed multi-document chunks with Gemini (no answer generation)."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Input chunks JSONL path.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output embedded chunks JSONL path.")
    parser.add_argument(
        "--cache",
        default=str(DEFAULT_CACHE),
        help="Content-addressed embedding cache JSONL path.",
    )
    parser.add_argument("--no-cache", action="store_true", help="Disable the embedding cache.")
    return parser.parse_args(argv)


def cache_key(text: str, model: str, dimensions: int) -> str:
    payload = json.dumps(
        {
            "model": model,
            "dimensions": dimensions,
            "task_type": TASK_TYPE,
            "text": text,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_input_chunk(record: Any, line_number: int) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError(f"Line {line_number}: chunk must be a JSON object.")
    missing = [field for field in REQUIRED_INPUT_FIELDS if field not in record]
    if missing:
        raise ValueError(f"Line {line_number}: missing required field(s): {', '.join(missing)}.")
    chunk_id = record["chunk_id"]
    source_file = record["source_file"]
    page_number = record["page_number"]
    text = record["text"]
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
    return record


def load_input_chunks(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Input chunks file not found: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Input chunks path is not a file: {path}")

    chunks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_number}: invalid JSON ({exc.msg}).") from exc
            chunk = validate_input_chunk(record, line_number)
            if chunk["chunk_id"] in seen_ids:
                raise ValueError(f"Duplicate chunk_id: {chunk['chunk_id']}")
            seen_ids.add(chunk["chunk_id"])
            chunks.append(chunk)

    if not chunks:
        raise ValueError(f"No chunks found in {path}.")
    return chunks


def load_cache(
    path: Path, model: str = MODEL, dimensions: int = DIMENSIONS
) -> dict[str, list[float]]:
    """Load only verified entries matching model/dimensions; ignore corrupt lines."""
    if not path.exists() or not path.is_file():
        return {}
    cache: dict[str, list[float]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                entry = json.loads(stripped)
                if not isinstance(entry, dict):
                    continue
                if entry.get("model") != model or entry.get("dimensions") != dimensions:
                    continue
                if entry.get("task_type") != TASK_TYPE:
                    continue
                key = entry.get("key")
                values = entry.get("values")
                if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
                    continue
                if not isinstance(values, list):
                    continue
                if len(values) != dimensions or not all(is_number(v) for v in values):
                    continue
                cache[key] = [float(v) for v in values]
            except (json.JSONDecodeError, ValueError, TypeError):
                continue
    return cache


def validate_vector(values: Any, dimensions: int, context: str) -> list[float]:
    if not isinstance(values, list):
        raise RuntimeError(f"{context}: embedding values is not a list.")
    if len(values) != dimensions:
        raise RuntimeError(
            f"{context}: expected {dimensions} dimensions, got {len(values)}."
        )
    if not all(semantic_search.is_number(value) for value in values):
        raise RuntimeError(f"{context}: embedding contains non-numeric or non-finite values.")
    return [float(value) for value in values]


def _seconds_from_delay(value: Any) -> float | None:
    """Convert a Gemini retryDelay value ('34s', '1500ms', '1m', or seconds) to seconds."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        seconds = float(value)
        return seconds if seconds > 0 and seconds != float("inf") else None
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(ms|s|m|h)?\s*", value, re.IGNORECASE)
    if not match:
        return None
    amount = float(match.group(1))
    unit = (match.group(2) or "s").lower()
    multiplier = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
    seconds = amount * multiplier
    return seconds if seconds > 0 and seconds != float("inf") else None


def parse_retry_delay(detail: str) -> float | None:
    """Extract the largest valid retryDelay from a Gemini error response body."""
    if not detail:
        return None
    candidates: list[Any] = []
    try:
        payload = json.loads(detail)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        if "retryDelay" in payload:
            candidates.append(payload["retryDelay"])
        error = payload.get("error")
        if isinstance(error, dict):
            if "retryDelay" in error:
                candidates.append(error["retryDelay"])
            details = error.get("details")
            if isinstance(details, list):
                for item in details:
                    if isinstance(item, dict) and "retryDelay" in item:
                        candidates.append(item["retryDelay"])
    for match in re.finditer(
        r'retryDelay["\']?\s*[:=]\s*["\']?([0-9]+(?:\.[0-9]+)?)\s*(ms|s|m|h)?',
        detail,
        re.IGNORECASE,
    ):
        candidates.append(match.group(1) + (match.group(2) or "s"))
    delays = [seconds for value in candidates if (seconds := _seconds_from_delay(value)) is not None]
    return max(delays) if delays else None


class RollingWindowLimiter:
    """Admit at most max_inputs embedding inputs in any rolling window."""

    def __init__(
        self,
        max_inputs: int = MAX_INPUTS_PER_WINDOW,
        window_seconds: float = WINDOW_SECONDS,
    ) -> None:
        if max_inputs < 1 or window_seconds <= 0:
            raise ValueError("Limiter max_inputs and window_seconds must be positive.")
        self.max_inputs = max_inputs
        self.window_seconds = window_seconds
        self._events: list[tuple[float, int]] = []

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        self._events = [(ts, count) for ts, count in self._events if ts > cutoff]

    def wait_for_capacity(self, input_count: int, now: float | None = None) -> None:
        if input_count > self.max_inputs:
            raise ValueError("Requested input count exceeds rolling window capacity.")
        while True:
            current = time.monotonic() if now is None else now
            self._prune(current)
            if sum(count for _, count in self._events) + input_count <= self.max_inputs:
                return
            wait_seconds = max(0.0, self._events[0][0] + self.window_seconds - current)
            if now is not None:
                return
            time.sleep(wait_seconds)

    def reserve(self, input_count: int, now: float | None = None) -> None:
        current = time.monotonic() if now is None else now
        self._prune(current)
        self._events.append((current, input_count))


def validate_cache_entries(
    cache: dict[str, list[float]],
    model: str = MODEL,
    dimensions: int = DIMENSIONS,
) -> None:
    for key, values in cache.items():
        if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError("Cache contains an invalid content-addressed key.")
        validate_vector(values, dimensions, f"Cache entry {key[:12]}")


def embed_batch(
    chunks: list[dict[str, Any]],
    api_key: str,
    model: str = MODEL,
    dimensions: int = DIMENSIONS,
    url: str = URL,
    max_attempts: int = MAX_ATTEMPTS,
    limiter: RollingWindowLimiter | None = None,
) -> list[list[float]]:
    """Embed one batch using Gemini batchEmbedContents with rate limiting and retries."""
    if not chunks:
        return []
    active_limiter = limiter if limiter is not None else RollingWindowLimiter()
    requests = [
        {
            "model": model,
            "content": {"parts": [{"text": chunk["text"]}]},
            "taskType": TASK_TYPE,
            "outputDimensionality": dimensions,
        }
        for chunk in chunks
    ]
    payload = json.dumps({"requests": requests}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )

    raw_body = ""
    rate_limit_retries = 0
    transient_retries = 0
    while True:
        active_limiter.wait_for_capacity(len(chunks))
        active_limiter.reserve(len(chunks))
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                raw_body = response.read().decode("utf-8")
            break
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                detail = error.read().decode("utf-8", errors="replace").strip()
            except Exception:
                detail = ""
            if api_key:
                detail = detail.replace(api_key, "[REDACTED]")
            message = f"Gemini HTTP {error.code}."
            if detail:
                message += f" Response: {detail}"
            retry_delay = parse_retry_delay(detail)

            if error.code == 429 and rate_limit_retries < MAX_RATE_LIMIT_ATTEMPTS - 1:
                rate_limit_retries += 1
                wait_seconds = (
                    min(retry_delay + RETRY_DELAY_MARGIN_SECONDS, MAX_RETRY_DELAY_SECONDS)
                    if retry_delay is not None
                    else min(2 ** rate_limit_retries, MAX_BACKOFF_SECONDS)
                )
                eprint(
                    f"Gemini rate limit (HTTP 429); waiting {wait_seconds:.1f}s "
                    f"before retry {rate_limit_retries}/{MAX_RATE_LIMIT_ATTEMPTS - 1}."
                )
                time.sleep(wait_seconds)
                continue

            if error.code >= 500 and transient_retries < max_attempts - 1:
                transient_retries += 1
                wait_seconds = min(2 ** transient_retries, MAX_BACKOFF_SECONDS)
                if retry_delay is not None:
                    wait_seconds = max(
                        wait_seconds,
                        min(retry_delay + RETRY_DELAY_MARGIN_SECONDS, MAX_RETRY_DELAY_SECONDS),
                    )
                eprint(
                    f"Gemini transient error (HTTP {error.code}); waiting "
                    f"{wait_seconds:.1f}s before retry {transient_retries}/{max_attempts - 1}."
                )
                time.sleep(wait_seconds)
                continue
            raise RuntimeError(message) from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"Network error while calling Gemini API: {error.reason}") from error
        except TimeoutError as error:
            raise RuntimeError("Gemini API request timed out.") from error

    try:
        result = json.loads(raw_body)
    except json.JSONDecodeError as error:
        raise RuntimeError("Gemini API returned malformed JSON.") from error

    if not isinstance(result, dict) or not isinstance(result.get("embeddings"), list):
        raise RuntimeError("Gemini API response missing 'embeddings' list.")
    embeddings = result["embeddings"]
    if len(embeddings) != len(chunks):
        raise RuntimeError("Embedding count does not match batch size.")

    vectors: list[list[float]] = []
    for chunk, item in zip(chunks, embeddings):
        context = f"Chunk {chunk['chunk_id']}"
        if not isinstance(item, dict):
            raise RuntimeError(f"{context}: embedding entry is not an object.")
        vectors.append(validate_vector(item.get("values"), dimensions, context))
    return vectors


def embed_query(query_text: str, api_key: str) -> list[float]:
    """Create a RETRIEVAL_QUERY vector using the same Gemini model and dimensions."""
    if not isinstance(query_text, str) or not query_text.strip():
        raise ValueError("Query text must be a non-empty string.")
    payload = {
        "model": MODEL,
        "content": {"parts": [{"text": query_text}]},
        "taskType": QUERY_TASK_TYPE,
        "outputDimensionality": DIMENSIONS,
    }
    request = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            raw_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        detail = ""
        try:
            detail = error.read().decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        if api_key:
            detail = detail.replace(api_key, "[REDACTED]")
        message = f"Gemini API HTTP error {error.code}."
        if detail:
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
    embedding_obj = result.get("embedding") if isinstance(result, dict) else None
    if not isinstance(embedding_obj, dict):
        raise RuntimeError("Gemini API response missing 'embedding' object.")
    return validate_vector(embedding_obj.get("values"), DIMENSIONS, "Query embedding")


def embed_all_chunks(
    chunks: list[dict[str, Any]],
    api_key: str,
    cache: dict[str, list[float]] | None = None,
    model: str = MODEL,
    dimensions: int = DIMENSIONS,
    batch_size: int = BATCH_SIZE,
    on_progress: Callable[[int, int, int], None] | None = None,
    *,
    limiter: RollingWindowLimiter | None = None,
    cache_path: Path | None = None,
    on_batch_cached: Callable[[int], None] | None = None,
) -> tuple[list[list[float]], int, int]:
    """Return (vectors_in_input_order, api_request_count, cache_hit_count)."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    active_cache = cache if cache is not None else {}
    validate_cache_entries(active_cache, model, dimensions)
    active_limiter = limiter if limiter is not None else RollingWindowLimiter()
    keys = [cache_key(chunk["text"], model, dimensions) for chunk in chunks]
    vectors: list[list[float] | None] = [
        list(active_cache[key]) if key in active_cache else None for key in keys
    ]
    cache_hits = sum(vector is not None for vector in vectors)
    missing_indices = [index for index, vector in enumerate(vectors) if vector is None]
    api_requests = 0

    for start in range(0, len(missing_indices), batch_size):
        batch_indices = missing_indices[start : start + batch_size]
        batch_chunks = [chunks[index] for index in batch_indices]
        batch_vectors = embed_batch(
            batch_chunks,
            api_key,
            model=model,
            dimensions=dimensions,
            limiter=active_limiter,
        )
        api_requests += 1
        for index, vector in zip(batch_indices, batch_vectors):
            vectors[index] = vector
            active_cache[keys[index]] = vector
        if cache_path is not None:
            # Persist after every successful batch so an interrupted run resumes cleanly.
            write_cache_atomically(cache_path, active_cache, model, dimensions)
            if on_batch_cached is not None:
                on_batch_cached(len(active_cache))
        if on_progress is not None:
            done = sum(vector is not None for vector in vectors)
            on_progress(done, len(chunks), api_requests)

    return [vector for vector in vectors if vector is not None], api_requests, cache_hits


def build_output_records(
    chunks: list[dict[str, Any]],
    vectors: list[list[float]],
    model: str = MODEL,
    dimensions: int = DIMENSIONS,
) -> list[dict[str, Any]]:
    return [
        {
            **chunk,
            "embedding_model": model,
            "embedding_dimensions": dimensions,
            "embedding": vector,
        }
        for chunk, vector in zip(chunks, vectors)
    ]


def validate_output_records(
    input_chunks: list[dict[str, Any]],
    output_records: list[dict[str, Any]],
    model: str = MODEL,
    dimensions: int = DIMENSIONS,
) -> None:
    if len(output_records) != len(input_chunks):
        raise ValueError("Output record count does not match input chunk count.")
    seen_ids: set[str] = set()
    for index, (source, output) in enumerate(zip(input_chunks, output_records), start=1):
        if not isinstance(output, dict):
            raise ValueError(f"Output line {index}: record must be an object.")
        chunk_id = source["chunk_id"]
        if output.get("chunk_id") != chunk_id:
            raise ValueError(f"Output line {index}: chunk_id mismatch or reordering.")
        if chunk_id in seen_ids:
            raise ValueError(f"Output contains duplicate chunk_id: {chunk_id}")
        seen_ids.add(chunk_id)
        for key, value in source.items():
            if key not in output or output[key] != value:
                raise ValueError(f"Output line {index}: original metadata '{key}' was not preserved.")
        if output.get("embedding_model") != model:
            raise ValueError(f"Output line {index}: unexpected embedding_model.")
        if output.get("embedding_dimensions") != dimensions:
            raise ValueError(f"Output line {index}: unexpected embedding_dimensions.")
        validate_vector(output.get("embedding"), dimensions, f"Output line {index} ({chunk_id})")


def atomic_write_text(path: Path, text: str) -> None:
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


def write_cache_atomically(
    path: Path,
    cache: dict[str, list[float]],
    model: str = MODEL,
    dimensions: int = DIMENSIONS,
) -> None:
    validate_cache_entries(cache, model, dimensions)
    lines = [
        json.dumps(
            {
                "key": key,
                "model": model,
                "dimensions": dimensions,
                "task_type": TASK_TYPE,
                "values": values,
            },
            ensure_ascii=False,
        )
        for key, values in sorted(cache.items())
    ]
    atomic_write_text(path, "".join(line + "\n" for line in lines))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_path = Path(args.input)
    output_path = Path(args.output)
    cache_path = Path(args.cache)

    try:
        chunks = load_input_chunks(input_path)
    except (FileNotFoundError, ValueError, OSError) as error:
        eprint(f"Failed to load input chunks: {error}")
        return 1

    cache = {} if args.no_cache else load_cache(cache_path, MODEL, DIMENSIONS)
    try:
        api_key = load_api_key()
        vectors, api_requests, cache_hits = embed_all_chunks(
            chunks,
            api_key,
            cache=cache,
            model=MODEL,
            dimensions=DIMENSIONS,
            batch_size=BATCH_SIZE,
            limiter=RollingWindowLimiter(MAX_INPUTS_PER_WINDOW, WINDOW_SECONDS),
            cache_path=None if args.no_cache else cache_path,
            on_batch_cached=lambda total_cached: print(f"Cache saved: {total_cached} embeddings"),
            on_progress=lambda done, total, calls: print(
                f"Embedded {done}/{total} chunks ({calls} API batch request(s))"
            ),
        )
    except (RuntimeError, ValueError, OSError) as error:
        eprint(f"Embedding failed: {error}")
        return 1

    output_records = build_output_records(chunks, vectors, MODEL, DIMENSIONS)
    try:
        validate_output_records(input_chunks=chunks, output_records=output_records)
        output_text = "".join(
            json.dumps(record, ensure_ascii=False) + "\n" for record in output_records
        )
        atomic_write_text(output_path, output_text)
    except (ValueError, OSError) as error:
        eprint(f"Validation or write failed: {error}")
        return 1

    print("\nEmbedding completed.")
    print(f"Chunks: {len(output_records)} (cache hits: {cache_hits})")
    print(f"API batch requests: {api_requests}")
    print(f"Model: {MODEL} | Task: {TASK_TYPE} | Dimensions: {DIMENSIONS}")
    print(f"Output: {output_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
