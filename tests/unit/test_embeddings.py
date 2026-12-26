from __future__ import annotations

import json
import math
import urllib.error
from pathlib import Path

import pytest

from app.embeddings import gemini


def sample_chunk(chunk_id: str = "c1", text: str = "hello world") -> dict:
    return {"chunk_id": chunk_id, "source_file": "a.docx", "page_number": None, "text": text}


def test_cache_key_is_deterministic_and_task_sensitive():
    assert gemini.cache_key("abc", gemini.MODEL, 768) == gemini.cache_key("abc", gemini.MODEL, 768)
    assert gemini.cache_key("abc", gemini.MODEL, 768) != gemini.cache_key("abd", gemini.MODEL, 768)


def test_validate_input_chunk_rejects_missing_fields():
    with pytest.raises(ValueError, match="missing required"):
        gemini.validate_input_chunk({"chunk_id": "x"}, 1)


def test_load_input_chunks_rejects_duplicate_ids(tmp_path: Path):
    path = tmp_path / "chunks.jsonl"
    row = json.dumps(sample_chunk())
    path.write_text(row + "\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        gemini.load_input_chunks(path)


def test_load_cache_ignores_wrong_model_and_bad_vectors(tmp_path: Path):
    path = tmp_path / "cache.jsonl"
    entries = [
        {"key": "a" * 64, "model": gemini.MODEL, "dimensions": 768, "task_type": gemini.TASK_TYPE, "values": [0.1] * 768},
        {"key": "b" * 64, "model": "other", "dimensions": 768, "task_type": gemini.TASK_TYPE, "values": [0.1] * 768},
        {"key": "c" * 64, "model": gemini.MODEL, "dimensions": 768, "task_type": gemini.TASK_TYPE, "values": [0.1]},
    ]
    path.write_text("\n".join(json.dumps(x) for x in entries), encoding="utf-8")
    cache = gemini.load_cache(path)
    assert list(cache) == ["a" * 64]


def test_validate_vector_rejects_non_finite_values():
    with pytest.raises(RuntimeError, match="non-numeric or non-finite"):
        gemini.validate_vector([float("nan")], 1, "test")


@pytest.mark.parametrize(("value", "expected"), [("34s", 34), ("1500ms", 1.5), ("2m", 120), ("bad", None)])
def test_parse_retry_delay(value, expected):
    detail = json.dumps({"error": {"details": [{"retryDelay": value}]}})
    result = gemini.parse_retry_delay(detail)
    assert result == expected


def test_limiter_rejects_oversized_batch():
    limiter = gemini.RollingWindowLimiter(max_inputs=5, window_seconds=60)
    with pytest.raises(ValueError, match="exceeds"):
        limiter.wait_for_capacity(6, now=100)


def test_embed_batch_builds_document_task_payload(monkeypatch):
    captured = {}
    vectors = [[0.25] * 768]
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): return json.dumps({"embeddings": [{"values": vectors[0]}]}).encode()
    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data)
        captured["headers"] = dict(request.header_items())
        captured["timeout"] = timeout
        return Response()
    monkeypatch.setattr(gemini.urllib.request, "urlopen", fake_urlopen)
    limiter = gemini.RollingWindowLimiter(80, 60)
    result = gemini.embed_batch([sample_chunk()], "test-key", limiter=limiter)
    assert result == vectors
    item = captured["payload"]["requests"][0]
    assert item["taskType"] == "RETRIEVAL_DOCUMENT"
    assert item["outputDimensionality"] == 768
    assert item["content"]["parts"][0]["text"] == "hello world"
    assert captured["timeout"] == 90


def test_embed_query_uses_retrieval_query_task(monkeypatch):
    captured = {}
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): return json.dumps({"embedding": {"values": [0.2] * 768}}).encode()
    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return Response()
    monkeypatch.setattr(gemini.urllib.request, "urlopen", fake_urlopen)
    result = gemini.embed_query("find a policy", "test-key")
    assert len(result) == 768
    assert captured["payload"]["taskType"] == "RETRIEVAL_QUERY"
    assert captured["payload"]["outputDimensionality"] == 768
    assert captured["payload"]["content"]["parts"][0]["text"] == "find a policy"


def test_embed_all_chunks_uses_cache_without_api_calls(monkeypatch):
    chunk = sample_chunk()
    key = gemini.cache_key(chunk["text"], gemini.MODEL, 768)
    cache = {key: [0.5] * 768}
    def fail(*args, **kwargs): raise AssertionError("API should not be called")
    monkeypatch.setattr(gemini, "embed_batch", fail)
    vectors, requests, hits = gemini.embed_all_chunks([chunk], "unused", cache=cache)
    assert vectors == [[0.5] * 768]
    assert requests == 0
    assert hits == 1


def test_output_validation_preserves_input_metadata():
    chunk = sample_chunk()
    record = {**chunk, "embedding_model": gemini.MODEL, "embedding_dimensions": 768, "embedding": [0.1] * 768}
    gemini.validate_output_records([chunk], [record])
    record["text"] = "changed"
    with pytest.raises(ValueError, match="metadata 'text'"):
        gemini.validate_output_records([chunk], [record])


def test_atomic_cache_write_round_trips(tmp_path: Path):
    key = "a" * 64
    path = tmp_path / "cache.jsonl"
    gemini.write_cache_atomically(path, {key: [0.1] * 768})
    assert gemini.load_cache(path)[key] == [0.1] * 768


def test_load_api_key_does_not_require_key_at_import(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not set"):
        gemini.load_api_key()
