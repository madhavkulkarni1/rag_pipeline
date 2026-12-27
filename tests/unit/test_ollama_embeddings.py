from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.embeddings import gemini, ollama


def chunk(chunk_id: str = "c1", text: str = "policy retrieval") -> dict:
    return {"chunk_id": chunk_id, "source_file": "policy.pdf", "page_number": 1, "text": text}


def test_gemini_exclusion_key_matches_existing_provider():
    text = "same content"
    assert ollama.gemini_content_key(text) == gemini.cache_key(text, gemini.MODEL, gemini.DIMENSIONS)


def test_load_gemini_excluded_keys_requires_existing_cache(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Refusing to embed the full corpus"):
        ollama.load_gemini_excluded_keys(tmp_path / "missing.jsonl")


def test_local_cache_round_trip(tmp_path: Path):
    key = ollama.content_key("abc", ollama.MODEL, 768, ollama.TASK_TYPE)
    path = tmp_path / "cache.jsonl"
    ollama.write_cache(path, {key: [0.25] * 768}, ollama.MODEL, 768)
    assert ollama.load_local_cache(path, ollama.MODEL, 768)[key] == [0.25] * 768


def test_embed_batch_uses_nomic_document_prefix_and_validates_response(monkeypatch):
    captured = {}
    vector = [0.125] * 768

    class Response:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return json.dumps({"embeddings": [vector]}).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr(ollama.urllib.request, "urlopen", fake_urlopen)
    result = ollama.embed_batch([chunk()])
    assert result == [vector]
    assert captured["payload"]["model"] == "nomic-embed-text"
    assert captured["payload"]["input"] == ["search_document: policy retrieval"]
    assert captured["timeout"] == ollama.TIMEOUT_SECONDS


def test_embed_batch_rejects_wrong_dimensions(monkeypatch):
    class Response:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return json.dumps({"embeddings": [[0.1, 0.2]]}).encode("utf-8")

    monkeypatch.setattr(ollama.urllib.request, "urlopen", lambda *args, **kwargs: Response())
    with pytest.raises(RuntimeError, match="expected 768 dimensions"):
        ollama.embed_batch([chunk()])


def test_load_gemini_excluded_keys_reads_only_matching_cache_entries(tmp_path: Path):
    path = tmp_path / "gemini-cache.jsonl"
    valid = {
        "key": "a" * 64,
        "model": gemini.MODEL,
        "dimensions": 768,
        "task_type": gemini.TASK_TYPE,
        "values": [0.1] * 768,
    }
    wrong_model = {**valid, "key": "b" * 64, "model": "other"}
    path.write_text(
        json.dumps(valid) + "\n" + json.dumps(wrong_model) + "\n",
        encoding="utf-8",
    )
    assert ollama.load_gemini_excluded_keys(path) == {"a" * 64}

def test_embed_query_uses_nomic_query_prefix(monkeypatch):
    captured = {}
    vector = [0.2] * 768

    class Response:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return json.dumps({"embeddings": [vector]}).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data)
        return Response()

    monkeypatch.setattr(ollama.urllib.request, "urlopen", fake_urlopen)
    assert ollama.embed_query("find the retention policy") == vector
    assert captured["payload"]["input"] == ["search_query: find the retention policy"]
