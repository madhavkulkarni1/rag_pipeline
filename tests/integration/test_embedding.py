import json
import os
from pathlib import Path
import urllib.request

import pytest


pytestmark = pytest.mark.integration


def test_gemini_embedding_smoke() -> None:
    """Verify the configured Gemini embedding endpoint against a real chunk."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        pytest.skip("GEMINI_API_KEY is not set; integration test is opt-in.")

    chunks_path = Path(__file__).resolve().parents[2] / "chunks.jsonl"
    if not chunks_path.is_file():
        pytest.skip("chunks.jsonl is missing; prepare the local ingestion artifact first.")

    with chunks_path.open(encoding="utf-8") as file:
        chunk = json.loads(next(file))

    url = (
        "https://generativelanguage.googleapis.com/v1beta/"
        "models/gemini-embedding-001:embedContent"
    )
    payload = {
        "model": "models/gemini-embedding-001",
        "content": {"parts": [{"text": chunk["text"]}]},
        "taskType": "RETRIEVAL_DOCUMENT",
        "outputDimensionality": 768,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        result = json.loads(response.read().decode("utf-8"))

    vector = result["embedding"]["values"]
    assert len(vector) == 768
    assert all(isinstance(value, (int, float)) for value in vector)
