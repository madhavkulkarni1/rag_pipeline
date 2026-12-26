import json
import os
import urllib.request
import urllib.error

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is not set in this PowerShell session.")

with open("chunks.jsonl", encoding="utf-8") as f:
    chunk = json.loads(next(f))

url = (
    "https://generativelanguage.googleapis.com/v1beta/"
    "models/gemini-embedding-001:embedContent"
)

payload = {
    "model": "models/gemini-embedding-001",
    "content": {
        "parts": [{"text": chunk["text"]}]
    },
    "taskType": "RETRIEVAL_DOCUMENT",
    "outputDimensionality": 768
}

request = urllib.request.Request(
    url,
    data=json.dumps(payload).encode("utf-8"),
    headers={
        "Content-Type": "application/json",
        "x-goog-api-key": API_KEY
    },
    method="POST"
)

try:
    with urllib.request.urlopen(request, timeout=60) as response:
        result = json.loads(response.read().decode("utf-8"))

    vector = result["embedding"]["values"]

    print("Embedding model: gemini-embedding-001")
    print("Chunk ID:", chunk["chunk_id"])
    print("Vector dimensions:", len(vector))
    print("First five values:", vector[:5])
    print("All values are numeric:", all(isinstance(x, (int, float)) for x in vector))

except urllib.error.HTTPError as error:
    print("HTTP error:", error.code)
    print(error.read().decode("utf-8"))
    raise
