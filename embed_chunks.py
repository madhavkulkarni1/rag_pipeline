import json
import os
import time
import urllib.request
import urllib.error
from pathlib import Path

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is not set.")

INPUT = Path("chunks.jsonl")
OUTPUT = Path("embedded_chunks.jsonl")

MODEL = "models/gemini-embedding-001"
DIMENSIONS = 768
BATCH_SIZE = 10

URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
    "models/gemini-embedding-001:batchEmbedContents"
)

def embed_batch(chunks):
    requests = []

    for chunk in chunks:
        requests.append({
            "model": MODEL,
            "content": {
                "parts": [{"text": chunk["text"]}]
            },
            "taskType": "RETRIEVAL_DOCUMENT",
            "outputDimensionality": DIMENSIONS
        })

    payload = {"requests": requests}

    request = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": API_KEY
        },
        method="POST"
    )

    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                result = json.loads(response.read().decode("utf-8"))

            embeddings = result["embeddings"]

            if len(embeddings) != len(chunks):
                raise RuntimeError("Embedding count does not match batch size.")

            return [item["values"] for item in embeddings]

        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8")
            if error.code == 429 or error.code >= 500:
                if attempt < 2:
                    time.sleep(2 ** (attempt + 1))
                    continue
            raise RuntimeError(f"Gemini HTTP {error.code}: {detail}")

    raise RuntimeError("Embedding request failed after retries.")

def main():
    with INPUT.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    if not chunks:
        raise RuntimeError("No chunks found.")

    results = []

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        vectors = embed_batch(batch)

        for chunk, vector in zip(batch, vectors):
            if len(vector) != DIMENSIONS:
                raise RuntimeError(
                    f"Unexpected vector size for {chunk['chunk_id']}"
                )

            results.append({
                **chunk,
                "embedding_model": MODEL,
                "embedding_dimensions": DIMENSIONS,
                "embedding": vector
            })

        print(f"Embedded {len(results)}/{len(chunks)} chunks")

    with OUTPUT.open("w", encoding="utf-8") as f:
        for record in results:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\nEmbedding completed.")
    print("Chunks:", len(results))
    print("Vector dimensions:", DIMENSIONS)
    print("Output:", OUTPUT.resolve())

if __name__ == "__main__":
    main()
