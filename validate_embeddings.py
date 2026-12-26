import json
import math

with open("embedded_chunks.jsonl", encoding="utf-8") as f:
    records = [json.loads(line) for line in f]

ids = [r["chunk_id"] for r in records]
vectors = [r["embedding"] for r in records]

print("Records:", len(records))
print("Unique IDs:", len(set(ids)))
print("Vector dimensions:", sorted(set(len(v) for v in vectors)))
print("Invalid numeric values:", sum(
    not isinstance(x, (int, float)) or not math.isfinite(x)
    for v in vectors for x in v
))
print("Missing embeddings:", sum(not v for v in vectors))
