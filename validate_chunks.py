import json
from collections import Counter

with open("chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

ids = [c["chunk_id"] for c in chunks]
pages = Counter(c["page_number"] for c in chunks)
texts = [c["text"].strip() for c in chunks]

print("Total chunks:", len(chunks))
print("Unique chunk IDs:", len(set(ids)))
print("Duplicate chunk texts:", len(texts) - len(set(texts)))
print("Chunks per page:", dict(sorted(pages.items())))
print("Missing metadata:", sum(
    not all(c.get(k) for k in [
        "chunk_id", "source_file", "page_number",
        "extraction_method", "text"
    ]) for c in chunks
))
