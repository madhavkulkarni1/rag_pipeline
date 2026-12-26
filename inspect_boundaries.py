import json

with open("chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

for chunk in chunks[:2]:
    print(f"\n--- {chunk['chunk_id']} ---")
    print(chunk["text"])
