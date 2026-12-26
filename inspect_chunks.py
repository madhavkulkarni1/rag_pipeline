import json

with open("chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

for chunk in chunks[:5]:
    print(f"\n--- {chunk['chunk_id']} | {len(chunk['text'])} chars ---")
    print(chunk["text"])

print(f"\nTotal chunks: {len(chunks)}")
