import json

with open("extracted_pages.jsonl", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

for row in rows[:3]:
    print(f"\n--- PAGE {row['page_number']} ---")
    print(row["text"][:700])
