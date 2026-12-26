import json
import re
from pathlib import Path

INPUT = Path("extracted_pages.jsonl")
OUTPUT = Path("chunks.jsonl")
CHUNK_SIZE = 900

def split_oversized(paragraph):
    sentences = re.split(r'(?<=[.!?])\s+', paragraph)
    result = []
    current = ""

    for sentence in sentences:
        if len(sentence) > CHUNK_SIZE:
            if current:
                result.append(current)
                current = ""
            result.extend(
                sentence[i:i + CHUNK_SIZE]
                for i in range(0, len(sentence), CHUNK_SIZE)
            )
            continue

        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= CHUNK_SIZE:
            current = candidate
        else:
            if current:
                result.append(current)
            current = sentence

    if current:
        result.append(current)

    return result

def make_chunks(text):
    paragraphs = [
        p.strip() for p in re.split(r'\n\s*\n', text)
        if p.strip()
    ]

    units = []
    for paragraph in paragraphs:
        if len(paragraph) > CHUNK_SIZE:
            units.extend(split_oversized(paragraph))
        else:
            units.append(paragraph)

    chunks = []
    current = ""

    for unit in units:
        candidate = f"{current}\n\n{unit}".strip()
        if len(candidate) <= CHUNK_SIZE:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = unit

    if current:
        chunks.append(current)

    return chunks

records = []

with INPUT.open(encoding="utf-8") as f:
    for line in f:
        page = json.loads(line)

        for index, chunk in enumerate(make_chunks(page["text"]), start=1):
            records.append({
                "chunk_id": f"page-{page['page_number']}-chunk-{index}",
                "source_file": page["source_file"],
                "page_number": page["page_number"],
                "extraction_method": page["extraction_method"],
                "text": chunk
            })

with OUTPUT.open("w", encoding="utf-8") as f:
    for record in records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Chunks created: {len(records)}")
print(f"Shortest chunk: {min(len(r['text']) for r in records)} characters")
print(f"Longest chunk: {max(len(r['text']) for r in records)} characters")
print(f"Saved to: {OUTPUT.resolve()}")
