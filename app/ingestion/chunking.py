"""Paragraph-aware chunking shared by document ingestion paths."""
from __future__ import annotations

import re

CHUNK_SIZE = 900


def split_oversized(paragraph: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    """Split long paragraphs on sentence boundaries, then hard-split long sentences."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")

    sentences = re.split(r"(?<=[.!?])\\s+", paragraph)
    result: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > chunk_size:
            if current:
                result.append(current)
                current = ""
            result.extend(
                sentence[index : index + chunk_size]
                for index in range(0, len(sentence), chunk_size)
            )
            continue

        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                result.append(current)
            current = sentence

    if current:
        result.append(current)
    return result


def make_chunks(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    """Preserve paragraph boundaries and existing 900-character chunk behavior."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")

    paragraphs = [part.strip() for part in re.split(r"\\n\\s*\\n", text) if part.strip()]
    units: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            units.extend(split_oversized(paragraph, chunk_size))
        else:
            units.append(paragraph)

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\\n\\n{unit}".strip()
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = unit

    if current:
        chunks.append(current)
    return chunks
