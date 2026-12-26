#!/usr/bin/env python3
"""Stage 1: deterministic multi-document ingestion for the local RAG pipeline.

Recursively discovers PDF, DOCX, TXT, MD and MARKDOWN files under data/raw/,
extracts page/block text, chunks within document boundaries, and writes:
  - data/processed/pages.jsonl
  - data/processed/chunks.jsonl
  - data/processed/manifest.json

No Gemini or other external API calls are made in this stage. Existing
root-level JSONL files and retrieval evaluation files are never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_RAW_ROOT = Path("data/raw")
DEFAULT_OUTPUT_DIR = Path("data/processed")
SUPPORTED_EXTENSIONS = frozenset({".pdf", ".docx", ".txt", ".md", ".markdown"})
CHUNK_SIZE = 900
PDF_MIN_NATIVE_CHARS = 40

PAGE_REQUIRED_FIELDS = (
    "document_id",
    "source_file",
    "relative_path",
    "format",
    "page_number",
    "extraction_method",
    "char_count",
    "text",
)
CHUNK_REQUIRED_FIELDS = (
    "chunk_id",
    "document_id",
    "source_file",
    "relative_path",
    "format",
    "page_number",
    "extraction_method",
    "text",
)


def eprint(message: str) -> None:
    print(message, file=sys.stderr)


def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_document_id(relative_path: str) -> str:
    """Stable, Unicode-safe ID derived from the POSIX relative path."""
    digest = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:16]
    return f"doc_{digest}"


def discover_files(raw_root: Path) -> list[Path]:
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw documents directory not found: {raw_root}")
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw documents path is not a directory: {raw_root}")

    files = [
        path
        for path in raw_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
        and not any(part.startswith(".") for part in path.relative_to(raw_root).parts)
    ]
    files.sort(key=lambda p: p.relative_to(raw_root).as_posix())
    return files


def file_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".markdown":
        return "markdown"
    return suffix.lstrip(".")


from app.ingestion.chunking import CHUNK_SIZE, make_chunks
from app.ingestion.extractors import extract_document, file_format


def build_document_records(
    path: Path,
    raw_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    relative_path = path.relative_to(raw_root).as_posix()
    document_id = make_document_id(relative_path)
    fmt = file_format(path)
    source_file = path.name
    sha256 = sha256_file(path)

    try:
        extracted, extraction_method = extract_document(path)
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 in {relative_path}: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to extract {relative_path}: {exc}") from exc

    non_empty = [item for item in extracted if item["text"].strip()]
    if not non_empty:
        raise ValueError(f"Empty document (no extractable text): {relative_path}")

    pages: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    for item in non_empty:
        page_number = item["page_number"]
        method = item["extraction_method"]
        text = item["text"]
        pages.append(
            {
                "document_id": document_id,
                "source_file": source_file,
                "relative_path": relative_path,
                "format": fmt,
                "page_number": page_number,
                "extraction_method": method,
                "char_count": len(text),
                "text": text,
            }
        )
        for index, chunk in enumerate(make_chunks(text), start=1):
            chunk_id = (
                f"{document_id}:p{page_number}-chunk-{index}"
                if page_number is not None
                else f"{document_id}:chunk-{index}"
            )
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "source_file": source_file,
                    "relative_path": relative_path,
                    "format": fmt,
                    "page_number": page_number,
                    "extraction_method": method,
                    "text": chunk,
                }
            )

    manifest_entry = {
        "document_id": document_id,
        "source_file": source_file,
        "relative_path": relative_path,
        "format": fmt,
        "sha256": sha256,
        "size_bytes": path.stat().st_size,
        "extraction_method": extraction_method,
        "page_or_block_records": len(pages),
        "chunk_count": len(chunks),
    }
    return pages, chunks, manifest_entry


def validate_record_fields(record: dict[str, Any], required: tuple[str, ...], label: str) -> None:
    if not isinstance(record, dict):
        raise ValueError(f"{label}: record must be a JSON object.")
    missing = [field for field in required if field not in record]
    if missing:
        raise ValueError(f"{label}: missing required field(s): {', '.join(missing)}.")
    for field in ("document_id", "source_file", "relative_path", "extraction_method"):
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label}: '{field}' must be a non-empty string.")
    page_number = record.get("page_number")
    if page_number is not None and (
        isinstance(page_number, bool) or not isinstance(page_number, int) or page_number < 1
    ):
        raise ValueError(f"{label}: 'page_number' must be a positive integer or null.")
    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{label}: 'text' must be a non-empty string.")


def validate_outputs(
    pages: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    manifest: dict[str, Any],
    discovered: list[Path],
    raw_root: Path,
) -> None:
    for index, page in enumerate(pages, start=1):
        validate_record_fields(page, PAGE_REQUIRED_FIELDS, f"pages.jsonl line {index}")
        if page.get("char_count") != len(page["text"]):
            raise ValueError(f"pages.jsonl line {index}: char_count does not match text length.")

    chunk_ids: set[str] = set()
    doc_texts: dict[str, str] = {}
    for page in pages:
        doc_texts[page["document_id"]] = (
            doc_texts.get(page["document_id"], "") + "\n\n" + page["text"]
        )
    norm_doc_texts = {did: normalize_whitespace(text) for did, text in doc_texts.items()}

    for index, chunk in enumerate(chunks, start=1):
        label = f"chunks.jsonl line {index}"
        validate_record_fields(chunk, CHUNK_REQUIRED_FIELDS, label)
        if "chunk_id" not in chunk or not isinstance(chunk["chunk_id"], str) or not chunk["chunk_id"].strip():
            raise ValueError(f"{label}: 'chunk_id' must be a non-empty string.")
        chunk_id = chunk["chunk_id"]
        if chunk_id in chunk_ids:
            raise ValueError(f"Duplicate chunk_id detected: {chunk_id}")
        chunk_ids.add(chunk_id)

        document_id = chunk["document_id"]
        if document_id not in norm_doc_texts:
            raise ValueError(f"{label}: unknown document_id '{document_id}'.")
        if normalize_whitespace(chunk["text"]) not in norm_doc_texts[document_id]:
            raise ValueError(
                f"{label}: chunk text does not originate solely from document '{document_id}'."
            )

    expected_rel_paths = {p.relative_to(raw_root).as_posix() for p in discovered}
    manifest_docs = manifest["documents"]
    manifest_paths = {entry["relative_path"] for entry in manifest_docs}
    if manifest_paths != expected_rel_paths:
        raise ValueError("Manifest relative paths do not match discovered files.")
    if len({entry["document_id"] for entry in manifest_docs}) != len(manifest_docs):
        raise ValueError("Duplicate document_id in manifest.")
    for entry in manifest_docs:
        path = raw_root / entry["relative_path"]
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Manifest hash mismatch for {entry['relative_path']}.")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_outputs_atomically(
    output_dir: Path,
    pages: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        (output_dir / "pages.jsonl", lambda p: write_jsonl(p, pages)),
        (output_dir / "chunks.jsonl", lambda p: write_jsonl(p, chunks)),
        (output_dir / "manifest.json", lambda p: p.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )),
    ]

    staged: list[tuple[Path, Path]] = []
    try:
        for target, writer in targets:
            fd, temp_name = tempfile.mkstemp(
                prefix=f".{target.name}.", suffix=".tmp", dir=str(output_dir)
            )
            os.close(fd)
            temp_path = Path(temp_name)
            writer(temp_path)
            staged.append((temp_path, target))
        for temp_path, target in staged:
            os.replace(temp_path, target)
    except Exception:
        for temp_path, _ in staged:
            temp_path.unlink(missing_ok=True)
        raise


def ingest(raw_root: Path = DEFAULT_RAW_ROOT, output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Any]:
    discovered = discover_files(raw_root)
    if not discovered:
        raise ValueError(f"No supported documents found under {raw_root}.")

    pages: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    manifest_docs: list[dict[str, Any]] = []

    for path in discovered:
        doc_pages, doc_chunks, entry = build_document_records(path, raw_root)
        pages.extend(doc_pages)
        chunks.extend(doc_chunks)
        manifest_docs.append(entry)
        print(
            f"Ingested {entry['relative_path']} "
            f"({entry['format']}, {entry['page_or_block_records']} records, "
            f"{entry['chunk_count']} chunks)"
        )

    manifest = {
        "pipeline": "stage1-ingest-documents",
        "raw_root": "data/raw",
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "chunk_size": CHUNK_SIZE,
        "pdf_min_native_chars": PDF_MIN_NATIVE_CHARS,
        "page_number_null_for_unpaginated": True,
        "deterministic": True,
        "document_count": len(manifest_docs),
        "page_record_count": len(pages),
        "chunk_count": len(chunks),
        "documents": manifest_docs,
    }

    validate_outputs(pages, chunks, manifest, discovered, raw_root)
    write_outputs_atomically(output_dir, pages, chunks, manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 1 multi-document ingestion (no API calls)."
    )
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT), help="Input directory (default: data/raw).")
    parser.add_argument(
        "--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory (default: data/processed)."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = ingest(Path(args.raw_root), Path(args.output_dir))
    except (FileNotFoundError, ValueError, RuntimeError, OSError, KeyError) as error:
        eprint(f"Ingestion failed: {error}")
        return 1

    print(
        f"\nIngestion complete: {manifest['document_count']} documents, "
        f"{manifest['page_record_count']} page/block records, "
        f"{manifest['chunk_count']} chunks."
    )
    print(f"Outputs: {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
