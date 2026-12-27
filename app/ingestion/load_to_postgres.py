"""Load the validated JSONL corpus and model-specific vectors into PostgreSQL.

S3 upload is opt-in. The database and AWS resources must already exist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.db.models import Chunk, ChunkEmbedding, Document, GEMINI_MODEL, NOMIC_MODEL
from app.db.session import build_engine, build_session_factory, initialize_database
from app.db.repository import validate_embedding
from app.storage.s3 import upload_document


DEFAULT_DATA_DIR = Path("data/processed_migrated")
DEFAULT_RAW_ROOT = Path("data/raw")
DEFAULT_GEMINI = DEFAULT_DATA_DIR / "gemini_embedded_chunks.jsonl"
DEFAULT_NOMIC = DEFAULT_DATA_DIR / "nomic_embedded_chunks.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON.") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object.")
            rows.append(row)
    return rows


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("documents") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise ValueError("Manifest must contain a documents list.")
    result = {}
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("document_id"):
            raise ValueError("Manifest contains an invalid document entry.")
        result[entry["document_id"]] = entry
    return result


def build_chunk_rows(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counters: dict[tuple[str, int | None], int] = defaultdict(int)
    rows = []
    for chunk in chunks:
        document_id = chunk["document_id"]
        page_number = chunk.get("page_number")
        key = (document_id, page_number)
        counters[key] += 1
        rows.append(
            {
                "chunk_id": chunk["chunk_id"],
                "document_id": document_id,
                "source_file": chunk["source_file"],
                "page_number": page_number,
                "chunk_index": counters[key],
                "text": chunk["text"],
                "metadata": {
                    "relative_path": chunk.get("relative_path"),
                    "format": chunk.get("format"),
                    "extraction_method": chunk.get("extraction_method"),
                },
            }
        )
    return rows


def build_embedding_rows(records: list[dict[str, Any]], expected_model: str) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        model = record.get("embedding_model")
        if model != expected_model:
            raise ValueError(
                f"Chunk {record.get('chunk_id')}: expected model {expected_model}, got {model}."
            )
        vector = record.get("embedding")
        validate_embedding(model, vector)
        if record.get("embedding_dimensions") != 768:
            raise ValueError(f"Chunk {record.get('chunk_id')}: invalid embedding dimensions.")
        task_type = record.get("embedding_task_type")
        if not task_type:
            task_type = "RETRIEVAL_DOCUMENT" if model == GEMINI_MODEL else "search_document"
        rows.append(
            {
                "chunk_id": record["chunk_id"],
                "embedding_model": model,
                "embedding_dimensions": 768,
                "task_type": task_type,
                "embedding": [float(value) for value in vector],
            }
        )
    return rows


def persist_corpus(
    session: Session,
    *,
    manifest: dict[str, dict[str, Any]],
    chunk_rows: list[dict[str, Any]],
    embedding_rows: list[dict[str, Any]],
) -> None:
    documents = []
    for document_id, entry in manifest.items():
        documents.append(
            {
                "document_id": document_id,
                "source_file": entry["source_file"],
                "source_sha256": entry["sha256"],
                "storage_bucket": entry.get("storage_bucket"),
                "storage_key": entry.get("storage_key"),
                "ingestion_status": "completed",
            }
        )
    if documents:
        statement = insert(Document).values(documents)
        session.execute(
            statement.on_conflict_do_update(
                index_elements=[Document.document_id],
                set_={
                    "source_file": statement.excluded.source_file,
                    "source_sha256": statement.excluded.source_sha256,
                    "storage_bucket": statement.excluded.storage_bucket,
                    "storage_key": statement.excluded.storage_key,
                    "ingestion_status": "completed",
                },
            )
        )

    if chunk_rows:
        statement = insert(Chunk).values(chunk_rows)
        session.execute(
            statement.on_conflict_do_update(
                index_elements=[Chunk.chunk_id],
                set_={
                    "document_id": statement.excluded.document_id,
                    "source_file": statement.excluded.source_file,
                    "page_number": statement.excluded.page_number,
                    "chunk_index": statement.excluded.chunk_index,
                    "text": statement.excluded.text,
                    "metadata": statement.excluded["metadata"],
                },
            )
        )

    if embedding_rows:
        statement = insert(ChunkEmbedding).values(embedding_rows)
        session.execute(
            statement.on_conflict_do_update(
                index_elements=[ChunkEmbedding.chunk_id, ChunkEmbedding.embedding_model],
                set_={
                    "embedding_dimensions": statement.excluded.embedding_dimensions,
                    "task_type": statement.excluded.task_type,
                    "embedding": statement.excluded.embedding,
                },
            )
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load migrated RAG corpus into PostgreSQL/pgvector.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--upload-s3", action="store_true", help="Upload source files before DB import.")
    parser.add_argument("--initialize-schema", action="store_true", help="Create pgvector extension and tables.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = load_manifest(args.data_dir / "manifest.json")
        chunks = read_jsonl(args.data_dir / "chunks.jsonl")
        gemini_records = read_jsonl(args.data_dir / "gemini_embedded_chunks.jsonl")
        nomic_records = read_jsonl(args.data_dir / "nomic_embedded_chunks.jsonl")
        if len(chunks) != len({row["chunk_id"] for row in chunks}):
            raise ValueError("Source chunks contain duplicate chunk IDs.")
        if set(manifest) != {row["document_id"] for row in chunks}:
            raise ValueError("Manifest document IDs do not match the chunk corpus.")

        chunk_rows = build_chunk_rows(chunks)
        embedding_rows = (
            build_embedding_rows(gemini_records, GEMINI_MODEL)
            + build_embedding_rows(nomic_records, NOMIC_MODEL)
        )
        expected_ids = {row["chunk_id"] for row in chunks}
        embedding_keys = [
            (row["chunk_id"], row["embedding_model"]) for row in embedding_rows
        ]
        if len(embedding_keys) != len(set(embedding_keys)) or {
            chunk_id for chunk_id, _ in embedding_keys
        } != expected_ids:
            raise ValueError("Embedding rows must cover every source chunk with unique model-specific vectors.")

        if args.upload_s3:
            for document_id, entry in manifest.items():
                source_path = args.raw_root / entry["relative_path"]
                digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
                if digest != entry["sha256"]:
                    raise ValueError(f"Source hash changed before S3 upload: {entry['relative_path']}")
                uploaded = upload_document(
                    source_path, document_id=document_id, expected_sha256=entry["sha256"]
                )
                entry["storage_bucket"] = uploaded["bucket"]
                entry["storage_key"] = uploaded["key"]

        engine = build_engine()
        if args.initialize_schema:
            initialize_database(engine)
        factory = build_session_factory(engine)
        with factory.begin() as session:
            persist_corpus(
                session,
                manifest=manifest,
                chunk_rows=chunk_rows,
                embedding_rows=embedding_rows,
            )

        print(f"Documents imported: {len(manifest)}")
        print(f"Chunks imported: {len(chunk_rows)}")
        print(f"Gemini vectors imported: {len(gemini_records)}")
        print(f"Nomic vectors imported: {len(nomic_records)}")
        print(f"S3 upload enabled: {args.upload_s3}")
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"Corpus import failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
