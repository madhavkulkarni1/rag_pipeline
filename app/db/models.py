"""PostgreSQL persistence models for documents, chunks, and model-specific vectors."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


GEMINI_MODEL = "models/gemini-embedding-001"
NOMIC_MODEL = "nomic-embed-text"
SUPPORTED_EMBEDDING_MODELS = (GEMINI_MODEL, NOMIC_MODEL)
EMBEDDING_DIMENSIONS = 768


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("source_sha256", name="uq_documents_source_sha256"),
        CheckConstraint(
            "ingestion_status IN ('pending', 'processing', 'completed', 'failed')",
            name="ck_documents_ingestion_status",
        ),
    )

    document_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    source_file: Mapped[str] = mapped_column(Text, nullable=False)
    source_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    storage_bucket: Mapped[str | None] = mapped_column(String(255))
    storage_key: Mapped[str | None] = mapped_column(Text)
    ingestion_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="pending", server_default="pending"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class Chunk(Base):
    __tablename__ = "chunks"

    chunk_id: Mapped[str] = mapped_column(String(160), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_file: Mapped[str] = mapped_column(Text, nullable=False)
    page_number: Mapped[int | None] = mapped_column(Integer)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", __import__("sqlalchemy").JSON, nullable=False, default=dict
    )

    document: Mapped[Document] = relationship(back_populates="chunks")
    embeddings: Mapped[list["ChunkEmbedding"]] = relationship(
        back_populates="chunk", cascade="all, delete-orphan"
    )


class ChunkEmbedding(Base):
    """One row per chunk and embedding model; vector spaces remain isolated."""

    __tablename__ = "chunk_embeddings"
    __table_args__ = (
        CheckConstraint(
            "embedding_model IN ('models/gemini-embedding-001', 'nomic-embed-text')",
            name="ck_chunk_embeddings_model",
        ),
        CheckConstraint("embedding_dimensions = 768", name="ck_chunk_embeddings_dimensions"),
        UniqueConstraint("chunk_id", "embedding_model", name="uq_chunk_model_embedding"),
        Index(
            "ix_chunk_embeddings_gemini_cosine",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_where=text("embedding_model = 'models/gemini-embedding-001'"),
        ),
        Index(
            "ix_chunk_embeddings_nomic_cosine",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_where=text("embedding_model = 'nomic-embed-text'"),
        ),
    )

    chunk_id: Mapped[str] = mapped_column(
        ForeignKey("chunks.chunk_id", ondelete="CASCADE"), primary_key=True
    )
    embedding_model: Mapped[str] = mapped_column(String(80), primary_key=True)
    embedding_dimensions: Mapped[int] = mapped_column(
        Integer, nullable=False, default=EMBEDDING_DIMENSIONS
    )
    task_type: Mapped[str] = mapped_column(String(40), nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIMENSIONS), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    chunk: Mapped[Chunk] = relationship(back_populates="embeddings")
