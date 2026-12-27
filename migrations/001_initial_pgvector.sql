-- Initial PostgreSQL schema for the RAG pipeline.
-- Apply with a PostgreSQL role permitted to install the pgvector extension.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    document_id VARCHAR(128) PRIMARY KEY,
    source_file TEXT NOT NULL,
    source_sha256 VARCHAR(64) NOT NULL UNIQUE,
    storage_bucket VARCHAR(255),
    storage_key TEXT,
    ingestion_status VARCHAR(20) NOT NULL DEFAULT 'pending'
        CHECK (ingestion_status IN ('pending', 'processing', 'completed', 'failed')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id VARCHAR(160) PRIMARY KEY,
    document_id VARCHAR(128) NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    source_file TEXT NOT NULL,
    page_number INTEGER,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS ix_chunks_document_id ON chunks(document_id);

CREATE TABLE IF NOT EXISTS chunk_embeddings (
    chunk_id VARCHAR(160) NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    embedding_model VARCHAR(80) NOT NULL
        CHECK (embedding_model IN ('models/gemini-embedding-001', 'nomic-embed-text')),
    embedding_dimensions INTEGER NOT NULL CHECK (embedding_dimensions = 768),
    task_type VARCHAR(40) NOT NULL,
    embedding VECTOR(768) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (chunk_id, embedding_model)
);

CREATE INDEX IF NOT EXISTS ix_chunk_embeddings_gemini_cosine
    ON chunk_embeddings USING hnsw (embedding vector_cosine_ops)
    WHERE embedding_model = 'models/gemini-embedding-001';

CREATE INDEX IF NOT EXISTS ix_chunk_embeddings_nomic_cosine
    ON chunk_embeddings USING hnsw (embedding vector_cosine_ops)
    WHERE embedding_model = 'nomic-embed-text';
