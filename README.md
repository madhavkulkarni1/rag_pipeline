# Generalized RAG Pipeline

A provider-agnostic retrieval-augmented generation API. It ingests PDF, TXT, Markdown, and DOCX files; normalizes and chunks content; optionally creates embeddings through any OpenAI-compatible embedding endpoint; retrieves with hybrid lexical/vector scoring; and generates answers with source citations through an OpenAI-compatible chat endpoint. It also works without model credentials using deterministic extractive answers.

## Quick start

```bash
cp .env.example .env
docker compose up --build
```

API docs: http://localhost:8000/docs

## API flow

1. POST /api/v1/collections creates a knowledge collection.
2. POST /api/v1/collections/{collection_id}/documents uploads a supported file.
3. GET /api/v1/collections/{collection_id}/documents checks ingestion status.
4. POST /api/v1/query retrieves passages and returns a grounded answer with citations.
5. POST /api/v1/evaluate/retrieval computes Recall@K, Precision@K, and MRR.

Pass X-Workspace-ID to isolate tenants. It defaults to default for local development. This is a tenant-scoping starter, not authentication: replace the header trust model with authenticated identity and enforce tenant isolation in the database before production.

## Configuration

See .env.example. Set DATABASE_URL for persistence. EMBEDDING_BASE_URL, EMBEDDING_API_KEY, and EMBEDDING_MODEL enable semantic retrieval. LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL enable generated answers. Both endpoints use OpenAI-compatible APIs. Without credentials, lexical retrieval and extractive answers are used.

## Design

- Ingestion: format-specific extraction, normalization, overlapping chunking, idempotent document replacement.
- Retrieval: workspace and collection filtering, lexical relevance plus optional cosine similarity, configurable top-k.
- Generation: bounded context, untrusted-source prompt instructions, citations restricted to retrieved chunk IDs.
- Evaluation: retrieval metrics over user-supplied relevant document IDs.
- Persistence: SQLAlchemy with SQLite by default and PostgreSQL-compatible schema.

## Production gaps

This is a generalized starter, not a hardened multi-tenant production service. It uses synchronous ingestion and JSON-stored embeddings for portability; use a queue and pgvector/Qdrant for larger corpora. Add authentication, upload malware scanning, rate limits, object storage, retention controls, and tenant RLS before exposing it to untrusted users. Never commit real API keys.