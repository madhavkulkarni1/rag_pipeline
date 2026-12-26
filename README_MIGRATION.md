# RAG pipeline migration foundation

This branch adds a minimal FastAPI application scaffold without replacing the existing root-level ingestion, embedding, retrieval, or evaluation scripts.

## Local setup

1. Create and activate a Python virtual environment.
2. Install dependencies: `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and populate only credentials required by the feature being developed. Never commit `.env`.
4. Start the API: `uvicorn app.main:app --reload`.
5. Check `http://127.0.0.1:8000/health`.
6. Run tests: `pytest`.

## Scope and constraints

- Existing root-level scripts and evaluation datasets remain the source of truth until migrated and regression-tested.
- This scaffold does not yet connect to Qdrant, AWS, PostgreSQL, or a generation model.
- The planned Employee/Admin selector is a UI mode selector only. There is no login or authentication. Anyone who can access the application can select either mode; it must not be treated as a security boundary.
- Do not put credentials in source control.
