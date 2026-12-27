"""Initialize a local PostgreSQL database with pgvector and application tables."""

from app.db.session import build_engine, initialize_database


def main() -> int:
    engine = build_engine()
    initialize_database(engine)
    print("PostgreSQL schema initialized (pgvector extension and application tables).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
