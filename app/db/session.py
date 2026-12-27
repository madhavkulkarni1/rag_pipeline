"""Explicit PostgreSQL engine and session construction; no connection at import time."""

from __future__ import annotations

from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings


def build_engine(database_url: str | None = None) -> Engine:
    url = database_url or settings.database_url
    if not url:
        raise RuntimeError("DATABASE_URL is not configured.")
    if not url.startswith(("postgresql://", "postgresql+psycopg://")):
        raise ValueError("DATABASE_URL must use PostgreSQL with psycopg.")
    return create_engine(url, pool_pre_ping=True)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    return build_engine()


def build_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db_session() -> Generator[Session, None, None]:
    """FastAPI dependency. The caller owns transaction boundaries."""
    factory = build_session_factory(get_engine())
    with factory() as session:
        yield session


def initialize_database(engine: Engine) -> None:
    """Enable pgvector and create current SQLAlchemy metadata.

    Use a reviewed migration for production schema evolution; this helper is
    intended for local development and first-time database setup.
    """
    from app.db.models import Base

    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)
