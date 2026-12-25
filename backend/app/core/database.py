from __future__ import annotations

from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


def _build_engine():
    settings = get_settings()
    url = settings.resolved_database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, future=True)


engine = _build_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


def _ensure_sqlite_columns() -> None:
    """Tiny idempotent migration helper so existing dev SQLite DBs keep user data."""
    if not engine.url.drivername.startswith("sqlite"):
        return
    with engine.begin() as conn:
        cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(query_metrics)").fetchall()}
        if cols and "used_reranker" not in cols:
            conn.exec_driver_sql(
                "ALTER TABLE query_metrics ADD COLUMN used_reranker BOOLEAN NOT NULL DEFAULT 0"
            )
        if cols and "rerank_ms" not in cols:
            conn.exec_driver_sql(
                "ALTER TABLE query_metrics ADD COLUMN rerank_ms FLOAT NOT NULL DEFAULT 0.0"
            )


def init_db() -> None:
    """Create tables on startup (simple & zero-setup for dev; swap to Alembic later)."""
    from app.models import db_models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _ensure_sqlite_columns()


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
