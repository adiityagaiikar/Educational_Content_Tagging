"""
database.py — SQLAlchemy engine and session management.

Uses SQLite for zero-config local persistence. To migrate to PostgreSQL,
simply change SQLITE_URL in config.py to a postgres DSN — the ORM layer
is database-agnostic.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from typing import Generator

from backend.config import SQLITE_URL


# ─── Engine ───────────────────────────────────────────────────────────────────
# check_same_thread=False is required for SQLite when used with FastAPI,
# because requests can be handled on different threads in the thread pool.
engine = create_engine(
    SQLITE_URL,
    connect_args={"check_same_thread": False},
    echo=False,  # Set to True to log all SQL statements for debugging
)

# ─── Session Factory ──────────────────────────────────────────────────────────
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


# ─── Declarative Base ─────────────────────────────────────────────────────────
class Base(DeclarativeBase):
    """All ORM models inherit from this base class."""
    pass


# ─── Dependency ───────────────────────────────────────────────────────────────
def get_db() -> Generator:
    """
    FastAPI dependency that provides a DB session per request.
    The finally block guarantees the session is closed even on exceptions,
    preventing connection leaks.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """
    Create all tables defined in the ORM models if they don't exist.
    Called once at application startup via the FastAPI lifespan handler.
    Import models here to ensure they are registered with Base.metadata
    before create_all is called.
    """
    # The import must happen inside the function to avoid circular imports
    import backend.models  # noqa: F401 — registers ORM models with Base
    Base.metadata.create_all(bind=engine)
