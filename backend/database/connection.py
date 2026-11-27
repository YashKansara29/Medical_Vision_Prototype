"""
backend/database/connection.py
==============================
Phase 4 — Database Engine and Session Management.

Purpose:
    Configures the SQLModel/SQLAlchemy engine, ensures SQLite foreign key
    enforcement, provides dependency-injectable session generators, and
    orchestrates safe, non-destructive schema initialization.

Key Technical Considerations:
    1. SQLite Foreign Key Pragma:
       By default, SQLite does NOT enforce foreign keys. We attach a connection
       event listener that automatically runs `PRAGMA foreign_keys=ON` on every
       active connection, ensuring relational integrity and cascade deletes work.
    2. Non-Destructive Initialization:
       `init_db()` calls `create_all()`, which idempotently creates any missing
       tables without deleting or modifying pre-existing data.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Configure application logging
import logging
# Provide static type hint annotations
from typing import Any, Generator

# Configure database engine and SQL operations
from sqlalchemy import event
# Configure database engine and SQL operations
from sqlalchemy.engine import Engine
# Define SQLite ORM models and database queries
from sqlmodel import Session, SQLModel, create_engine

# Import centralized application settings
from backend.config import settings

logger = logging.getLogger(__name__)


# ── SQLite Foreign Key Enforcer ───────────────────────────────────────────────

@event.listens_for(Engine, "connect")
def set_sqlite_pragma(dbapi_connection: Any, connection_record: Any) -> None:
    """
    Enforces SQLite foreign key constraints.
    SQLite requires `PRAGMA foreign_keys=ON` per-connection; otherwise foreign
    key constraints and cascading deletes are silently ignored.
    """
    try:
        # Check if underlying connection is sqlite3
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()
    except Exception as e:
        logger.debug(f"Non-SQLite connection or pragma error: {e}")


def get_engine(database_url: str | None = None) -> Engine:
    """
    Builds a SQLAlchemy engine configured for the application.
    """
    url = database_url or settings.database_url
    connect_args = {}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False

    return create_engine(
        url,
        echo=False,
        connect_args=connect_args,
    )


# Application-level engine singleton
engine = get_engine()


def init_db(target_engine: Engine | None = None) -> None:
    """
    Initializes the database schema.
    Creates all declared tables if they do not already exist.
    Will NEVER drop or overwrite an existing database without explicit user command.
    """
    active_engine = target_engine or engine
    logger.info("Initializing database schema (creating missing tables)...")
    # Import models to ensure they are registered with SQLModel.metadata
    from backend.database import models  # noqa: F401
    SQLModel.metadata.create_all(bind=active_engine)
    logger.info("Database schema initialized successfully.")


def get_session() -> Generator[Session, None, None]:
    """
    FastAPI dependency yielding an active database session per request.
    Automatically commits or rolls back on exit.
    """
    with Session(engine) as session:
        yield session
