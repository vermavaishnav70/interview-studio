from __future__ import annotations

from sqlalchemy import String, Text, event
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from backend.config import settings


class Base(DeclarativeBase):
    """Declarative base for Interview Studio ORM models."""


class ProfileRow(Base):
    __tablename__ = "profiles"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String,
        index=True,
        nullable=False,
        default="dev-local",
        server_default="dev-local",
    )
    payload: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(String, nullable=False)


class InterviewRow(Base):
    __tablename__ = "interviews"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String,
        index=True,
        nullable=False,
        default="dev-local",
        server_default="dev-local",
    )
    gateway_session_id: Mapped[str | None] = mapped_column(
        String,
        index=True,
        nullable=True,
    )
    payload: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(String, nullable=False)


def normalize_async_database_url(url: str) -> str:
    """Ensure PostgreSQL URLs use the asyncpg driver."""
    cleaned = url.strip()
    if cleaned.startswith("postgres://"):
        return "postgresql+asyncpg://" + cleaned[len("postgres://") :]
    if cleaned.startswith("postgresql://"):
        return "postgresql+asyncpg://" + cleaned[len("postgresql://") :]
    return cleaned


def redact_database_url(url: str | None) -> str:
    """Return a log-safe database URL with any password redacted."""
    if not url:
        return ""
    try:
        return make_url(url).render_as_string(hide_password=True)
    except Exception:
        return "<redacted-database-url>"


def create_db_engine(url: str) -> AsyncEngine:
    """Create a SQLAlchemy 2.0 AsyncEngine configured for SQLite or PostgreSQL."""
    normalized = normalize_async_database_url(url)
    if normalized.startswith("sqlite"):
        timeout_s = max(1.0, settings.db_busy_timeout_ms / 1000.0)
        busy_timeout_ms = int(settings.db_busy_timeout_ms)
        is_memory = ":memory:" in normalized or "mode=memory" in normalized

        engine = create_async_engine(
            normalized,
            future=True,
            connect_args={"timeout": timeout_s},
        )

        @event.listens_for(engine.sync_engine, "connect")
        def _configure_sqlite(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute(f"PRAGMA busy_timeout = {busy_timeout_ms}")
                if not is_memory:
                    cursor.execute("PRAGMA journal_mode = WAL")
                    cursor.execute("PRAGMA synchronous = NORMAL")
                cursor.execute("PRAGMA foreign_keys = ON")
            finally:
                cursor.close()

        return engine

    return create_async_engine(
        normalized,
        future=True,
        pool_pre_ping=True,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async_sessionmaker bound to the given AsyncEngine."""
    return async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
