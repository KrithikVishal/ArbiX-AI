"""SQLite connection management and exact Decimal/UTC serialization helpers."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterator

from app.data.models import _normalize_utc_timestamp
from app.trading.exceptions import PaperTradingError


class PersistenceError(PaperTradingError):
    """Base error for database persistence, migration, or recovery failures."""


class IdempotencyConflictError(PersistenceError):
    """Raised when retrying an execution_id with a conflicting payload."""


class RecoveryError(PersistenceError):
    """Raised when restoring or reconciling a persisted portfolio fails."""


class ConcurrencyConflictError(PersistenceError):
    """Raised when persisting a candidate built from a stale portfolio state."""


def decimal_to_text(value: Decimal) -> str:
    """Serialize a finite Decimal losslessly as exact TEXT."""
    if not isinstance(value, Decimal) or not value.is_finite():
        raise PersistenceError(f"Cannot persist non-finite or non-Decimal value: {value!r}.")
    return str(value)


def text_to_decimal(value: str | None, field_name: str = "value") -> Decimal:
    """Deserialize exact TEXT into a finite Decimal without rounding."""
    if value is None or not isinstance(value, str):
        raise PersistenceError(f"Expected TEXT Decimal for '{field_name}', got {value!r}.")
    try:
        dec = Decimal(value)
    except (InvalidOperation, ValueError) as exc:
        raise PersistenceError(f"Invalid Decimal TEXT '{value}' for '{field_name}'.") from exc
    if not dec.is_finite():
        raise PersistenceError(f"Non-finite Decimal TEXT '{value}' for '{field_name}'.")
    return dec


def datetime_to_utc_text(value: datetime) -> str:
    """Serialize a timezone-aware datetime as normalized UTC ISO-8601 TEXT."""
    dt = _normalize_utc_timestamp(value)
    return dt.isoformat()


def text_to_utc_datetime(value: str | None, field_name: str = "timestamp") -> datetime:
    """Deserialize UTC ISO-8601 TEXT into a timezone-aware UTC datetime."""
    if value is None or not isinstance(value, str):
        raise PersistenceError(f"Expected ISO timestamp TEXT for '{field_name}', got {value!r}.")
    try:
        dt = _normalize_utc_timestamp(value)
    except ValueError as exc:
        raise PersistenceError(f"Invalid UTC timestamp '{value}' for '{field_name}': {exc}") from exc
    return dt.astimezone(timezone.utc)


def resolve_sqlite_path(database_target: str | Path) -> str:
    """Resolve a SQLite URL or filesystem path to a sqlite3 target string."""
    raw = str(database_target).strip()
    if not raw:
        raise PersistenceError("Database path/URL cannot be empty.")
    if raw == ":memory:":
        return ":memory:"
    if raw.startswith("sqlite:///"):
        rest = raw[len("sqlite:///") :]
        if rest == ":memory:":
            return ":memory:"
        return rest
    if raw.startswith("sqlite://"):
        raise PersistenceError(f"Unsupported SQLite URL format: '{raw}'.")
    return raw


class DatabaseConnection:
    """Explicit SQLite connection lifecycle wrapper with WAL and FK enforcement."""

    def __init__(self, database_target: str | Path) -> None:
        self._target = resolve_sqlite_path(database_target)
        self._conn: sqlite3.Connection | None = None

    @property
    def target(self) -> str:
        return self._target

    @property
    def is_open(self) -> bool:
        return self._conn is not None

    def connect(self) -> sqlite3.Connection:
        """Open (or return existing) SQLite connection with strict pragmas."""
        if self._conn is not None:
            return self._conn

        if self._target != ":memory:":
            Path(self._target).parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(
            self._target,
            isolation_level=None,  # Explicit BEGIN/COMMIT/ROLLBACK control
            detect_types=0,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        if self._target != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = FULL;")
        self._conn = conn
        return conn

    def close(self) -> None:
        """Close the underlying SQLite connection cleanly."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "DatabaseConnection":
        self.connect()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute a block inside an explicit SQLite IMMEDIATE transaction.

        Guarantees a safe ROLLBACK attempt if an exception occurs either
        inside the transaction body or during ``COMMIT`` itself.
        """
        conn = self.connect()
        conn.execute("BEGIN IMMEDIATE;")
        try:
            yield conn
            if conn.in_transaction:
                conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    # Preserve the original exception if SQLite already aborted
                    # or cannot execute ROLLBACK cleanly.
                    pass
            raise

    @contextmanager
    def read_transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute reads inside a consistent, read-only SQLite snapshot.

        Uses ``BEGIN;`` (deferred read transaction) rather than ``BEGIN IMMEDIATE``
        so recovery never acquires a write lock or mutates database state.
        """
        conn = self.connect()
        conn.execute("BEGIN;")
        try:
            yield conn
            if conn.in_transaction:
                conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
            raise
