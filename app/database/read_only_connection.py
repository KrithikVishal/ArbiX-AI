"""Shared strict read-only SQLite connection adapter (Milestone 9.1).

Reused by both the Streamlit dashboard and the external AI analyst core so
read-only SQLite logic lives in a single UI-agnostic module.

Safety guarantees:
- Opens SQLite via URI ``mode=ro`` with ``uri=True`` (never ``immutable=1``).
- Executes ``PRAGMA query_only = ON`` and ``PRAGMA foreign_keys = ON``.
- Enforces SQLite >= 3.22.0 for safe read-only WAL access.
- Uses deferred ``BEGIN`` / ``COMMIT`` / ``ROLLBACK`` read transactions only.
- Intentionally omits any write-capable ``transaction()`` method.
- Never creates missing database files or parent directories.
- Rejects ``:memory:`` targets.

Note on package imports:
    ``app.database.__init__`` eagerly imports persistence modules (including
    ``PersistenceService``) when resolving ``app.database.read_only_connection``.
    Consumers such as ``app.analyst`` enforce a capability boundary by never
    importing or invoking those write-path symbols and by holding only this
    read-only connection wrapper.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

_MIN_WAL_RO_SQLITE_VERSION: tuple[int, int, int] = (3, 22, 0)


class ReadOnlyDatabaseError(Exception):
    """Raised when opening or validating a read-only SQLite connection fails.

    Intentionally does not inherit from ``PersistenceError`` so callers cannot
    conflate read-only adapter errors with write-path persistence errors.
    """


def _parse_sqlite_version(version_str: str) -> tuple[int, int, int]:
    parts = version_str.strip().split(".")
    nums: list[int] = []
    for part in parts[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def check_sqlite_wal_ro_support(version_str: str | None = None) -> tuple[int, int, int]:
    """Verify runtime SQLite supports read-only WAL access (>= 3.22.0)."""
    raw = version_str if version_str is not None else sqlite3.sqlite_version
    parsed = _parse_sqlite_version(raw)
    if parsed < _MIN_WAL_RO_SQLITE_VERSION:
        raise ReadOnlyDatabaseError(
            f"SQLITE_VERSION_UNSUPPORTED: SQLite {raw} is below the minimum "
            "3.22.0 required for safe read-only WAL database access."
        )
    return parsed


class ReadOnlyDatabaseConnection:
    """Read-only SQLite connection wrapper compatible with ``AnalyticsService``.

    Intentionally omits any ``transaction()`` write method.
    """

    def __init__(self, db_path: str | Path) -> None:
        check_sqlite_wal_ro_support()
        raw_str = str(db_path).strip()
        if not raw_str:
            raise ReadOnlyDatabaseError(
                "DATABASE_CONFIG_INVALID: database path cannot be empty."
            )
        if raw_str == ":memory:":
            raise ReadOnlyDatabaseError(
                "DATABASE_MEMORY_UNSUPPORTED: read-only connection rejects ':memory:'."
            )
        path = Path(raw_str)
        if not path.exists() or not path.is_file():
            raise ReadOnlyDatabaseError(
                f"DATABASE_NOT_FOUND: SQLite database file does not exist at '{path}'."
            )
        self._path = path.resolve()
        self._conn: sqlite3.Connection | None = None

    @property
    def target(self) -> str:
        return str(self._path)

    @property
    def is_open(self) -> bool:
        return self._conn is not None

    def connect(self) -> sqlite3.Connection:
        """Open (or return existing) read-only URI SQLite connection."""
        if self._conn is not None:
            return self._conn
        if not self._path.exists() or not self._path.is_file():
            raise ReadOnlyDatabaseError(
                f"DATABASE_NOT_FOUND: SQLite database file does not exist at '{self._path}'."
            )
        uri = f"{self._path.as_uri()}?mode=ro"
        conn = sqlite3.connect(
            uri,
            uri=True,
            isolation_level=None,
            detect_types=0,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA query_only = ON;")
            conn.execute("PRAGMA foreign_keys = ON;")
        except sqlite3.Error as exc:
            conn.close()
            raise ReadOnlyDatabaseError(
                f"DATABASE_READ_ONLY_INIT_FAILED: cannot open '{self._path}' safely in read-only mode."
            ) from exc
        self._conn = conn
        return conn

    def close(self) -> None:
        """Close the underlying read-only SQLite connection cleanly."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "ReadOnlyDatabaseConnection":
        self.connect()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @contextmanager
    def read_transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute reads inside a deferred SQLite snapshot without write access."""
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
