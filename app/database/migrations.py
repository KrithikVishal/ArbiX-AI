"""Ordered, transactional SQLite schema migrations for ArbiX AI."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from app.database.connection import DatabaseConnection, datetime_to_utc_text
from app.database.schema import SCHEMA_V1_STATEMENTS, SCHEMA_VERSION_1


@dataclass(frozen=True)
class Migration:
    version: int
    description: str
    apply: Callable[[sqlite3.Connection], None]


def _apply_v1(conn: sqlite3.Connection) -> None:
    for statement in SCHEMA_V1_STATEMENTS:
        conn.execute(statement)


MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version=SCHEMA_VERSION_1,
        description="Initial paper-trading portfolio, execution, order, fill, and ledger schema",
        apply=_apply_v1,
    ),
)


def get_current_schema_version(conn: sqlite3.Connection) -> int:
    """Return the highest applied migration version, or 0 if uninitialized."""
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations';"
    ).fetchone()
    if row is None:
        return 0
    ver_row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations;").fetchone()
    return int(ver_row["v"]) if ver_row and ver_row["v"] is not None else 0


def run_migrations(
    db: DatabaseConnection,
    *,
    migrations: tuple[Migration, ...] = MIGRATIONS,
) -> list[int]:
    """Apply pending migrations in order, rolling back atomically on any failure."""
    applied_now: list[int] = []
    ordered = sorted(migrations, key=lambda m: m.version)

    conn = db.connect()
    current = get_current_schema_version(conn)

    for migration in ordered:
        if migration.version <= current:
            continue
        with db.transaction() as tx:
            migration.apply(tx)
            tx.execute(
                """
                INSERT INTO schema_migrations (version, description, applied_at)
                VALUES (?, ?, ?);
                """,
                (
                    migration.version,
                    migration.description,
                    datetime_to_utc_text(datetime.now(timezone.utc)),
                ),
            )
        applied_now.append(migration.version)
        current = migration.version

    return applied_now
