"""Durable SQLite persistence and recovery layer for ArbiX AI (Milestone 6.3).

Importing this package never creates or opens a database connection.
"""

from app.database.connection import (
    ConcurrencyConflictError,
    DatabaseConnection,
    IdempotencyConflictError,
    PersistenceError,
    RecoveryError,
    datetime_to_utc_text,
    decimal_to_text,
    resolve_sqlite_path,
    text_to_decimal,
    text_to_utc_datetime,
)
from app.database.migrations import (
    MIGRATIONS,
    Migration,
    get_current_schema_version,
    run_migrations,
)
from app.database.persistence_service import PersistenceService
from app.database.read_only_connection import (
    ReadOnlyDatabaseConnection,
    ReadOnlyDatabaseError,
    check_sqlite_wal_ro_support,
)
from app.database.repositories import (
    ExecutionRepository,
    LedgerRepository,
    PortfolioRepository,
    compute_execution_payload_digest,
)
from app.database.schema import SCHEMA_V1_STATEMENTS, SCHEMA_VERSION_1

__all__ = [
    "ConcurrencyConflictError",
    "DatabaseConnection",
    "ExecutionRepository",
    "IdempotencyConflictError",
    "LedgerRepository",
    "MIGRATIONS",
    "Migration",
    "PersistenceError",
    "PersistenceService",
    "PortfolioRepository",
    "ReadOnlyDatabaseConnection",
    "ReadOnlyDatabaseError",
    "RecoveryError",
    "SCHEMA_V1_STATEMENTS",
    "SCHEMA_VERSION_1",
    "check_sqlite_wal_ro_support",
    "compute_execution_payload_digest",
    "datetime_to_utc_text",
    "decimal_to_text",
    "get_current_schema_version",
    "resolve_sqlite_path",
    "run_migrations",
    "text_to_decimal",
    "text_to_utc_datetime",
]
