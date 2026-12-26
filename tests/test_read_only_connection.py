"""Tests for shared UI-agnostic ReadOnlyDatabaseConnection (Milestone 9.1)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from app.dashboard.config import DashboardConfigError
from app.dashboard.data_access import (
    ReadOnlyDatabaseConnection as DashboardReadOnlyConnection,
)
from app.dashboard.data_access import (
    check_sqlite_wal_ro_support as dashboard_check_sqlite_wal_ro_support,
)
from app.database import (
    ReadOnlyDatabaseConnection,
    ReadOnlyDatabaseError,
    check_sqlite_wal_ro_support,
)
from app.database.connection import DatabaseConnection
from app.database.migrations import run_migrations
from app.database.persistence_service import PersistenceService
from app.database.read_only_connection import (
    ReadOnlyDatabaseConnection as DirectReadOnlyConnection,
)
from app.trading.portfolio import PortfolioLedger

T0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)


def _create_wal_db(db_path: Path, portfolio_id: str = "pf-shared") -> DatabaseConnection:
    db = DatabaseConnection(str(db_path))
    run_migrations(db)
    svc = PersistenceService(db)
    ledger = PortfolioLedger(
        portfolio_id,
        {"binance": {"USDT": Decimal("10000")}},
        created_at=T0,
    )
    svc.save_initial_portfolio(ledger)
    return db


def test_shared_export_identity_and_dashboard_inheritance() -> None:
    assert ReadOnlyDatabaseConnection is DirectReadOnlyConnection
    assert issubclass(DashboardReadOnlyConnection, ReadOnlyDatabaseConnection)


def test_shared_connection_reads_uncheckpointed_wal_commits(tmp_path: Path) -> None:
    db_path = tmp_path / "shared_wal.db"
    writer = _create_wal_db(db_path, "pf-1")

    with ReadOnlyDatabaseConnection(db_path) as ro:
        assert not hasattr(ro, "transaction")
        assert ro.is_open is True
        with ro.read_transaction() as conn:
            ids = [r["portfolio_id"] for r in conn.execute("SELECT portfolio_id FROM portfolios ORDER BY portfolio_id")]
        assert ids == ["pf-1"]

        # Concurrent writer commits to WAL without checkpointing.
        svc = PersistenceService(writer)
        svc.save_initial_portfolio(
            PortfolioLedger("pf-2", {"kraken": {"EUR": Decimal("2500")}}, created_at=T0)
        )

        with ro.read_transaction() as conn:
            ids_after = [
                r["portfolio_id"]
                for r in conn.execute("SELECT portfolio_id FROM portfolios ORDER BY portfolio_id")
            ]
        assert ids_after == ["pf-1", "pf-2"]

    assert ro.is_open is False
    writer.close()


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO portfolios (portfolio_id, created_at, updated_at, entry_seq) VALUES ('x', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00', 0);",
        "UPDATE portfolios SET entry_seq = 999 WHERE portfolio_id = 'pf-shared';",
        "DELETE FROM portfolios WHERE portfolio_id = 'pf-shared';",
        "CREATE TABLE evil (id INTEGER PRIMARY KEY);",
    ],
)
def test_shared_connection_rejects_all_writes(tmp_path: Path, sql: str) -> None:
    db_path = tmp_path / "shared_reject.db"
    writer = _create_wal_db(db_path)
    writer.close()

    with ReadOnlyDatabaseConnection(db_path) as ro:
        assert not hasattr(ro, "transaction")
        with ro.read_transaction() as conn:
            with pytest.raises(sqlite3.OperationalError):
                conn.execute(sql)


def test_shared_connection_validation_and_no_creation(tmp_path: Path) -> None:
    missing_file = tmp_path / "missing.db"
    missing_dir_file = tmp_path / "nested_missing" / "arbix.db"

    with pytest.raises(ReadOnlyDatabaseError, match="DATABASE_CONFIG_INVALID"):
        ReadOnlyDatabaseConnection("   ")
    with pytest.raises(ReadOnlyDatabaseError, match="DATABASE_MEMORY_UNSUPPORTED"):
        ReadOnlyDatabaseConnection(":memory:")
    with pytest.raises(ReadOnlyDatabaseError, match="DATABASE_NOT_FOUND"):
        ReadOnlyDatabaseConnection(missing_file)
    assert not missing_file.exists()

    with pytest.raises(ReadOnlyDatabaseError, match="DATABASE_NOT_FOUND"):
        ReadOnlyDatabaseConnection(missing_dir_file)
    assert not missing_dir_file.parent.exists()
    assert not missing_dir_file.exists()


def test_shared_sqlite_version_guard_and_dashboard_translation(tmp_path: Path) -> None:
    assert check_sqlite_wal_ro_support("3.22.0") == (3, 22, 0)
    with pytest.raises(ReadOnlyDatabaseError, match="SQLITE_VERSION_UNSUPPORTED"):
        check_sqlite_wal_ro_support("3.21.9")

    # Dashboard thin wrapper translates ReadOnlyDatabaseError -> DashboardConfigError.
    with pytest.raises(DashboardConfigError, match="SQLITE_VERSION_UNSUPPORTED"):
        dashboard_check_sqlite_wal_ro_support("3.21.9")
    with pytest.raises(DashboardConfigError, match="DATABASE_NOT_FOUND"):
        DashboardReadOnlyConnection(tmp_path / "nope.db")
    with pytest.raises(DashboardConfigError, match="DATABASE_MEMORY_UNSUPPORTED"):
        DashboardReadOnlyConnection(":memory:")


def test_checkpointed_main_db_bytes_unchanged_after_shared_reads(tmp_path: Path) -> None:
    db_path = tmp_path / "stable.db"
    writer = _create_wal_db(db_path, "pf-stable")
    with writer.connect() as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    writer.close()

    before = db_path.read_bytes()
    with ReadOnlyDatabaseConnection(db_path) as ro:
        with ro.read_transaction() as conn:
            row = conn.execute("SELECT portfolio_id FROM portfolios").fetchone()
            assert row["portfolio_id"] == "pf-stable"
    assert db_path.read_bytes() == before
