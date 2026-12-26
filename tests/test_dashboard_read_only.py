"""Read-only SQLite, WAL compatibility, and dashboard config tests (Milestone 8.1)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from app.dashboard.config import DashboardConfigError, load_dashboard_config
from app.dashboard.data_access import (
    DashboardDataAccess,
    ReadOnlyDatabaseConnection,
    check_sqlite_wal_ro_support,
)
from app.database.connection import DatabaseConnection
from app.database.migrations import run_migrations
from app.database.persistence_service import PersistenceService
from app.trading.portfolio import PortfolioLedger

T0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)


def _create_wal_db(db_path: Path, portfolio_id: str = "pf-wal") -> DatabaseConnection:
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


def test_wal_db_readable_and_sees_committed_concurrent_writes(tmp_path: Path) -> None:
    db_path = tmp_path / "wal_test.db"
    writer_db = _create_wal_db(db_path, "pf-1")

    with DashboardDataAccess(db_path) as da:
        assert da.list_portfolio_ids() == ["pf-1"]
        snap1 = da.get_portfolio_overview("pf-1")
        assert snap1.report.portfolio_id == "pf-1"
        assert snap1.retrieved_at_utc.tzinfo == timezone.utc

        # Concurrent writer commits a second portfolio while WAL is active (do not checkpoint).
        svc = PersistenceService(writer_db)
        ledger2 = PortfolioLedger(
            "pf-2",
            {"kraken": {"EUR": Decimal("5000")}},
            created_at=T0,
        )
        svc.save_initial_portfolio(ledger2)

        # Read-only adapter must see the newly committed WAL data (never immutable=1 stale read).
        assert da.list_portfolio_ids() == ["pf-1", "pf-2"]
        snap2 = da.get_portfolio_overview("pf-2")
        assert snap2.report.current_balances[0].currency == "EUR"
        assert snap2.report.current_balances[0].total == Decimal("5000")

    writer_db.close()


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO portfolios (portfolio_id, created_at, updated_at, entry_seq) VALUES ('x', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00', 0);",
        "UPDATE portfolios SET entry_seq = 999 WHERE portfolio_id = 'pf-wal';",
        "DELETE FROM portfolios WHERE portfolio_id = 'pf-wal';",
        "CREATE TABLE evil (id INTEGER PRIMARY KEY);",
    ],
)
def test_read_only_adapter_rejects_all_writes(tmp_path: Path, sql: str) -> None:
    db_path = tmp_path / "ro_reject.db"
    writer_db = _create_wal_db(db_path)
    writer_db.close()

    with ReadOnlyDatabaseConnection(db_path) as ro:
        assert not hasattr(ro, "transaction")
        with ro.read_transaction() as conn:
            with pytest.raises(sqlite3.OperationalError):
                conn.execute(sql)


def test_missing_db_and_missing_parent_dir_not_created(tmp_path: Path) -> None:
    missing_file = tmp_path / "does_not_exist.db"
    missing_dir_file = tmp_path / "nested_missing" / "arbix.db"

    with pytest.raises(DashboardConfigError, match="DATABASE_NOT_FOUND"):
        ReadOnlyDatabaseConnection(missing_file)
    assert not missing_file.exists()

    with pytest.raises(DashboardConfigError, match="DATABASE_NOT_FOUND"):
        ReadOnlyDatabaseConnection(missing_dir_file)
    assert not missing_dir_file.parent.exists()
    assert not missing_dir_file.exists()

    with pytest.raises(DashboardConfigError, match="DATABASE_MEMORY_UNSUPPORTED"):
        load_dashboard_config(database_target="sqlite:///:memory:")


def test_main_db_file_unchanged_after_reads(tmp_path: Path) -> None:
    db_path = tmp_path / "unchanged.db"
    writer_db = _create_wal_db(db_path, "pf-stable")
    # Checkpoint and close writer so main DB holds all committed state before hashing.
    with writer_db.connect() as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    writer_db.close()

    before = db_path.read_bytes()
    with DashboardDataAccess(db_path) as da:
        assert da.list_portfolio_ids() == ["pf-stable"]
        _ = da.get_portfolio_overview("pf-stable")
    assert db_path.read_bytes() == before


def test_load_dashboard_config_reuses_resolve_sqlite_path(tmp_path: Path) -> None:
    db_path = tmp_path / "cfg_test.db"
    writer_db = _create_wal_db(db_path, "pf-cfg")
    writer_db.close()

    cfg = load_dashboard_config(database_target=f"sqlite:///{db_path}")
    assert cfg.trading_mode == "paper"
    assert cfg.db_path == db_path.resolve()
    assert cfg.bind_host == "127.0.0.1"


def test_sqlite_version_below_minimum_rejected() -> None:
    assert check_sqlite_wal_ro_support("3.22.0") == (3, 22, 0)
    assert check_sqlite_wal_ro_support("3.45.1") == (3, 45, 1)
    with pytest.raises(DashboardConfigError, match="SQLITE_VERSION_UNSUPPORTED"):
        check_sqlite_wal_ro_support("3.21.9")
    with pytest.raises(DashboardConfigError, match="SQLITE_VERSION_UNSUPPORTED"):
        check_sqlite_wal_ro_support("3.8.0")
