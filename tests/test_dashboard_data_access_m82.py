"""Data-access, read-only, period-guard, and import-boundary tests (Milestone 8.2)."""

from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.analytics.exceptions import AnalyticsDataError, PortfolioNotFoundError
from app.dashboard.data_access import DashboardDataAccess
from app.database.connection import DatabaseConnection
from app.database.migrations import run_migrations
from app.database.persistence_service import PersistenceService
from app.trading.portfolio import PortfolioLedger

T0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)


def _seed_db(db_path: Path) -> None:
    db = DatabaseConnection(str(db_path))
    run_migrations(db)
    svc = PersistenceService(db)
    ledger = PortfolioLedger("pf-m82", {"binance": {"USDT": Decimal("10000")}}, created_at=T0)
    svc.save_initial_portfolio(ledger)
    with db.connect() as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    db.close()


def test_dashboard_has_no_write_path_imports() -> None:
    forbidden = (
        "app.database.persistence_service",
        "app.trading.portfolio",
        "app.trading.session",
        "app.trading.engine",
    )
    for py_file in sorted(Path("app/dashboard").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert not node.module.startswith(bad), f"{py_file} imports {node.module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert not alias.name.startswith(bad), f"{py_file} imports {alias.name}"


def test_data_access_m82_read_only_and_bytes_unchanged(tmp_path: Path) -> None:
    db_path = tmp_path / "m82.db"
    _seed_db(db_path)
    before = db_path.read_bytes()

    with DashboardDataAccess(db_path) as da:
        p = da.get_profitability_report("pf-m82")
        assert p.report.portfolio_id == "pf-m82"
        assert p.retrieved_at_utc.tzinfo == timezone.utc

        e = da.get_execution_performance("pf-m82")
        assert e.report.portfolio_id == "pf-m82"
        assert e.retrieved_at_utc.tzinfo == timezone.utc

        with pytest.raises(PortfolioNotFoundError):
            da.get_profitability_report("missing")
        with pytest.raises(PortfolioNotFoundError):
            da.get_execution_performance("missing")

    assert db_path.read_bytes() == before


def test_defensive_invalid_period_checked_before_analytics_service(tmp_path: Path) -> None:
    db_path = tmp_path / "m82_guard.db"
    _seed_db(db_path)

    with DashboardDataAccess(db_path) as da:
        spy_prof = MagicMock(wraps=da._analytics.get_portfolio_profitability_report)
        spy_exec = MagicMock(wraps=da._analytics.get_execution_performance_report)
        da._analytics.get_portfolio_profitability_report = spy_prof  # type: ignore[method-assign]
        da._analytics.get_execution_performance_report = spy_exec  # type: ignore[method-assign]

        later = T0 + timedelta(hours=2)
        earlier = T0 + timedelta(hours=1)

        with pytest.raises(AnalyticsDataError, match="INVALID_PERIOD"):
            da.get_profitability_report("pf-m82", since=later, until=earlier)
        spy_prof.assert_not_called()

        with pytest.raises(AnalyticsDataError, match="INVALID_PERIOD"):
            da.get_execution_performance("pf-m82", since=later, until=earlier)
        spy_exec.assert_not_called()


def test_data_access_m82_reads_uncheckpointed_wal_frames(tmp_path: Path) -> None:
    """Both M8.2 reports must read committed data from active, uncheckpointed WAL frames."""
    db_path = tmp_path / "m82_wal.db"
    writer_db = DatabaseConnection(str(db_path))
    run_migrations(writer_db)
    svc = PersistenceService(writer_db)
    ledger = PortfolioLedger("pf-wal82", {"binance": {"USDT": Decimal("10000")}}, created_at=T0)
    svc.save_initial_portfolio(ledger)

    # Open read-only adapter BEFORE concurrent WAL commit.
    with DashboardDataAccess(db_path) as da:
        initial_prof = da.get_profitability_report("pf-wal82")
        initial_exec = da.get_execution_performance("pf-wal82")
        assert initial_prof.report.positions == ()
        assert initial_exec.report.rates.total_executions == 0

        # Concurrent writer commits execution + position + fill into WAL (NO checkpoint).
        with writer_db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO executions (
                    portfolio_id, execution_id, opportunity_id, status, outcome,
                    has_residual_exposure, started_at, completed_at,
                    failure_reasons_json, risk_assessment_json, payload_digest, created_at
                ) VALUES ('pf-wal82', 'exec-wal', 'opp-wal', 'completed', 'completed',
                          0, ?, ?, '[]', '{}', 'digest-wal', ?);
                """,
                (T0.isoformat(), (T0 + timedelta(seconds=3)).isoformat(), T0.isoformat()),
            )
            conn.execute(
                """
                INSERT INTO orders (
                    order_id, portfolio_id, execution_id, opportunity_id,
                    exchange_id, symbol, side, order_type, requested_quantity,
                    status, created_at, updated_at
                ) VALUES ('ord-wal', 'pf-wal82', 'exec-wal', 'opp-wal',
                          'binance', 'BTC/USDT', 'buy', 'market', '0.1',
                          'filled', ?, ?);
                """,
                (T0.isoformat(), (T0 + timedelta(seconds=3)).isoformat()),
            )
            conn.execute(
                """
                INSERT INTO fills (
                    portfolio_id, fill_id, order_id, execution_id,
                    exchange_id, symbol, side, filled_quantity,
                    fill_price, fee_amount, fee_currency, filled_at
                ) VALUES ('pf-wal82', 'fill-wal', 'ord-wal', 'exec-wal',
                          'binance', 'BTC/USDT', 'buy', '0.1',
                          '50000', '0.0001', 'BTC', ?);
                """,
                ((T0 + timedelta(seconds=3)).isoformat(),),
            )
            conn.execute(
                """
                INSERT INTO portfolio_positions (
                    portfolio_id, exchange_id, symbol, base_currency, quote_currency,
                    quantity, average_entry_price, cost_basis,
                    gross_quantity_acquired, total_buy_fees_base,
                    total_buy_fees_quote_equivalent, untracked_sold_quantity,
                    realized_pnl, unrealized_pnl, updated_at
                ) VALUES ('pf-wal82', 'binance', 'BTC/USDT', 'BTC', 'USDT',
                          '0.0999', ?, '5000', '0.1', '0.0001', '5', '0', '0', NULL, ?);
                """,
                (str(Decimal("5000") / Decimal("0.0999")), (T0 + timedelta(seconds=3)).isoformat()),
            )

        wal_file = Path(f"{db_path}-wal")
        assert wal_file.exists() and wal_file.stat().st_size > 0

        # Subsequent read-only calls MUST observe the uncheckpointed WAL data.
        after_prof = da.get_profitability_report("pf-wal82")
        assert len(after_prof.report.positions) == 1
        assert dict(after_prof.report.buy_fees_by_currency) == {"BTC": Decimal("0.0001")}

        after_exec = da.get_execution_performance("pf-wal82")
        assert after_exec.report.rates.total_executions == 1
        assert after_exec.report.rates.completed_executions == 1
        assert after_exec.report.total_fills == 1

    writer_db.close()
