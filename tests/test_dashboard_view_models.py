"""Portfolio Overview view-model tests (Milestone 8.1)."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.analytics.exceptions import PortfolioNotFoundError
from app.dashboard.data_access import DashboardDataAccess
from app.dashboard.view_models import (
    PortfolioOverviewViewModel,
    build_portfolio_overview_view_model,
)
from app.database.connection import DatabaseConnection
from app.database.migrations import run_migrations
from app.database.persistence_service import PersistenceService
from app.trading.portfolio import PortfolioLedger

T0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)


def test_overview_view_model_exchange_and_currency_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / "vm.db"
    db = DatabaseConnection(str(db_path))
    run_migrations(db)
    svc = PersistenceService(db)
    ledger = PortfolioLedger(
        "pf-vm",
        {
            "binance": {"USDT": Decimal("10000"), "BTC": Decimal("0.5")},
            "kraken": {"EUR": Decimal("2500")},
        },
        created_at=T0,
    )
    svc.save_initial_portfolio(ledger)
    # Seed a position with non-null unrealized_pnl in DB to confirm UI still marks unavailable.
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO portfolio_positions (
                portfolio_id, exchange_id, symbol, base_currency, quote_currency,
                quantity, average_entry_price, cost_basis,
                gross_quantity_acquired, total_buy_fees_base,
                total_buy_fees_quote_equivalent, untracked_sold_quantity,
                realized_pnl, unrealized_pnl, updated_at
            ) VALUES ('pf-vm', 'binance', 'BTC/USDT', 'BTC', 'USDT',
                      '0.5', '60000', '30000', '0.5', '0', '0', '0', '100', '9999', ?);
            """,
            (T0.isoformat(),),
        )
    db.close()

    with DashboardDataAccess(db_path) as da:
        retrieved = da.get_portfolio_overview("pf-vm")

    vm = build_portfolio_overview_view_model(retrieved)
    assert isinstance(vm, PortfolioOverviewViewModel)
    assert vm.portfolio_id == "pf-vm"
    assert vm.retrieved_at_utc.tzinfo == timezone.utc
    assert vm.unrealized_pnl_available is False
    assert "unavailable" in vm.unrealized_pnl_status_text.lower()

    assert [ex.exchange_id for ex in vm.exchanges] == ["binance", "kraken"]
    assert [b.currency for b in vm.exchanges[0].balances] == ["BTC", "USDT"]
    assert vm.exchanges[0].balances[1].total_text == "10,000 USDT"
    assert vm.exchanges[1].balances[0].total_text == "2,500 EUR"

    assert len(vm.positions) == 1
    assert vm.positions[0].quantity_text == "0.5 BTC"
    assert vm.positions[0].average_entry_price_text == "60,000 USDT"
    assert vm.positions[0].unrealized_pnl_available is False
    assert "9,999" not in vm.positions[0].unrealized_pnl_text

    # Immutable view model
    with pytest.raises(ValidationError):
        vm.total_orders = 99  # type: ignore[misc]


def test_overview_empty_and_missing_portfolio(tmp_path: Path) -> None:
    db_path = tmp_path / "vm_empty.db"
    db = DatabaseConnection(str(db_path))
    run_migrations(db)
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO portfolios (portfolio_id, created_at, updated_at, entry_seq) VALUES ('pf-empty', ?, ?, 0);",
            (T0.isoformat(), T0.isoformat()),
        )
    db.close()

    with DashboardDataAccess(db_path) as da:
        vm = build_portfolio_overview_view_model(da.get_portfolio_overview("pf-empty"))
        assert vm.exchanges == ()
        assert vm.positions == ()
        assert vm.total_executions == 0

        with pytest.raises(PortfolioNotFoundError):
            da.get_portfolio_overview("missing")
