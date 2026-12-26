"""Comprehensive offline tests for Milestone 7.2 portfolio profitability and P&L analytics."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from app.analytics import (
    AnalyticsDataError,
    AnalyticsService,
    PortfolioNotFoundError,
    PortfolioProfitabilityReport,
)
from app.database.connection import DatabaseConnection
from app.database.migrations import run_migrations

BASE_TS = datetime(2026, 7, 1, 12, 0, 0, tzinfo=timezone.utc)


def _setup_db(tmp_path: Path, portfolio_id: str = "pf-pnl") -> tuple[DatabaseConnection, Path]:
    db_path = tmp_path / "analytics_pnl.db"
    db = DatabaseConnection(str(db_path))
    run_migrations(db)
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO portfolios (portfolio_id, created_at, updated_at, entry_seq)
            VALUES (?, ?, ?, ?)
            """,
            (portfolio_id, BASE_TS.isoformat(), BASE_TS.isoformat(), 0),
        )
    return db, db_path


def _insert_execution(
    db: DatabaseConnection,
    *,
    portfolio_id: str = "pf-pnl",
    execution_id: str,
    status: str = "completed",
    outcome: str = "completed",
    started_at: datetime = BASE_TS,
    completed_at: datetime | None = BASE_TS + timedelta(seconds=1),
) -> None:
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO executions (
                portfolio_id, execution_id, opportunity_id, status, outcome,
                has_residual_exposure, started_at, completed_at,
                failure_reasons_json, risk_assessment_json, payload_digest, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                portfolio_id,
                execution_id,
                f"opp-{execution_id}",
                status,
                outcome,
                0,
                started_at.isoformat(),
                completed_at.isoformat() if completed_at is not None else None,
                "[]",
                '{"expected_net_profit": "999.99"}',
                f"digest-{execution_id}",
                started_at.isoformat(),
            ),
        )


def _insert_order_and_fill(
    db: DatabaseConnection,
    *,
    portfolio_id: str = "pf-pnl",
    execution_id: str,
    order_id: str,
    fill_id: str,
    exchange_id: str,
    symbol: str,
    side: str,
    qty: str,
    price: str,
    fee_amount: str,
    fee_currency: str,
    filled_at: datetime = BASE_TS,
) -> None:
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO orders (
                order_id, portfolio_id, execution_id, opportunity_id,
                exchange_id, symbol, side, order_type, requested_quantity,
                status, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                order_id,
                portfolio_id,
                execution_id,
                f"opp-{execution_id}",
                exchange_id,
                symbol,
                side,
                "market",
                qty,
                "filled",
                filled_at.isoformat(),
                filled_at.isoformat(),
            ),
        )
        conn.execute(
            """
            INSERT INTO fills (
                portfolio_id, fill_id, order_id, execution_id,
                exchange_id, symbol, side, filled_quantity,
                fill_price, fee_amount, fee_currency, filled_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                portfolio_id,
                fill_id,
                order_id,
                execution_id,
                exchange_id,
                symbol,
                side,
                qty,
                price,
                fee_amount,
                fee_currency,
                filled_at.isoformat(),
            ),
        )


def _insert_position(
    db: DatabaseConnection,
    *,
    portfolio_id: str = "pf-pnl",
    exchange_id: str,
    symbol: str,
    base_currency: str,
    quote_currency: str,
    quantity: str,
    average_entry_price: str,
    cost_basis: str,
    gross_quantity_acquired: str = "0",
    total_buy_fees_base: str = "0",
    total_buy_fees_quote_equivalent: str = "0",
    untracked_sold_quantity: str = "0",
    realized_pnl: str = "0",
    unrealized_pnl: str | None = None,
    updated_at: datetime = BASE_TS,
) -> None:
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO portfolio_positions (
                portfolio_id, exchange_id, symbol, base_currency, quote_currency,
                quantity, average_entry_price, cost_basis,
                gross_quantity_acquired, total_buy_fees_base,
                total_buy_fees_quote_equivalent, untracked_sold_quantity,
                realized_pnl, unrealized_pnl, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                portfolio_id,
                exchange_id,
                symbol,
                base_currency,
                quote_currency,
                quantity,
                average_entry_price,
                cost_basis,
                gross_quantity_acquired,
                total_buy_fees_base,
                total_buy_fees_quote_equivalent,
                untracked_sold_quantity,
                realized_pnl,
                unrealized_pnl,
                updated_at.isoformat(),
            ),
        )


def test_empty_missing_and_no_completed_trades(tmp_path: Path) -> None:
    db, _ = _setup_db(tmp_path)
    service = AnalyticsService(db)

    with pytest.raises(PortfolioNotFoundError):
        service.get_portfolio_profitability_report("unknown")

    empty = service.get_portfolio_profitability_report("pf-pnl")
    assert isinstance(empty, PortfolioProfitabilityReport)
    assert dict(empty.realized_pnl_by_currency) == {}
    assert dict(empty.fees_by_currency) == {}
    assert empty.positive_pnl_position_count == 0
    assert empty.negative_pnl_position_count == 0
    assert empty.zero_pnl_position_count == 0
    assert empty.tracked_inventory_position_count == 0
    assert empty.untracked_only_position_count == 0
    assert empty.positions == ()
    assert empty.untracked_inventory == ()
    assert empty.unrealized_pnl_available is False
    assert "unavailable" in empty.unrealized_pnl_note.lower()

    # Add a failed execution with no fills and verify expected risk_assessment profit is ignored.
    _insert_execution(db, execution_id="e-fail", status="failed", outcome="failed_no_fills")
    no_trades = service.get_portfolio_profitability_report("pf-pnl")
    assert dict(no_trades.realized_pnl_by_currency) == {}
    assert dict(no_trades.fees_by_currency) == {}


def test_multi_exchange_multi_currency_fees_and_no_double_counting(tmp_path: Path) -> None:
    db, db_path = _setup_db(tmp_path)

    _insert_execution(db, execution_id="e1")
    _insert_execution(db, execution_id="e2", started_at=BASE_TS + timedelta(hours=1))

    # Position 1: binance BTC/USDT — profitable, tracked remaining inventory, base buy fee + quote sell fee
    _insert_position(
        db,
        exchange_id="binance",
        symbol="BTC/USDT",
        base_currency="BTC",
        quote_currency="USDT",
        quantity="0.499",
        average_entry_price="60060.06",
        cost_basis="29970",
        gross_quantity_acquired="1.0",
        total_buy_fees_base="0.001",
        total_buy_fees_quote_equivalent="60",
        realized_pnl="125.50",
        unrealized_pnl=None,
    )
    _insert_order_and_fill(
        db,
        execution_id="e1",
        order_id="o1-buy",
        fill_id="f1-buy",
        exchange_id="binance",
        symbol="BTC/USDT",
        side="buy",
        qty="1.0",
        price="60000",
        fee_amount="0.001",
        fee_currency="BTC",
        filled_at=BASE_TS,
    )
    _insert_order_and_fill(
        db,
        execution_id="e1",
        order_id="o1-sell",
        fill_id="f1-sell",
        exchange_id="binance",
        symbol="BTC/USDT",
        side="sell",
        qty="0.5",
        price="60300",
        fee_amount="30.15",
        fee_currency="USDT",
        filled_at=BASE_TS + timedelta(seconds=5),
    )

    # Position 2: kraken ETH/EUR — loss-making, fully closed tracked inventory, separate quote currency EUR
    _insert_position(
        db,
        exchange_id="kraken",
        symbol="ETH/EUR",
        base_currency="ETH",
        quote_currency="EUR",
        quantity="0",
        average_entry_price="0",
        cost_basis="0",
        gross_quantity_acquired="2.0",
        total_buy_fees_base="0.004",
        total_buy_fees_quote_equivalent="12",
        realized_pnl="-42.25",
        unrealized_pnl=None,
    )
    _insert_order_and_fill(
        db,
        execution_id="e2",
        order_id="o2-buy",
        fill_id="f2-buy",
        exchange_id="kraken",
        symbol="ETH/EUR",
        side="buy",
        qty="2.0",
        price="3000",
        fee_amount="0.004",
        fee_currency="ETH",
        filled_at=BASE_TS + timedelta(hours=1),
    )
    _insert_order_and_fill(
        db,
        execution_id="e2",
        order_id="o2-sell",
        fill_id="f2-sell",
        exchange_id="kraken",
        symbol="ETH/EUR",
        side="sell",
        qty="1.996",
        price="2980",
        fee_amount="11.90",
        fee_currency="EUR",
        filled_at=BASE_TS + timedelta(hours=1, seconds=5),
    )

    # Position 3: kraken SOL/USDT — zero realized P&L with untracked sold inventory only
    _insert_position(
        db,
        exchange_id="kraken",
        symbol="SOL/USDT",
        base_currency="SOL",
        quote_currency="USDT",
        quantity="0",
        average_entry_price="0",
        cost_basis="0",
        untracked_sold_quantity="5.0",
        realized_pnl="0",
        unrealized_pnl=None,
    )

    # Position 4: binance ETH/USDT — remaining tracked inventory AND untracked sold inventory
    _insert_position(
        db,
        exchange_id="binance",
        symbol="ETH/USDT",
        base_currency="ETH",
        quote_currency="USDT",
        quantity="1.0",
        average_entry_price="3100",
        cost_basis="3100",
        gross_quantity_acquired="1.0",
        untracked_sold_quantity="0.25",
        realized_pnl="10.00",
        unrealized_pnl=None,
    )

    before_bytes = db_path.read_bytes()
    rep = AnalyticsService(db).get_portfolio_profitability_report("pf-pnl")

    # Currencies are strictly separated and fees are NEVER subtracted a second time.
    assert dict(rep.realized_pnl_by_currency) == {
        "USDT": Decimal("135.50"),  # 125.50 + 0 + 10.00 (no subtraction of 30.15 USDT fee)
        "EUR": Decimal("-42.25"),   # -42.25 (no subtraction of 11.90 EUR fee)
    }
    assert dict(rep.fees_by_currency) == {
        "BTC": Decimal("0.001"),
        "USDT": Decimal("30.15"),
        "ETH": Decimal("0.004"),
        "EUR": Decimal("11.90"),
    }
    assert dict(rep.buy_fees_by_currency) == {
        "BTC": Decimal("0.001"),
        "ETH": Decimal("0.004"),
    }
    assert dict(rep.sell_fees_by_currency) == {
        "USDT": Decimal("30.15"),
        "EUR": Decimal("11.90"),
    }

    assert rep.positive_pnl_position_count == 2
    assert rep.negative_pnl_position_count == 1
    assert rep.zero_pnl_position_count == 1
    assert rep.tracked_inventory_position_count == 2
    assert rep.untracked_only_position_count == 1
    assert rep.unrealized_pnl_available is False

    # Untracked inventory summary includes both SOL/USDT (untracked only) and ETH/USDT (mixed)
    untracked_by_sym = {(u.exchange_id, u.symbol): u for u in rep.untracked_inventory}
    assert set(untracked_by_sym.keys()) == {("kraken", "SOL/USDT"), ("binance", "ETH/USDT")}
    assert untracked_by_sym[("kraken", "SOL/USDT")].untracked_sold_quantity == Decimal("5.0")
    assert untracked_by_sym[("kraken", "SOL/USDT")].has_tracked_inventory is False
    assert untracked_by_sym[("binance", "ETH/USDT")].untracked_sold_quantity == Decimal("0.25")
    assert untracked_by_sym[("binance", "ETH/USDT")].has_tracked_inventory is True

    # Exchange breakdowns
    ex_map = {e.exchange_id: e for e in rep.by_exchange}
    assert dict(ex_map["binance"].realized_pnl_by_currency) == {"USDT": Decimal("135.50")}
    assert dict(ex_map["binance"].buy_fees_by_currency) == {"BTC": Decimal("0.001")}
    assert dict(ex_map["binance"].sell_fees_by_currency) == {"USDT": Decimal("30.15")}
    assert dict(ex_map["kraken"].realized_pnl_by_currency) == {"EUR": Decimal("-42.25"), "USDT": Decimal("0")}
    assert dict(ex_map["kraken"].buy_fees_by_currency) == {"ETH": Decimal("0.004")}
    assert dict(ex_map["kraken"].sell_fees_by_currency) == {"EUR": Decimal("11.90")}

    # Side fee breakdowns
    side_map = {s.side: s for s in rep.by_side_fees}
    assert side_map["buy"].fill_count == 2
    assert dict(side_map["buy"].fees_by_currency) == {"BTC": Decimal("0.001"), "ETH": Decimal("0.004")}
    assert side_map["sell"].fill_count == 2
    assert dict(side_map["sell"].fees_by_currency) == {"USDT": Decimal("30.15"), "EUR": Decimal("11.90")}

    # Deep immutability checks
    assert isinstance(rep.realized_pnl_by_currency, MappingProxyType)
    assert isinstance(rep.fees_by_currency, MappingProxyType)
    with pytest.raises(TypeError):
        rep.realized_pnl_by_currency["USDT"] = Decimal("0")  # type: ignore[index]
    with pytest.raises(TypeError):
        rep.fees_by_currency["BTC"] = Decimal("0")  # type: ignore[index]
    with pytest.raises(ValidationError):
        rep.positive_pnl_position_count = 99  # type: ignore[misc]

    # Strict read-only check
    assert db_path.read_bytes() == before_bytes


def test_time_filtering_and_utc_normalization(tmp_path: Path) -> None:
    db, _ = _setup_db(tmp_path)
    _insert_execution(db, execution_id="e1")
    _insert_position(
        db,
        exchange_id="binance",
        symbol="BTC/USDT",
        base_currency="BTC",
        quote_currency="USDT",
        quantity="0.5",
        average_entry_price="60000",
        cost_basis="30000",
        realized_pnl="50.00",
    )
    _insert_order_and_fill(
        db,
        execution_id="e1",
        order_id="o1",
        fill_id="f1",
        exchange_id="binance",
        symbol="BTC/USDT",
        side="buy",
        qty="1",
        price="60000",
        fee_amount="0.001",
        fee_currency="BTC",
        filled_at=BASE_TS,
    )
    _insert_order_and_fill(
        db,
        execution_id="e1",
        order_id="o2",
        fill_id="f2",
        exchange_id="binance",
        symbol="BTC/USDT",
        side="sell",
        qty="0.5",
        price="60100",
        fee_amount="15.00",
        fee_currency="USDT",
        filled_at=BASE_TS + timedelta(hours=2),
    )

    ist = timezone(timedelta(hours=5, minutes=30))
    since_ist = (BASE_TS + timedelta(hours=1)).astimezone(ist)
    until_ist = (BASE_TS + timedelta(hours=3)).astimezone(ist)

    service = AnalyticsService(db)
    rep = service.get_portfolio_profitability_report("pf-pnl", since=since_ist, until=until_ist)
    assert rep.period_start == BASE_TS + timedelta(hours=1)
    assert rep.period_end == BASE_TS + timedelta(hours=3)
    # Only the later sell fill fee is inside the window.
    assert dict(rep.fees_by_currency) == {"USDT": Decimal("15.00")}
    assert dict(rep.buy_fees_by_currency) == {}
    assert dict(rep.sell_fees_by_currency) == {"USDT": Decimal("15.00")}
    # Limitation about Schema v1 position snapshots must be explicitly disclosed.
    assert any("fills.filled_at" in note for note in rep.data_limitations)

    with pytest.raises(AnalyticsDataError, match="INVALID_PERIOD"):
        service.get_portfolio_profitability_report(
            "pf-pnl",
            since=BASE_TS + timedelta(hours=2),
            until=BASE_TS + timedelta(hours=1),
        )


def test_invalid_persisted_financial_data_raises_analytics_error(tmp_path: Path) -> None:
    db, _ = _setup_db(tmp_path)
    _insert_execution(db, execution_id="e-bad")
    _insert_position(
        db,
        exchange_id="binance",
        symbol="BTC/USDT",
        base_currency="BTC",
        quote_currency="USDT",
        quantity="-1",
        average_entry_price="60000",
        cost_basis="60000",
        realized_pnl="0",
    )
    with pytest.raises(AnalyticsDataError, match="INVALID_POSITION"):
        AnalyticsService(db).get_portfolio_profitability_report("pf-pnl")

    # Fix position and test invalid fill fee amount.
    with db.transaction() as conn:
        conn.execute("UPDATE portfolio_positions SET quantity = '1' WHERE portfolio_id = 'pf-pnl';")
    _insert_order_and_fill(
        db,
        execution_id="e-bad",
        order_id="o-bad",
        fill_id="f-bad",
        exchange_id="binance",
        symbol="BTC/USDT",
        side="buy",
        qty="1",
        price="60000",
        fee_amount="-0.001",
        fee_currency="BTC",
    )
    with pytest.raises(AnalyticsDataError, match="INVALID_FILL"):
        AnalyticsService(db).get_portfolio_profitability_report("pf-pnl")
