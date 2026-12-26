"""Comprehensive offline tests for Milestone 7.3.1 historical balance & movement analytics."""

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
    HistoricalBalanceReport,
    PortfolioNotFoundError,
)
from app.database.connection import DatabaseConnection
from app.database.migrations import run_migrations
from app.database.persistence_service import PersistenceService
from app.risk.models import RiskAssessment
from app.trading.models import PaperExecution, PaperFill, PaperOrder
from app.trading.portfolio import PortfolioLedger

T0 = datetime(2026, 8, 1, 10, 0, 0, tzinfo=timezone.utc)


def _init_db(tmp_path: Path) -> tuple[DatabaseConnection, PersistenceService, Path]:
    db_path = tmp_path / "hist_bal.db"
    db = DatabaseConnection(str(db_path))
    run_migrations(db)
    svc = PersistenceService(db)
    return db, svc, db_path


def _approved_risk(ts: datetime = T0) -> RiskAssessment:
    return RiskAssessment(
        approved=True,
        risk_status="approved",
        rejection_reasons=(),
        evaluated_notional=Decimal("1000"),
        evaluated_net_profit=Decimal("10"),
        evaluated_net_return_percent=Decimal("1"),
        currency="USDT",
        evaluation_timestamp=ts,
    )


def _make_execution(
    execution_id: str,
    *,
    exchange_id: str = "binance",
    symbol: str = "BTC/USDT",
    side: str = "buy",
    order_id: str,
    fill_id: str,
    qty: str,
    price: str,
    fee: str,
    fee_ccy: str,
    started_at: datetime,
    filled_at: datetime | None = None,
) -> PaperExecution:
    f_ts = filled_at if filled_at is not None else started_at
    order = PaperOrder(
        order_id=order_id,
        opportunity_id=f"opp-{execution_id}",
        exchange_id=exchange_id,
        symbol=symbol,
        side=side,  # type: ignore[arg-type]
        order_type="market",
        requested_quantity=Decimal(qty),
        status="filled",
        created_at=started_at,
        updated_at=f_ts,
    )
    fill = PaperFill(
        fill_id=fill_id,
        order_id=order_id,
        exchange_id=exchange_id,
        symbol=symbol,
        side=side,  # type: ignore[arg-type]
        filled_quantity=Decimal(qty),
        fill_price=Decimal(price),
        fee_amount=Decimal(fee),
        fee_currency=fee_ccy,
        filled_at=f_ts,
    )
    return PaperExecution(
        execution_id=execution_id,
        opportunity_id=f"opp-{execution_id}",
        risk_assessment=_approved_risk(started_at),
        orders=(order,),
        fills=(fill,),
        status="completed",
        started_at=started_at,
        completed_at=f_ts,
    )


def _persist_exec(
    svc: PersistenceService,
    live_ledger: PortfolioLedger,
    execution: PaperExecution,
    *,
    timestamp: datetime,
    reserve_params: tuple[Decimal, Decimal] | None = None,
    partial_release: Decimal | None = None,
) -> None:
    cand = PortfolioLedger(live_ledger.portfolio_id, {}, created_at=T0)
    cand.apply_internal_state(live_ledger.export_internal_state())
    if reserve_params is not None:
        est_price, fee_rate = reserve_params
        cand.reserve_for_order(
            execution.orders[0],
            estimated_price=est_price,
            fee_rate=fee_rate,
            execution_id=execution.execution_id,
            timestamp=timestamp,
        )
    if partial_release is not None:
        cand.release_reservation(
            execution.orders[0].order_id,
            execution_id=execution.execution_id,
            timestamp=timestamp + timedelta(seconds=1),
            amount=partial_release,
        )
    cand.settle_execution(execution, timestamp=timestamp + timedelta(seconds=2))
    svc.persist_execution_with_candidate(
        live_ledger=live_ledger,
        candidate_ledger=cand,
        execution=execution,
    )


def _seed_empty_portfolio(db: DatabaseConnection, portfolio_id: str = "pf-empty") -> None:
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO portfolios (portfolio_id, created_at, updated_at, entry_seq) VALUES (?, ?, ?, 0);",
            (portfolio_id, T0.isoformat(), T0.isoformat()),
        )


def _build_standard_portfolio(
    tmp_path: Path,
    portfolio_id: str = "pf-std",
) -> tuple[DatabaseConnection, PersistenceService, Path, PortfolioLedger]:
    db, svc, db_path = _init_db(tmp_path)
    ledger = PortfolioLedger(
        portfolio_id,
        {"binance": {"USDT": Decimal("100000"), "BTC": Decimal("0")}, "kraken": {"USDT": Decimal("50000")}},
        created_at=T0,
    )
    svc.save_initial_portfolio(ledger)
    e1 = _make_execution(
        "exec-1",
        order_id="ord-1",
        fill_id="fill-1",
        symbol="BTC/USDT",
        side="buy",
        qty="1",
        price="60000",
        fee="0.001",
        fee_ccy="BTC",
        started_at=T0 + timedelta(minutes=10),
    )
    e2 = _make_execution(
        "exec-2",
        order_id="ord-2",
        fill_id="fill-2",
        symbol="BTC/USDT",
        side="sell",
        qty="0.5",
        price="62000",
        fee="31",
        fee_ccy="USDT",
        started_at=T0 + timedelta(minutes=20),
    )
    _persist_exec(svc, ledger, e1, timestamp=T0 + timedelta(minutes=10))
    _persist_exec(svc, ledger, e2, timestamp=T0 + timedelta(minutes=20))
    return db, svc, db_path, ledger


# ---------------------------------------------------------------------------
# Baseline, immutability, read-only & empty/zero initial balances
# ---------------------------------------------------------------------------


def test_empty_and_missing_portfolio(tmp_path: Path) -> None:
    db, _, db_path = _init_db(tmp_path)
    _seed_empty_portfolio(db)
    analytics = AnalyticsService(db)

    with pytest.raises(PortfolioNotFoundError):
        analytics.get_historical_balance_report("missing")

    before = db_path.read_bytes()
    rep = analytics.get_historical_balance_report("pf-empty")
    assert isinstance(rep, HistoricalBalanceReport)
    assert rep.total_ledger_entries_replayed == 0
    assert rep.period_ledger_entries == 0
    assert rep.timestamps_monotonic is True
    assert rep.reconciliation.reconciled is True
    assert rep.reconciliation.mismatched_pairs == 0
    assert rep.reconciliation.issues == ()
    assert rep.movements_by_currency == ()
    assert rep.exchange_histories == ()
    assert db_path.read_bytes() == before


def test_standard_portfolio_reconciles_and_is_deeply_immutable(tmp_path: Path) -> None:
    db, _, db_path, _ = _build_standard_portfolio(tmp_path)
    before = db_path.read_bytes()

    rep = AnalyticsService(db).get_historical_balance_report("pf-std")
    assert rep.reconciliation.reconciled is True
    assert rep.reconciliation.initial_balances_matched is True
    assert rep.reconciliation.entry_seq_matched is True
    assert rep.reconciliation.reservations_matched is True
    assert rep.reconciliation.fill_ledger_matched is True
    assert rep.reconciliation.realized_pnl_adjustments_matched is True
    assert rep.reconciliation.mismatched_pairs == 0
    assert rep.reconciliation.issues == ()

    # Same-currency portfolio-wide USDT aggregation (binance 100k + kraken 50k)
    assert dict(rep.initial_allocations_by_currency) == {"USDT": Decimal("150000"), "BTC": Decimal("0")}
    assert dict(rep.initial_allocations_by_exchange_currency) == {
        "binance:BTC": Decimal("0"),
        "binance:USDT": Decimal("100000"),
        "kraken:USDT": Decimal("50000"),
    }

    mv_by_ccy = {m.currency: m for m in rep.movements_by_currency}
    usdt = mv_by_ccy["USDT"]
    assert usdt.opening_total == Decimal("0")
    assert usdt.initial_allocations_in_period == Decimal("150000")
    assert usdt.trade_debits == Decimal("-60000")
    assert usdt.trade_credits == Decimal("31000")
    assert usdt.fees == Decimal("-31")
    assert usdt.net_trade_balance_movement == Decimal("-29031")
    assert usdt.opening_total + usdt.initial_allocations_in_period + usdt.net_trade_balance_movement == usdt.closing_total
    assert usdt.net_balance_change == usdt.closing_total - usdt.opening_total
    # Realized P&L memo is non-zero and does NOT alter balance equation
    assert usdt.realized_pnl_memo > Decimal("0")

    btc = mv_by_ccy["BTC"]
    assert btc.trade_credits == Decimal("1")
    assert btc.trade_debits == Decimal("-0.5")
    assert btc.fees == Decimal("-0.001")
    assert btc.closing_total == Decimal("0.499")

    # Deep immutability checks
    assert isinstance(rep.initial_allocations_by_currency, MappingProxyType)
    with pytest.raises(TypeError):
        rep.initial_allocations_by_currency["USDT"] = Decimal("0")  # type: ignore[index]
    with pytest.raises(ValidationError):
        rep.entry_seq = 999  # type: ignore[misc]

    # DB unchanged byte-for-byte
    assert db_path.read_bytes() == before


# ---------------------------------------------------------------------------
# Time-window semantics, empty windows & non-monotonic timestamps
# ---------------------------------------------------------------------------


def test_time_windows_empty_windows_and_non_utc_offsets(tmp_path: Path) -> None:
    db, _, _, _ = _build_standard_portfolio(tmp_path)
    analytics = AnalyticsService(db)
    ist = timezone(timedelta(hours=5, minutes=30))

    # Window covering only exec-2 (T0 + 15m .. T0 + 25m)
    w = analytics.get_historical_balance_report(
        "pf-std",
        since=(T0 + timedelta(minutes=15)).astimezone(ist),
        until=(T0 + timedelta(minutes=25)).astimezone(ist),
    )
    assert w.period_start == T0 + timedelta(minutes=15)
    assert w.period_end == T0 + timedelta(minutes=25)
    usdt = {m.currency: m for m in w.movements_by_currency}["USDT"]
    assert usdt.initial_allocations_in_period == Decimal("0")
    assert usdt.opening_total == Decimal("90000")  # 100k + 50k - 60k
    assert usdt.closing_total == Decimal("120969")  # 90k + 31k - 31
    assert usdt.net_trade_balance_movement == Decimal("30969")
    assert usdt.opening_total + usdt.initial_allocations_in_period + usdt.net_trade_balance_movement == usdt.closing_total

    # Empty window 1: since after final event
    after = analytics.get_historical_balance_report("pf-std", since=T0 + timedelta(hours=1))
    assert after.period_ledger_entries == 0
    for m in after.movements_by_currency:
        assert m.closing_total == m.opening_total
        assert m.net_trade_balance_movement == Decimal("0")
        assert m.initial_allocations_in_period == Decimal("0")
        assert m.trade_movement_event_count == 0
        assert m.reservation_event_count == 0
    assert all(h.snapshots == () for h in after.exchange_histories)

    # Empty window 2: until before first event
    before = analytics.get_historical_balance_report("pf-std", until=T0 - timedelta(minutes=5))
    assert before.period_ledger_entries == 0
    for m in before.movements_by_currency:
        assert m.opening_total == Decimal("0")
        assert m.closing_total == Decimal("0")

    # Empty window 3: strictly between two events
    between = analytics.get_historical_balance_report(
        "pf-std",
        since=T0 + timedelta(minutes=12),
        until=T0 + timedelta(minutes=18),
    )
    assert between.period_ledger_entries == 0
    b_usdt = {m.currency: m for m in between.movements_by_currency}["USDT"]
    assert b_usdt.opening_total == Decimal("90000")
    assert b_usdt.closing_total == Decimal("90000")

    # Inverted period
    with pytest.raises(AnalyticsDataError, match="INVALID_PERIOD"):
        analytics.get_historical_balance_report(
            "pf-std",
            since=T0 + timedelta(minutes=30),
            until=T0 + timedelta(minutes=10),
        )


def test_non_monotonic_timestamps_rejected_when_windowed_allowed_full_history(
    tmp_path: Path,
) -> None:
    db, _, _, _ = _build_standard_portfolio(tmp_path)
    # Make entry seq_index=2 timestamp earlier than entry seq_index=1
    with db.transaction() as conn:
        conn.execute(
            "UPDATE ledger_entries SET timestamp = ? WHERE portfolio_id = 'pf-std' AND seq_index = 2;",
            ((T0 - timedelta(minutes=1)).isoformat(),),
        )

    analytics = AnalyticsService(db)
    # Full history succeeds with warning
    full = analytics.get_historical_balance_report("pf-std")
    assert full.timestamps_monotonic is False
    assert any("non-monotonic" in note.lower() for note in full.data_limitations)

    # Windowed query raises NON_MONOTONIC_LEDGER_TIMESTAMPS with immutable details
    with pytest.raises(AnalyticsDataError, match="NON_MONOTONIC_LEDGER_TIMESTAMPS") as exc_info:
        analytics.get_historical_balance_report("pf-std", since=T0)
    assert isinstance(exc_info.value.details, MappingProxyType)
    assert "seq_index" in exc_info.value.details


# ---------------------------------------------------------------------------
# Buy-fill fee validation & zero-fee buy/sell signatures
# ---------------------------------------------------------------------------


def test_zero_fee_buy_and_sell_and_large_quote_sell_fee_accepted(tmp_path: Path) -> None:
    db, svc, _ = _init_db(tmp_path)
    ledger = PortfolioLedger("pf-fees", {"binance": {"USDT": Decimal("10000")}}, created_at=T0)
    svc.save_initial_portfolio(ledger)
    e_buy = _make_execution(
        "eb",
        order_id="ob",
        fill_id="fb",
        side="buy",
        qty="0.1",
        price="50000",
        fee="0",
        fee_ccy="BTC",
        started_at=T0 + timedelta(minutes=1),
    )
    e_sell = _make_execution(
        "es",
        order_id="os",
        fill_id="fs",
        side="sell",
        qty="0.1",
        price="50000",
        fee="5",  # > filled_quantity (0.1) numerically, valid because quote currency!
        fee_ccy="USDT",
        started_at=T0 + timedelta(minutes=2),
    )
    _persist_exec(svc, ledger, e_buy, timestamp=T0 + timedelta(minutes=1))
    _persist_exec(svc, ledger, e_sell, timestamp=T0 + timedelta(minutes=2))

    rep = AnalyticsService(db).get_historical_balance_report("pf-fees")
    assert rep.reconciliation.reconciled is True
    # Only the sell fee exists (no buy fee entry)
    assert {m.currency: m.fees for m in rep.movements_by_currency} == {
        "BTC": Decimal("0"),
        "USDT": Decimal("-5"),
    }


@pytest.mark.parametrize("bad_fee", ["1", "1.5"])
def test_buy_fee_gte_filled_quantity_rejected_with_details(tmp_path: Path, bad_fee: str) -> None:
    db, svc, _ = _init_db(tmp_path)
    ledger = PortfolioLedger("pf-bfee", {"binance": {"USDT": Decimal("100000")}}, created_at=T0)
    svc.save_initial_portfolio(ledger)
    e_buy = _make_execution(
        "eb",
        order_id="ob",
        fill_id="fb",
        side="buy",
        qty="1",
        price="50000",
        fee="0.001",
        fee_ccy="BTC",
        started_at=T0 + timedelta(minutes=1),
    )
    _persist_exec(svc, ledger, e_buy, timestamp=T0 + timedelta(minutes=1))

    with db.transaction() as conn:
        conn.execute(
            "UPDATE fills SET fee_amount = ? WHERE fill_id = 'fb';",
            (bad_fee,),
        )

    with pytest.raises(AnalyticsDataError, match="INVALID_FILL") as exc_info:
        AnalyticsService(db).get_historical_balance_report("pf-bfee")
    d = exc_info.value.details
    assert d["fill_id"] == "fb"
    assert d["filled_quantity"] == "1"
    assert d["fee_amount"] == bad_fee


# ---------------------------------------------------------------------------
# Canonical (executions.rowid ASC, fills.rowid ASC) settlement ordering
# ---------------------------------------------------------------------------


def test_canonical_rowid_order_when_timestamps_and_ids_disagree(tmp_path: Path) -> None:
    db, svc, _ = _init_db(tmp_path)
    ledger = PortfolioLedger("pf-order", {"binance": {"USDT": Decimal("200000")}}, created_at=T0)
    svc.save_initial_portfolio(ledger)
    # Inserted first (lower rowid), even though fill_id='z-fill' and started_at is LATER
    e1 = _make_execution(
        "exec-z",
        order_id="ord-z",
        fill_id="z-fill",
        side="buy",
        qty="1",
        price="40000",
        fee="0",
        fee_ccy="BTC",
        started_at=T0 + timedelta(hours=5),
    )
    # Inserted second (higher rowid), even though fill_id='a-fill' and started_at is EARLIER
    e2 = _make_execution(
        "exec-a",
        order_id="ord-a",
        fill_id="a-fill",
        side="sell",
        qty="1",
        price="50000",
        fee="0",
        fee_ccy="USDT",
        started_at=T0 + timedelta(minutes=1),
    )
    _persist_exec(svc, ledger, e1, timestamp=T0 + timedelta(minutes=1))
    _persist_exec(svc, ledger, e2, timestamp=T0 + timedelta(minutes=2))

    rep = AnalyticsService(db).get_historical_balance_report("pf-order")
    assert rep.reconciliation.realized_pnl_adjustments_matched is True
    usdt = {m.currency: m for m in rep.movements_by_currency}["USDT"]
    assert usdt.realized_pnl_memo == Decimal("10000")


# ---------------------------------------------------------------------------
# Compensating corruption, unexpected fill_id entry, missing/dup fill, order mismatch
# ---------------------------------------------------------------------------


def test_compensating_ledger_corruption_and_unexpected_fill_id_rejected(tmp_path: Path) -> None:
    db, _, _, _ = _build_standard_portfolio(tmp_path / "c1")
    # Alter trade_debit and trade_credit on exec-1/exec-2 by -10/+10 -> final balances still match!
    with db.transaction() as conn:
        conn.execute(
            "UPDATE ledger_entries SET amount = '-60010' "
            "WHERE portfolio_id = 'pf-std' AND entry_type = 'trade_debit' AND fill_id = 'fill-1';"
        )
        conn.execute(
            "UPDATE ledger_entries SET amount = '31010' "
            "WHERE portfolio_id = 'pf-std' AND entry_type = 'trade_credit' AND fill_id = 'fill-2';"
        )
    with pytest.raises(AnalyticsDataError, match="FILL_LEDGER_MISMATCH"):
        AnalyticsService(db).get_historical_balance_report("pf-std")

    # Stamp fill_id onto an initial_balance entry -> rejected!
    db2, _, _, _ = _build_standard_portfolio(tmp_path / "c2")
    with db2.transaction() as conn:
        conn.execute(
            "UPDATE ledger_entries SET fill_id = 'fill-1' "
            "WHERE portfolio_id = 'pf-std' AND entry_type = 'initial_balance' AND currency = 'USDT' AND exchange_id = 'binance';"
        )
    with pytest.raises(AnalyticsDataError, match="FILL_LEDGER_MISMATCH"):
        AnalyticsService(db2).get_historical_balance_report("pf-std")


def test_missing_or_cross_portfolio_execution_and_order_attribution_rejected(
    tmp_path: Path,
) -> None:
    import sqlite3

    db, _, db_path, _ = _build_standard_portfolio(tmp_path / "m1")
    _seed_empty_portfolio(db, "pf-other")
    # Use a separate connection outside BEGIN so PRAGMA foreign_keys = OFF takes effect
    raw_conn = sqlite3.connect(str(db_path))
    try:
        raw_conn.execute("PRAGMA foreign_keys = OFF;")
        raw_conn.execute("UPDATE fills SET execution_id = 'no-such-exec' WHERE fill_id = 'fill-1';")
        raw_conn.commit()
    finally:
        raw_conn.close()
    with pytest.raises(AnalyticsDataError, match="FILL_EXECUTION_MISMATCH"):
        AnalyticsService(db).get_historical_balance_report("pf-std")

    # Wrong fill symbol vs order
    db2, _, _, _ = _build_standard_portfolio(tmp_path / "m2")
    with db2.transaction() as conn:
        conn.execute("UPDATE fills SET symbol = 'ETH/USDT' WHERE fill_id = 'fill-1';")
    with pytest.raises(AnalyticsDataError, match="FILL_ORDER_MISMATCH"):
        AnalyticsService(db2).get_historical_balance_report("pf-std")

    # Wrong fill exchange_id vs order
    db3, _, _, _ = _build_standard_portfolio(tmp_path / "m3")
    with db3.transaction() as conn:
        conn.execute("UPDATE fills SET exchange_id = 'kraken' WHERE fill_id = 'fill-1';")
    with pytest.raises(AnalyticsDataError, match="FILL_ORDER_MISMATCH"):
        AnalyticsService(db3).get_historical_balance_report("pf-std")

    # Wrong fill side vs order
    db4, _, _, _ = _build_standard_portfolio(tmp_path / "m4")
    with db4.transaction() as conn:
        conn.execute("UPDATE fills SET side = 'sell' WHERE fill_id = 'fill-1';")
    with pytest.raises(AnalyticsDataError, match="FILL_ORDER_MISMATCH"):
        AnalyticsService(db4).get_historical_balance_report("pf-std")


def test_untracked_sell_expects_no_realized_pnl_adjustment(tmp_path: Path) -> None:
    db, svc, _ = _init_db(tmp_path)
    ledger = PortfolioLedger("pf-untr", {"binance": {"BTC": Decimal("2"), "USDT": Decimal("0")}}, created_at=T0)
    svc.save_initial_portfolio(ledger)
    e_sell = _make_execution(
        "es",
        order_id="os",
        fill_id="fs",
        side="sell",
        qty="1",
        price="50000",
        fee="50",
        fee_ccy="USDT",
        started_at=T0 + timedelta(minutes=1),
    )
    _persist_exec(svc, ledger, e_sell, timestamp=T0 + timedelta(minutes=1))

    rep = AnalyticsService(db).get_historical_balance_report("pf-untr")
    assert rep.reconciliation.realized_pnl_adjustments_matched is True
    assert {m.currency: m.realized_pnl_memo for m in rep.movements_by_currency}["USDT"] == Decimal("0")


# ---------------------------------------------------------------------------
# Reservations, partial releases, attribution & duplicate raw keys
# ---------------------------------------------------------------------------


def test_reservations_partial_release_and_corruption_checks(tmp_path: Path) -> None:
    db, svc, _ = _init_db(tmp_path)
    ledger = PortfolioLedger("pf-res", {"binance": {"USDT": Decimal("100000")}}, created_at=T0)
    svc.save_initial_portfolio(ledger)
    e1 = _make_execution(
        "exec-r1",
        order_id="ord-r1",
        fill_id="fill-r1",
        side="buy",
        qty="1",
        price="50000",
        fee="0",
        fee_ccy="BTC",
        started_at=T0 + timedelta(minutes=1),
    )
    _persist_exec(
        svc,
        ledger,
        e1,
        timestamp=T0 + timedelta(minutes=1),
        reserve_params=(Decimal("50000"), Decimal("0")),
        partial_release=Decimal("20000"),
    )

    rep = AnalyticsService(db).get_historical_balance_report("pf-res")
    assert rep.reconciliation.reservations_matched is True
    usdt = {m.currency: m for m in rep.movements_by_currency}["USDT"]
    assert usdt.total_reserved_delta == Decimal("50000")
    assert usdt.total_released_delta == Decimal("50000")
    assert usdt.net_trade_balance_movement == Decimal("-50000")

    # Tamper reserve currency to wrong side currency (BTC instead of USDT)
    with db.transaction() as conn:
        conn.execute(
            "UPDATE ledger_entries SET currency = 'BTC' "
            "WHERE portfolio_id = 'pf-res' AND entry_type = 'reserve';"
        )
    with pytest.raises(AnalyticsDataError, match="RESERVATION_ORDER_MISMATCH"):
        AnalyticsService(db).get_historical_balance_report("pf-res")


def test_duplicate_raw_initial_balance_and_tampered_balance_rejected(tmp_path: Path) -> None:
    db, _, _, _ = _build_standard_portfolio(tmp_path / "d1")
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO portfolio_initial_balances (portfolio_id, exchange_id, currency, amount) "
            "VALUES ('pf-std', 'Binance', 'USDT', '1');"
        )
    with pytest.raises(AnalyticsDataError, match="INVALID_INITIAL_BALANCE"):
        AnalyticsService(db).get_historical_balance_report("pf-std")

    db2, _, _, _ = _build_standard_portfolio(tmp_path / "d2")
    with db2.transaction() as conn:
        conn.execute(
            "UPDATE portfolio_balances SET total = '999999', available = '999999' "
            "WHERE portfolio_id = 'pf-std' AND exchange_id = 'binance' AND currency = 'USDT';"
        )
    with pytest.raises(AnalyticsDataError, match="BALANCE_RECONCILIATION_FAILED") as exc_info:
        AnalyticsService(db2).get_historical_balance_report("pf-std")
    assert "binance:USDT" in exc_info.value.details["balance_keys"]


# ---------------------------------------------------------------------------
# Milestone 7.3.1.1 — Deep immutability & integrity test hardening
# ---------------------------------------------------------------------------


def test_analytics_data_error_details_deeply_immutable() -> None:
    inner_map = {"diff": Decimal("-10.50"), "count": 2}
    inner_list = ["fill-1", {"nested_key": "value"}]
    inner_set = {"binance:USDT", "kraken:BTC"}
    raw_details = {
        "flag": True,
        "missing": None,
        "code": "TEST_CODE",
        "map": inner_map,
        "items": inner_list,
        "keys": inner_set,
    }
    exc = AnalyticsDataError("boom", details=raw_details)

    # Outer mapping immutable
    assert isinstance(exc.details, MappingProxyType)
    with pytest.raises(TypeError):
        exc.details["extra"] = "nope"  # type: ignore[index]

    # Nested mapping immutable
    assert isinstance(exc.details["map"], MappingProxyType)
    with pytest.raises(TypeError):
        exc.details["map"]["diff"] = Decimal("0")

    # Nested list frozen to tuple (including nested dict inside list)
    assert isinstance(exc.details["items"], tuple)
    assert isinstance(exc.details["items"][1], MappingProxyType)
    with pytest.raises(TypeError):
        exc.details["items"][1]["nested_key"] = "mutated"

    # Nested set frozen to frozenset
    assert isinstance(exc.details["keys"], frozenset)

    # Immutable scalars preserved
    assert exc.details["flag"] is True
    assert exc.details["missing"] is None
    assert exc.details["code"] == "TEST_CODE"
    assert exc.details["map"]["diff"] == Decimal("-10.50")
    assert exc.details["map"]["count"] == 2

    # Mutating original caller containers does NOT affect exception details
    raw_details["code"] = "CHANGED"
    inner_map["diff"] = Decimal("999")
    inner_list.append("new-item")
    inner_set.add("coinbase:ETH")
    assert exc.details["code"] == "TEST_CODE"
    assert exc.details["map"]["diff"] == Decimal("-10.50")
    assert len(exc.details["items"]) == 2
    assert "coinbase:ETH" not in exc.details["keys"]


def test_canonical_fill_order_within_single_execution_uses_fills_rowid(tmp_path: Path) -> None:
    """Case A: Multiple fills in one execution with timestamps/IDs disagreeing with insertion order."""
    db, svc, _ = _init_db(tmp_path)
    ledger = PortfolioLedger("pf-mfill", {"binance": {"USDT": Decimal("200000")}}, created_at=T0)
    svc.save_initial_portfolio(ledger)

    # Order 1 (buy) & Order 2 (sell) in the SAME execution.
    # Fill 1 (inserted first, lower rowid): fill_id='z-buy', filled_at LATER than sell!
    # Fill 2 (inserted second, higher rowid): fill_id='a-sell', filled_at EARLIER than buy!
    t_buy = T0 + timedelta(minutes=10)
    t_sell = T0 + timedelta(minutes=2)
    o_buy = PaperOrder(
        order_id="o-buy",
        opportunity_id="opp-multi",
        exchange_id="binance",
        symbol="BTC/USDT",
        side="buy",
        order_type="market",
        requested_quantity=Decimal("1"),
        status="filled",
        created_at=T0 + timedelta(minutes=1),
        updated_at=t_buy,
    )
    o_sell = PaperOrder(
        order_id="o-sell",
        opportunity_id="opp-multi",
        exchange_id="binance",
        symbol="BTC/USDT",
        side="sell",
        order_type="market",
        requested_quantity=Decimal("1"),
        status="filled",
        created_at=T0 + timedelta(minutes=1),
        updated_at=t_buy,
    )
    f_buy = PaperFill(
        fill_id="z-buy",
        order_id="o-buy",
        exchange_id="binance",
        symbol="BTC/USDT",
        side="buy",
        filled_quantity=Decimal("1"),
        fill_price=Decimal("40000"),
        fee_amount=Decimal("0"),
        fee_currency="BTC",
        filled_at=t_buy,
    )
    f_sell = PaperFill(
        fill_id="a-sell",
        order_id="o-sell",
        exchange_id="binance",
        symbol="BTC/USDT",
        side="sell",
        filled_quantity=Decimal("1"),
        fill_price=Decimal("55000"),
        fee_amount=Decimal("0"),
        fee_currency="USDT",
        filled_at=t_sell,
    )
    exec_multi = PaperExecution(
        execution_id="exec-multi",
        opportunity_id="opp-multi",
        risk_assessment=_approved_risk(T0 + timedelta(minutes=1)),
        orders=(o_buy, o_sell),
        fills=(f_buy, f_sell),
        status="completed",
        started_at=T0 + timedelta(minutes=1),
        completed_at=t_buy,
    )
    _persist_exec(svc, ledger, exec_multi, timestamp=T0 + timedelta(minutes=1))

    rep = AnalyticsService(db).get_historical_balance_report("pf-mfill")
    assert rep.reconciliation.reconciled is True
    assert rep.reconciliation.realized_pnl_adjustments_matched is True
    usdt = {m.currency: m for m in rep.movements_by_currency}["USDT"]
    assert usdt.realized_pnl_memo == Decimal("15000")


def test_cross_portfolio_existing_execution_reference_rejected(tmp_path: Path) -> None:
    """Case B: Fill in target portfolio referencing an actual execution in another portfolio."""
    import sqlite3

    db, svc, db_path, _ = _build_standard_portfolio(tmp_path)
    other_ledger = PortfolioLedger("pf-other", {"binance": {"USDT": Decimal("100000")}}, created_at=T0)
    svc.save_initial_portfolio(other_ledger)
    foreign_exec = _make_execution(
        "exec-foreign",
        order_id="ord-foreign",
        fill_id="fill-foreign",
        side="buy",
        qty="0.1",
        price="50000",
        fee="0",
        fee_ccy="BTC",
        started_at=T0 + timedelta(minutes=5),
    )
    _persist_exec(svc, other_ledger, foreign_exec, timestamp=T0 + timedelta(minutes=5))

    raw_conn = sqlite3.connect(str(db_path))
    try:
        raw_conn.execute("PRAGMA foreign_keys = OFF;")
        raw_conn.execute("UPDATE fills SET execution_id = 'exec-foreign' WHERE fill_id = 'fill-1';")
        raw_conn.commit()
    finally:
        raw_conn.close()

    with pytest.raises(AnalyticsDataError, match="FILL_EXECUTION_MISMATCH") as exc_info:
        AnalyticsService(db).get_historical_balance_report("pf-std")
    assert "fill-1" in exc_info.value.details["fill_ids"]


@pytest.mark.parametrize(
    "case",
    [
        "debit_amount",
        "credit_amount",
        "fee_amount",
        "fee_currency",
        "missing_fee_entry",
        "unexpected_fee_for_zero_fee_fill",
    ],
)
def test_exact_trade_ledger_signature_corruptions(tmp_path: Path, case: str) -> None:
    """Case C: Independent corruptions of trade debit, credit, and fee ledger signatures."""
    if case == "unexpected_fee_for_zero_fee_fill":
        db, svc, _ = _init_db(tmp_path / case)
        ledger = PortfolioLedger("pf-zf", {"binance": {"USDT": Decimal("100000")}}, created_at=T0)
        svc.save_initial_portfolio(ledger)
        e_zf = _make_execution(
            "exec-zf",
            order_id="ord-zf",
            fill_id="fill-zf",
            side="buy",
            qty="1",
            price="50000",
            fee="0",
            fee_ccy="BTC",
            started_at=T0 + timedelta(minutes=1),
        )
        _persist_exec(svc, ledger, e_zf, timestamp=T0 + timedelta(minutes=1))
        # Append an unexpected fee entry for fill-zf and keep entry_seq in sync
        with db.transaction() as conn:
            next_seq = conn.execute(
                "SELECT entry_seq FROM portfolios WHERE portfolio_id = 'pf-zf';"
            ).fetchone()["entry_seq"]
            conn.execute(
                """
                INSERT INTO ledger_entries (
                    entry_id, portfolio_id, seq_index, execution_id, order_id, fill_id,
                    exchange_id, currency, entry_type, amount, timestamp, description
                ) VALUES (?, 'pf-zf', ?, 'exec-zf', 'ord-zf', 'fill-zf',
                          'binance', 'BTC', 'fee', '-0.001', ?, 'bogus fee');
                """,
                (f"pf-zf-entry-{next_seq + 1}", next_seq, (T0 + timedelta(minutes=1)).isoformat()),
            )
            conn.execute("UPDATE portfolios SET entry_seq = ? WHERE portfolio_id = 'pf-zf';", (next_seq + 1,))
        with pytest.raises(AnalyticsDataError, match="FILL_LEDGER_MISMATCH"):
            AnalyticsService(db).get_historical_balance_report("pf-zf")
        return

    db, _, _, _ = _build_standard_portfolio(tmp_path / case)
    with db.transaction() as conn:
        if case == "debit_amount":
            conn.execute(
                "UPDATE ledger_entries SET amount = '-59999' "
                "WHERE portfolio_id = 'pf-std' AND entry_type = 'trade_debit' AND fill_id = 'fill-1';"
            )
        elif case == "credit_amount":
            conn.execute(
                "UPDATE ledger_entries SET amount = '1.1' "
                "WHERE portfolio_id = 'pf-std' AND entry_type = 'trade_credit' AND fill_id = 'fill-1';"
            )
        elif case == "fee_amount":
            conn.execute(
                "UPDATE ledger_entries SET amount = '-0.002' "
                "WHERE portfolio_id = 'pf-std' AND entry_type = 'fee' AND fill_id = 'fill-1';"
            )
        elif case == "fee_currency":
            conn.execute(
                "UPDATE ledger_entries SET currency = 'USDT' "
                "WHERE portfolio_id = 'pf-std' AND entry_type = 'fee' AND fill_id = 'fill-1';"
            )
        elif case == "missing_fee_entry":
            # Delete fee entry and reindex seq_index + entry_id + entry_seq cleanly
            conn.execute(
                "DELETE FROM ledger_entries WHERE portfolio_id = 'pf-std' AND entry_type = 'fee' AND fill_id = 'fill-1';"
            )
            rows = conn.execute(
                "SELECT entry_id FROM ledger_entries WHERE portfolio_id = 'pf-std' ORDER BY seq_index ASC;"
            ).fetchall()
            for i, r in enumerate(rows):
                conn.execute(
                    "UPDATE ledger_entries SET seq_index = ?, entry_id = ? WHERE entry_id = ?;",
                    (i, f"pf-std-entry-tmp-{i + 1}", r["entry_id"]),
                )
            for i in range(len(rows)):
                conn.execute(
                    "UPDATE ledger_entries SET entry_id = ? WHERE entry_id = ?;",
                    (f"pf-std-entry-{i + 1}", f"pf-std-entry-tmp-{i + 1}"),
                )
            conn.execute("UPDATE portfolios SET entry_seq = ? WHERE portfolio_id = 'pf-std';", (len(rows),))

    with pytest.raises(AnalyticsDataError, match="FILL_LEDGER_MISMATCH"):
        AnalyticsService(db).get_historical_balance_report("pf-std")


def test_settled_fill_coverage_missing_unexpected_and_pk_constraint(tmp_path: Path) -> None:
    """Case D: Missing settled fill, unexpected settled fill, and PK duplicate limitation."""
    import sqlite3

    db1, _, _, _ = _build_standard_portfolio(tmp_path / "s1")
    with db1.transaction() as conn:
        conn.execute(
            "DELETE FROM portfolio_settled_fills WHERE portfolio_id = 'pf-std' AND fill_id = 'fill-1';"
        )
    with pytest.raises(AnalyticsDataError, match="FILL_LEDGER_MISMATCH") as exc1:
        AnalyticsService(db1).get_historical_balance_report("pf-std")
    assert "fill-1" in exc1.value.details["missing"]

    db2, _, _, _ = _build_standard_portfolio(tmp_path / "s2")
    with db2.transaction() as conn:
        conn.execute(
            "INSERT INTO portfolio_settled_fills (portfolio_id, fill_id) VALUES ('pf-std', 'fill-ghost');"
        )
    with pytest.raises(AnalyticsDataError, match="FILL_LEDGER_MISMATCH") as exc2:
        AnalyticsService(db2).get_historical_balance_report("pf-std")
    assert "fill-ghost" in exc2.value.details["unexpected"]

    # Schema v1 defines PRIMARY KEY (portfolio_id, fill_id) on portfolio_settled_fills,
    # so direct duplicate insertion is rejected by SQLite itself.
    with pytest.raises(sqlite3.IntegrityError):
        with db2.transaction() as conn:
            conn.execute(
                "INSERT INTO portfolio_settled_fills (portfolio_id, fill_id) VALUES ('pf-std', 'fill-1');"
            )


def test_fill_to_order_execution_id_mismatch_with_existing_exec(tmp_path: Path) -> None:
    """Case E: Fill references an existing execution_id in the SAME portfolio that differs from its order."""
    db, _, _, _ = _build_standard_portfolio(tmp_path)
    # exec-2 exists in pf-std, but fill-1's order (ord-1) belongs to exec-1
    with db.transaction() as conn:
        conn.execute("UPDATE fills SET execution_id = 'exec-2' WHERE fill_id = 'fill-1';")
    with pytest.raises(AnalyticsDataError, match="FILL_ORDER_MISMATCH") as exc_info:
        AnalyticsService(db).get_historical_balance_report("pf-std")
    assert "fill-1" in exc_info.value.details["fill_ids"]
    assert "ord-1" in exc_info.value.details["order_ids"]


def test_reservation_integrity_multiple_orders_and_corruptions(tmp_path: Path) -> None:
    """Case F: Multiple simultaneous reservations + attribution/release corruption checks."""
    db, svc, _ = _init_db(tmp_path / "r_ok")
    ledger = PortfolioLedger("pf-mres", {"binance": {"USDT": Decimal("100000")}}, created_at=T0)
    svc.save_initial_portfolio(ledger)
    e1 = _make_execution(
        "exec-r1",
        order_id="ord-r1",
        fill_id="fill-r1",
        side="buy",
        qty="0.5",
        price="50000",
        fee="0",
        fee_ccy="BTC",
        started_at=T0 + timedelta(minutes=1),
    )
    e2 = _make_execution(
        "exec-r2",
        order_id="ord-r2",
        fill_id="fill-r2",
        side="buy",
        qty="0.5",
        price="50000",
        fee="0",
        fee_ccy="BTC",
        started_at=T0 + timedelta(minutes=2),
    )
    cand = PortfolioLedger("pf-mres", {}, created_at=T0)
    cand.apply_internal_state(ledger.export_internal_state())
    cand.reserve_for_order(e1.orders[0], estimated_price=Decimal("50000"), fee_rate=Decimal("0"), execution_id="exec-r1", timestamp=T0 + timedelta(minutes=1))
    cand.reserve_for_order(e2.orders[0], estimated_price=Decimal("50000"), fee_rate=Decimal("0"), execution_id="exec-r2", timestamp=T0 + timedelta(minutes=2))
    cand.settle_execution(e1, timestamp=T0 + timedelta(minutes=3))
    svc.persist_execution_with_candidate(live_ledger=ledger, candidate_ledger=cand, execution=e1)
    # Persist the in-flight execution/order metadata for ord-r2 so its active reservation is attributed.
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO executions (
                portfolio_id, execution_id, opportunity_id, status, outcome,
                has_residual_exposure, started_at, completed_at,
                failure_reasons_json, risk_assessment_json, payload_digest, created_at
            ) VALUES ('pf-mres', 'exec-r2', 'opp-exec-r2', 'pending', 'pending', 0, ?, NULL, '[]', '{}', 'digest-exec-r2', ?);
            """,
            ((T0 + timedelta(minutes=2)).isoformat(), (T0 + timedelta(minutes=2)).isoformat()),
        )
        conn.execute(
            """
            INSERT INTO orders (
                order_id, portfolio_id, execution_id, opportunity_id, exchange_id,
                symbol, side, order_type, requested_quantity, status, created_at, updated_at
            ) VALUES ('ord-r2', 'pf-mres', 'exec-r2', 'opp-exec-r2', 'binance',
                      'BTC/USDT', 'buy', 'market', '0.5', 'pending', ?, ?);
            """,
            ((T0 + timedelta(minutes=2)).isoformat(), (T0 + timedelta(minutes=2)).isoformat()),
        )

    rep = AnalyticsService(db).get_historical_balance_report("pf-mres")
    assert rep.reconciliation.reservations_matched is True
    assert len(rep.reconciliation.reservation_entries) == 1
    assert rep.reconciliation.reservation_entries[0].order_id == "ord-r2"
    assert rep.reconciliation.reservation_entries[0].reconstructed_amount == Decimal("25000")

    # 1) Excessive release amount (> outstanding)
    db_exc, _, _ = _init_db(tmp_path / "r_exc")[:3]
    l_exc = PortfolioLedger("pf-rexc", {"binance": {"USDT": Decimal("100000")}}, created_at=T0)
    svc_exc = PersistenceService(db_exc)
    svc_exc.save_initial_portfolio(l_exc)
    _persist_exec(svc_exc, l_exc, e1, timestamp=T0 + timedelta(minutes=1), reserve_params=(Decimal("50000"), Decimal("0")))
    with db_exc.transaction() as conn:
        conn.execute(
            "UPDATE ledger_entries SET amount = '99999' "
            "WHERE portfolio_id = 'pf-rexc' AND entry_type = 'release_reservation';"
        )
    with pytest.raises(AnalyticsDataError, match="INVALID_RESERVATION_TRANSITION") as ex_info:
        AnalyticsService(db_exc).get_historical_balance_report("pf-rexc")
    assert "ord-r1" in ex_info.value.details["order_ids"]

    # 2) Incorrect reservation execution_id
    db_exec_id, svc_eid, _ = _init_db(tmp_path / "r_eid")
    l_eid = PortfolioLedger("pf-reid", {"binance": {"USDT": Decimal("100000")}}, created_at=T0)
    svc_eid.save_initial_portfolio(l_eid)
    _persist_exec(svc_eid, l_eid, e1, timestamp=T0 + timedelta(minutes=1), reserve_params=(Decimal("50000"), Decimal("0")))
    with db_exec_id.transaction() as conn:
        conn.execute(
            "UPDATE ledger_entries SET execution_id = 'wrong-exec' "
            "WHERE portfolio_id = 'pf-reid' AND entry_type = 'reserve';"
        )
    with pytest.raises(AnalyticsDataError, match="RESERVATION_ORDER_MISMATCH"):
        AnalyticsService(db_exec_id).get_historical_balance_report("pf-reid")

    # 3) Incorrect reservation exchange_id
    db_ex, svc_ex, _ = _init_db(tmp_path / "r_ex")
    l_ex = PortfolioLedger("pf-rex", {"binance": {"USDT": Decimal("100000")}}, created_at=T0)
    svc_ex.save_initial_portfolio(l_ex)
    _persist_exec(svc_ex, l_ex, e1, timestamp=T0 + timedelta(minutes=1), reserve_params=(Decimal("50000"), Decimal("0")))
    with db_ex.transaction() as conn:
        conn.execute(
            "UPDATE ledger_entries SET exchange_id = 'kraken' "
            "WHERE portfolio_id = 'pf-rex' AND entry_type = 'reserve';"
        )
    with pytest.raises(AnalyticsDataError, match="RESERVATION_ORDER_MISMATCH"):
        AnalyticsService(db_ex).get_historical_balance_report("pf-rex")

    # 4) Unknown reservation order_id
    db_uo, svc_uo, _ = _init_db(tmp_path / "r_uo")
    l_uo = PortfolioLedger("pf-ruo", {"binance": {"USDT": Decimal("100000")}}, created_at=T0)
    svc_uo.save_initial_portfolio(l_uo)
    _persist_exec(svc_uo, l_uo, e1, timestamp=T0 + timedelta(minutes=1), reserve_params=(Decimal("50000"), Decimal("0")))
    with db_uo.transaction() as conn:
        conn.execute(
            "UPDATE ledger_entries SET order_id = 'unknown-order' "
            "WHERE portfolio_id = 'pf-ruo' AND entry_type = 'reserve';"
        )
    with pytest.raises(AnalyticsDataError, match="RESERVATION_ORDER_MISMATCH"):
        AnalyticsService(db_uo).get_historical_balance_report("pf-ruo")

    # 5) Incorrect release attribution (wrong execution_id on release_reservation)
    db_rel, svc_rel, _ = _init_db(tmp_path / "r_rel")
    l_rel = PortfolioLedger("pf-rrel", {"binance": {"USDT": Decimal("100000")}}, created_at=T0)
    svc_rel.save_initial_portfolio(l_rel)
    _persist_exec(svc_rel, l_rel, e1, timestamp=T0 + timedelta(minutes=1), reserve_params=(Decimal("50000"), Decimal("0")))
    with db_rel.transaction() as conn:
        conn.execute(
            "UPDATE ledger_entries SET execution_id = 'wrong-release-exec' "
            "WHERE portfolio_id = 'pf-rrel' AND entry_type = 'release_reservation';"
        )
    with pytest.raises(AnalyticsDataError, match="RESERVATION_ORDER_MISMATCH"):
        AnalyticsService(db_rel).get_historical_balance_report("pf-rrel")


def test_balance_record_validation_duplicates_negative_and_noncanonical(tmp_path: Path) -> None:
    """Case G: Duplicate normalized current balances, negative initial, noncanonical/empty IDs."""
    # 1) Duplicate normalized current balance keys
    db1, _, _, _ = _build_standard_portfolio(tmp_path / "b1")
    with db1.transaction() as conn:
        conn.execute(
            "INSERT INTO portfolio_balances (portfolio_id, exchange_id, currency, total, available, reserved, updated_at) "
            "VALUES ('pf-std', 'Binance', 'USDT', '100', '100', '0', ?);",
            (T0.isoformat(),),
        )
    with pytest.raises(AnalyticsDataError, match="INVALID_BALANCE_RECORD"):
        AnalyticsService(db1).get_historical_balance_report("pf-std")

    # 2) Negative initial allocation
    db2, _, _ = _init_db(tmp_path / "b2")
    _seed_empty_portfolio(db2, "pf-neg")
    with db2.transaction() as conn:
        conn.execute(
            "INSERT INTO portfolio_initial_balances (portfolio_id, exchange_id, currency, amount) "
            "VALUES ('pf-neg', 'binance', 'USDT', '-50');"
        )
    with pytest.raises(AnalyticsDataError, match="INVALID_INITIAL_BALANCE"):
        AnalyticsService(db2).get_historical_balance_report("pf-neg")

    # 3) Noncanonical exchange identifier in initial balance
    db3, _, _ = _init_db(tmp_path / "b3")
    _seed_empty_portfolio(db3, "pf-nc")
    with db3.transaction() as conn:
        conn.execute(
            "INSERT INTO portfolio_initial_balances (portfolio_id, exchange_id, currency, amount) "
            "VALUES ('pf-nc', 'Binance', 'USDT', '100');"
        )
    with pytest.raises(AnalyticsDataError, match="INVALID_INITIAL_BALANCE"):
        AnalyticsService(db3).get_historical_balance_report("pf-nc")

    # 4) Empty currency identifier in current balance
    db4, _, _ = _init_db(tmp_path / "b4")
    _seed_empty_portfolio(db4, "pf-ec")
    with db4.transaction() as conn:
        conn.execute(
            "INSERT INTO portfolio_balances (portfolio_id, exchange_id, currency, total, available, reserved, updated_at) "
            "VALUES ('pf-ec', 'binance', '', '0', '0', '0', ?);",
            (T0.isoformat(),),
        )
    with pytest.raises(AnalyticsDataError, match="INVALID_BALANCE_RECORD"):
        AnalyticsService(db4).get_historical_balance_report("pf-ec")


def test_analytics_data_error_rejects_unsupported_values_and_keys() -> None:
    from pydantic import BaseModel

    class _MutableBox:
        def __init__(self, x: int) -> None:
            self.x = x

    class _MutableModel(BaseModel):
        value: str

    # 1) Mutable custom class instance as diagnostic value
    with pytest.raises(TypeError, match="Unsupported diagnostic value type: _MutableBox"):
        AnalyticsDataError("bad", details={"obj": _MutableBox(1)})

    # 2) Mutable Pydantic model as diagnostic value
    with pytest.raises(TypeError, match="Unsupported diagnostic value type: _MutableModel"):
        AnalyticsDataError("bad", details={"model": _MutableModel(value="x")})

    # 3) Unsupported mapping key (outer and nested)
    with pytest.raises(TypeError, match="Unsupported diagnostic mapping key type"):
        AnalyticsDataError("bad", details={("a", "b"): "value"})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="Unsupported diagnostic mapping key type"):
        AnalyticsDataError("bad", details={"nested": {frozenset({"k"}): "value"}})

    # 4) Unsupported value nested inside a list
    with pytest.raises(TypeError, match="Unsupported diagnostic value type: _MutableBox"):
        AnalyticsDataError("bad", details={"items": ["ok", _MutableBox(2)]})

    # 5) Unsupported value nested inside a mapping
    with pytest.raises(TypeError, match="Unsupported diagnostic value type: _MutableModel"):
        AnalyticsDataError("bad", details={"nested": {"inner": _MutableModel(value="y")}})


