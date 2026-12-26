"""Comprehensive offline tests for Milestone 7.0 read-only analytics architecture."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from app.analytics import (
    AnalyticsDataError,
    AnalyticsService,
    PortfolioNotFoundError,
    compute_execution_duration_seconds,
    compute_fill_ratio,
    compute_unfilled_quantity,
)
from app.database import DatabaseConnection, PersistenceService
from app.risk.models import RiskAssessment
from app.trading.models import PaperExecution, PaperFill, PaperOrder
from app.trading.portfolio import PortfolioLedger


def _now() -> datetime:
    return datetime(2026, 12, 26, 1, 0, 0, tzinfo=timezone.utc)


def _assessment(ts: datetime, expected_profit: str = "999.99") -> RiskAssessment:
    return RiskAssessment(
        approved=True,
        risk_status="approved",
        rejection_reasons=(),
        currency="USDT",
        evaluated_notional=Decimal("600"),
        evaluated_net_profit=Decimal(expected_profit),
        evaluated_net_return_percent=Decimal("10.0"),
        evaluation_timestamp=ts,
    )


def _seed_diverse_portfolio(db_path: Path, ts: datetime) -> str:
    pid = "p-analytics-1"
    with DatabaseConnection(db_path) as db:
        svc = PersistenceService(db)
        svc.initialize()
        ledger = PortfolioLedger(
            pid,
            {
                "binance": {"USDT": Decimal("10000"), "ETH": Decimal("2")},
                "kraken": {"BTC": Decimal("0.05"), "USDT": Decimal("5000")},
            },
            created_at=ts,
        )
        svc.save_initial_portfolio(ledger)

        # 1) Completed execution: buy 0.01 BTC @ 60000 on binance (base fee 0.00001 BTC)
        t1_end = ts + timedelta(seconds=2, microseconds=500000)
        c1 = ledger.clone()
        e1 = PaperExecution(
            execution_id="exec-comp",
            opportunity_id="opp-comp",
            risk_assessment=_assessment(ts, expected_profit="500"),
            orders=(
                PaperOrder(
                    order_id="o-comp-1",
                    opportunity_id="opp-comp",
                    exchange_id="binance",
                    symbol="BTC/USDT",
                    side="buy",
                    order_type="market",
                    requested_quantity=Decimal("0.01"),
                    status="filled",
                    created_at=ts,
                    updated_at=t1_end,
                ),
            ),
            fills=(
                PaperFill(
                    fill_id="f-comp-1",
                    order_id="o-comp-1",
                    exchange_id="binance",
                    symbol="BTC/USDT",
                    side="buy",
                    filled_quantity=Decimal("0.01"),
                    fill_price=Decimal("60000"),
                    fee_amount=Decimal("0.00001"),
                    fee_currency="BTC",
                    filled_at=t1_end,
                ),
            ),
            status="completed",
            started_at=ts,
            completed_at=t1_end,
        )
        c1.settle_execution(e1, timestamp=t1_end)
        svc.persist_execution_with_candidate(live_ledger=ledger, candidate_ledger=c1, execution=e1)

        # 2) Tracked sell on binance (produces realized P&L)
        t2_start = ts + timedelta(seconds=10)
        t2_end = ts + timedelta(seconds=11)
        c2 = ledger.clone()
        e2 = PaperExecution(
            execution_id="exec-sell",
            opportunity_id="opp-sell",
            risk_assessment=_assessment(t2_start, expected_profit="888"),
            orders=(
                PaperOrder(
                    order_id="o-sell-1",
                    opportunity_id="opp-sell",
                    exchange_id="binance",
                    symbol="BTC/USDT",
                    side="sell",
                    order_type="market",
                    requested_quantity=Decimal("0.00999"),
                    status="filled",
                    created_at=t2_start,
                    updated_at=t2_end,
                ),
            ),
            fills=(
                PaperFill(
                    fill_id="f-sell-1",
                    order_id="o-sell-1",
                    exchange_id="binance",
                    symbol="BTC/USDT",
                    side="sell",
                    filled_quantity=Decimal("0.00999"),
                    fill_price=Decimal("62000"),
                    fee_amount=Decimal("1.23876"),
                    fee_currency="USDT",
                    filled_at=t2_end,
                ),
            ),
            status="completed",
            started_at=t2_start,
            completed_at=t2_end,
        )
        c2.settle_execution(e2, timestamp=t2_end)
        svc.persist_execution_with_candidate(live_ledger=ledger, candidate_ledger=c2, execution=e2)

        # 3) Partially executed on kraken (ETH/USDT, different currency/exchange, no completed_at)
        t3_start = ts + timedelta(seconds=20)
        c3 = ledger.clone()
        e3 = PaperExecution(
            execution_id="exec-part",
            opportunity_id="opp-part",
            risk_assessment=_assessment(t3_start),
            orders=(
                PaperOrder(
                    order_id="o-part-1",
                    opportunity_id="opp-part",
                    exchange_id="kraken",
                    symbol="ETH/USDT",
                    side="buy",
                    order_type="market",
                    requested_quantity=Decimal("1.0"),
                    status="partially_filled",
                    created_at=t3_start,
                    updated_at=t3_start,
                ),
            ),
            fills=(
                PaperFill(
                    fill_id="f-part-1",
                    order_id="o-part-1",
                    exchange_id="kraken",
                    symbol="ETH/USDT",
                    side="buy",
                    filled_quantity=Decimal("0.4"),
                    fill_price=Decimal("3000"),
                    fee_amount=Decimal("0.0008"),
                    fee_currency="ETH",
                    filled_at=t3_start,
                ),
            ),
            status="partially_executed",
            started_at=t3_start,
            completed_at=None,
        )
        c3.settle_execution(e3, timestamp=t3_start)
        svc.persist_execution_with_candidate(live_ledger=ledger, candidate_ledger=c3, execution=e3)

        # 4) Failed execution with zero fills
        t4_start = ts + timedelta(seconds=30)
        t4_end = ts + timedelta(seconds=31)
        c4 = ledger.clone()
        e4 = PaperExecution(
            execution_id="exec-fail",
            opportunity_id="opp-fail",
            risk_assessment=_assessment(t4_start),
            orders=(
                PaperOrder(
                    order_id="o-fail-1",
                    opportunity_id="opp-fail",
                    exchange_id="kraken",
                    symbol="BTC/USDT",
                    side="sell",
                    order_type="market",
                    requested_quantity=Decimal("0.01"),
                    status="rejected",
                    created_at=t4_start,
                    updated_at=t4_end,
                ),
            ),
            fills=(),
            status="failed",
            started_at=t4_start,
            completed_at=t4_end,
            failure_reasons=("INSUFFICIENT_LIQUIDITY",),
        )
        c4.settle_execution(e4, timestamp=t4_end)
        svc.persist_execution_with_candidate(live_ledger=ledger, candidate_ledger=c4, execution=e4)

        # 5) Cancelled execution with untracked initial BTC sell on kraken
        t5_start = ts + timedelta(seconds=40)
        t5_end = ts + timedelta(seconds=42)
        c5 = ledger.clone()
        e5 = PaperExecution(
            execution_id="exec-cancel",
            opportunity_id="opp-cancel",
            risk_assessment=_assessment(t5_start),
            orders=(
                PaperOrder(
                    order_id="o-cancel-1",
                    opportunity_id="opp-cancel",
                    exchange_id="kraken",
                    symbol="BTC/USDT",
                    side="sell",
                    order_type="market",
                    requested_quantity=Decimal("0.02"),
                    status="cancelled",
                    created_at=t5_start,
                    updated_at=t5_end,
                ),
            ),
            fills=(
                PaperFill(
                    fill_id="f-cancel-1",
                    order_id="o-cancel-1",
                    exchange_id="kraken",
                    symbol="BTC/USDT",
                    side="sell",
                    filled_quantity=Decimal("0.005"),
                    fill_price=Decimal("61000"),
                    fee_amount=Decimal("0.61"),
                    fee_currency="USDT",
                    filled_at=t5_end,
                ),
            ),
            status="cancelled",
            started_at=t5_start,
            completed_at=t5_end,
        )
        c5.settle_execution(e5, timestamp=t5_end)
        svc.persist_execution_with_candidate(live_ledger=ledger, candidate_ledger=c5, execution=e5)

    return pid


class TestAnalyticsMetrics:
    def test_exact_decimal_duration_fill_ratio_and_unfilled(self) -> None:
        t0 = _now()
        t1 = t0 + timedelta(seconds=3, microseconds=250000)
        assert compute_execution_duration_seconds(t0, t1) == Decimal("3.25")
        assert compute_execution_duration_seconds(t0, None) is None
        assert compute_execution_duration_seconds(t1, t0) is None
        assert compute_fill_ratio(Decimal("0.4"), Decimal("1.0")) == Decimal("0.4")
        assert compute_fill_ratio(Decimal("0"), Decimal("0")) is None
        assert compute_unfilled_quantity(Decimal("1.0"), Decimal("0.4")) == Decimal("0.6")
        assert compute_unfilled_quantity(Decimal("0.4"), Decimal("0.5")) == Decimal("0")


class TestAnalyticsService:
    def test_empty_uninitialized_database_handled_gracefully_and_read_only(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "empty.db"
        with DatabaseConnection(db_path) as db:
            svc = AnalyticsService(db)
            assert svc.list_portfolio_ids() == []
            with pytest.raises(PortfolioNotFoundError):
                svc.get_portfolio_analytics("missing")
            # Confirm no tables were created by read-only analytics queries
            tables = db.connect().execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
            assert tables == []

    def test_portfolio_with_no_executions(self, tmp_path: Path) -> None:
        db_path = tmp_path / "no_exec.db"
        ts = _now()
        with DatabaseConnection(db_path) as db:
            psvc = PersistenceService(db)
            psvc.initialize()
            ledger = PortfolioLedger(
                "p-empty",
                {"binance": {"USDT": Decimal("1000.123456789")}},
                created_at=ts,
            )
            psvc.save_initial_portfolio(ledger)

            analytics = AnalyticsService(db)
            assert analytics.list_portfolio_ids() == ["p-empty"]
            snap = analytics.get_portfolio_analytics("p-empty")
            assert snap.portfolio_id == "p-empty"
            assert snap.schema_version == 1
            assert snap.execution_counts.total_executions == 0
            assert snap.total_orders == 0
            assert snap.total_fills == 0
            assert snap.initial_balances["binance:USDT"] == Decimal("1000.123456789")
            assert snap.fees_by_currency == {}
            assert snap.realized_pnl_by_currency == {}
            assert snap.ledger_entry_count == 1

    def test_diverse_executions_breakdowns_fees_pnl_and_immutability(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "diverse.db"
        ts = _now()
        pid = _seed_diverse_portfolio(db_path, ts)

        with DatabaseConnection(db_path) as db:
            before_bytes = db_path.read_bytes()
            analytics = AnalyticsService(db)
            snap = analytics.get_portfolio_analytics(pid)

            # Counts
            assert snap.execution_counts.total_executions == 5
            assert snap.execution_counts.completed_executions == 2
            assert snap.execution_counts.partially_executed_executions == 1
            assert snap.execution_counts.failed_executions == 1
            assert snap.execution_counts.cancelled_executions == 1
            assert snap.execution_counts.executions_with_residual_exposure == 2
            assert snap.total_orders == 5
            assert snap.total_fills == 4

            # Timings (UTC aware, exact Decimal duration, None for non-terminal)
            by_id = {t.execution_id: t for t in snap.execution_timings}
            assert by_id["exec-comp"].duration_seconds == Decimal("2.5")
            assert by_id["exec-comp"].started_at.tzinfo == timezone.utc
            assert by_id["exec-part"].duration_seconds is None
            assert by_id["exec-part"].completed_at is None
            assert by_id["exec-cancel"].duration_seconds == Decimal("2")

            # Fees strictly separated by currency and side (never mixed!)
            assert snap.buy_fees_by_currency == {
                "BTC": Decimal("0.00001"),
                "ETH": Decimal("0.0008"),
            }
            assert snap.sell_fees_by_currency == {
                "USDT": Decimal("1.23876") + Decimal("0.61"),
            }
            assert snap.fees_by_currency["BTC"] == Decimal("0.00001")
            assert snap.fees_by_currency["ETH"] == Decimal("0.0008")
            assert snap.fees_by_currency["USDT"] == Decimal("1.84876")

            # Expected arbitrage profit (500 / 888 / 999.99) is NOT confused with realized P&L!
            expected_realized = (
                Decimal("0.00999") * Decimal("62000") - Decimal("1.23876")
            ) - Decimal("600")
            assert snap.realized_pnl_by_currency["USDT"] == expected_realized
            assert snap.realized_pnl_by_currency["USDT"] < Decimal("20")

            # Tracked vs. untracked inventory preserved
            pos_by_key = {(p.exchange_id, p.symbol): p for p in snap.positions}
            assert pos_by_key[("kraken", "BTC/USDT")].untracked_sold_quantity == Decimal("0.005")
            assert pos_by_key[("kraken", "BTC/USDT")].realized_pnl == Decimal("0")

            # Exchange breakdowns
            ex_by_id = {b.exchange_id: b for b in snap.exchange_breakdowns}
            assert set(ex_by_id.keys()) == {"binance", "kraken"}
            assert ex_by_id["binance"].order_count == 2
            assert ex_by_id["kraken"].order_count == 3
            assert ex_by_id["kraken"].fill_count == 2

            # Symbol breakdowns
            sym_by_name = {b.symbol: b for b in snap.symbol_breakdowns}
            assert set(sym_by_name.keys()) == {"BTC/USDT", "ETH/USDT"}
            assert sym_by_name["ETH/USDT"].requested_quantity == Decimal("1.0")
            assert sym_by_name["ETH/USDT"].filled_quantity == Decimal("0.4")
            assert sym_by_name["ETH/USDT"].unfilled_quantity == Decimal("0.6")
            assert sym_by_name["ETH/USDT"].fill_ratio == Decimal("0.4")

            # Deep immutability & clean serialization
            with pytest.raises(TypeError):
                snap.fees_by_currency["USDT"] = Decimal("0")  # type: ignore[index]
            dumped = snap.model_dump()
            assert isinstance(dumped["fees_by_currency"], dict)

            # Ledger filtering & balance retrieval
            balances = analytics.get_balance_history(pid)
            assert len(balances) == 6
            fees_only = analytics.get_ledger_history(pid, entry_type="fee")
            assert len(fees_only) == 4
            kraken_only = analytics.get_ledger_history(pid, exchange_id="kraken", limit=2)
            assert len(kraken_only) == 2

            # Strictly read-only: DB file bytes unchanged
            assert db_path.read_bytes() == before_bytes

    def test_corrupted_decimal_text_raises_analytics_data_error(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "bad_dec.db"
        ts = _now()
        with DatabaseConnection(db_path) as db:
            psvc = PersistenceService(db)
            psvc.initialize()
            ledger = PortfolioLedger("p-bad", {"binance": {"USDT": Decimal("100")}}, created_at=ts)
            psvc.save_initial_portfolio(ledger)
            with db.transaction() as tx:
                tx.execute(
                    "UPDATE portfolio_initial_balances SET amount = 'NOT_A_DECIMAL' "
                    "WHERE portfolio_id = 'p-bad';"
                )
            with pytest.raises(AnalyticsDataError):
                AnalyticsService(db).get_portfolio_analytics("p-bad")
