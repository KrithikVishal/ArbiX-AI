"""Deterministic offline tests for Milestone 6.2 settlement, atomicity, P&L, and engine integration."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from app.data.models import OrderBookLevel, OrderBookSnapshot
from app.risk.engine import RiskEngine
from app.risk.fees import FeeSchedule
from app.risk.integration import evaluate_opportunity
from app.risk.models import RiskAssessment, RiskContext
from app.risk.policy import RiskPolicy
from app.strategies.opportunity import CrossExchangeOpportunity
from app.trading.config import PaperTradingConfig
from app.trading.engine import PaperExecutionRequest, PaperTradingEngine
from app.trading.exceptions import ExecutionValidationError
from app.trading.models import PaperExecution, PaperFill, PaperOrder
from app.trading.portfolio import PortfolioLedger


def _now() -> datetime:
    return datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)


def _approved_assessment() -> RiskAssessment:
    return RiskAssessment(
        approved=True,
        risk_status="approved",
        rejection_reasons=(),
        currency="USDT",
        evaluated_notional=Decimal("600"),
        evaluated_net_profit=Decimal("12"),
        evaluated_net_return_percent=Decimal("2.00"),
        evaluation_timestamp=_now(),
    )


def _make_execution(
    *,
    exec_id: str,
    orders: tuple[PaperOrder, ...],
    fills: tuple[PaperFill, ...],
    status: str = "completed",
) -> PaperExecution:
    t0 = _now()
    return PaperExecution(
        execution_id=exec_id,
        opportunity_id="opp-1",
        risk_assessment=_approved_assessment(),
        orders=orders,
        fills=fills,
        status=status,  # type: ignore[arg-type]
        started_at=t0,
        completed_at=t0,
    )


def _order(oid: str, exchange: str, side: str, qty: str, symbol: str = "BTC/USDT") -> PaperOrder:
    ts = _now()
    return PaperOrder(
        order_id=oid,
        opportunity_id="opp-1",
        exchange_id=exchange,
        symbol=symbol,
        side=side,  # type: ignore[arg-type]
        order_type="market",
        requested_quantity=Decimal(qty),
        status="filled",
        created_at=ts,
        updated_at=ts,
    )


def _fill(
    fid: str,
    oid: str,
    exchange: str,
    side: str,
    qty: str,
    price: str,
    fee: str,
    fee_ccy: str,
    symbol: str = "BTC/USDT",
) -> PaperFill:
    return PaperFill(
        fill_id=fid,
        order_id=oid,
        exchange_id=exchange,
        symbol=symbol,
        side=side,  # type: ignore[arg-type]
        filled_quantity=Decimal(qty),
        fill_price=Decimal(price),
        fee_amount=Decimal(fee),
        fee_currency=fee_ccy,
        filled_at=_now(),
    )


class TestSettlementAndPnL:
    def test_buy_then_partial_and_full_sell_with_average_cost_pnl(self) -> None:
        ledger = PortfolioLedger(
            "p-pnl",
            {"binance": {"USDT": Decimal("10000")}},
            created_at=_now(),
        )

        # Buy 1: 0.05 BTC @ 60000 = 3000 USDT, fee 0.00005 BTC -> net 0.04995 BTC
        e1 = _make_execution(
            exec_id="e1",
            orders=(_order("o1", "binance", "buy", "0.05"),),
            fills=(_fill("f1", "o1", "binance", "buy", "0.05", "60000", "0.00005", "BTC"),),
        )
        ledger.settle_execution(e1)
        assert ledger.get_balance("binance", "USDT").total == Decimal("7000")  # type: ignore[union-attr]
        assert ledger.get_balance("binance", "BTC").total == Decimal("0.04995")  # type: ignore[union-attr]

        # Buy 2 (increase position): 0.05 BTC @ 62000 = 3100 USDT, fee 0.00005 BTC -> net 0.04995 BTC
        e2 = _make_execution(
            exec_id="e2",
            orders=(_order("o2", "binance", "buy", "0.05"),),
            fills=(_fill("f2", "o2", "binance", "buy", "0.05", "62000", "0.00005", "BTC"),),
        )
        ledger.settle_execution(e2)
        pos = ledger.positions["binance:BTC/USDT"]
        assert pos.quantity == Decimal("0.09990")
        assert pos.cost_basis == Decimal("6100")
        expected_avg = Decimal("6100") / Decimal("0.09990")
        assert pos.average_entry_price == expected_avg

        # Partial close: sell 0.04995 BTC @ 65000 = 3246.75 USDT, fee 3.24675 USDT
        e3 = _make_execution(
            exec_id="e3",
            orders=(_order("o3", "binance", "sell", "0.04995"),),
            fills=(_fill("f3", "o3", "binance", "sell", "0.04995", "65000", "3.24675", "USDT"),),
        )
        ledger.settle_execution(e3)
        pos_after = ledger.positions["binance:BTC/USDT"]
        assert pos_after.quantity == Decimal("0.04995")
        assert pos_after.realized_pnl > Decimal("0")

        # Unrealized P&L with fresh valuation book
        fresh_book = OrderBookSnapshot(
            exchange="binance",
            symbol="BTC/USDT",
            bids=(OrderBookLevel(price=Decimal("64000"), quantity=Decimal("1")),),
            asks=(OrderBookLevel(price=Decimal("64100"), quantity=Decimal("1")),),
            timestamp=_now(),
        )
        upnl = ledger.calculate_unrealized_pnl([fresh_book], now=_now())
        assert "USDT" in upnl
        assert upnl["USDT"] == (Decimal("64000") * pos_after.quantity) - pos_after.cost_basis

        # Stale valuation book rejected
        stale_book = fresh_book.model_copy(
            update={"timestamp": _now() - timedelta(seconds=60)}
        )
        with pytest.raises(ExecutionValidationError, match="STALE_VALUATION_DATA"):
            ledger.calculate_unrealized_pnl([stale_book], now=_now())

        # Missing valuation book rejected (never treated as zero)
        with pytest.raises(ExecutionValidationError, match="MISSING_VALUATION_PRICE"):
            ledger.calculate_unrealized_pnl([], now=_now())

        # Full close
        e4 = _make_execution(
            exec_id="e4",
            orders=(_order("o4", "binance", "sell", "0.04995"),),
            fills=(_fill("f4", "o4", "binance", "sell", "0.04995", "66000", "3.29670", "USDT"),),
        )
        ledger.settle_execution(e4)
        assert ledger.positions["binance:BTC/USDT"].quantity == Decimal("0")
        assert ledger.positions["binance:BTC/USDT"].cost_basis == Decimal("0")
        assert ledger.reconcile(checked_at=_now()).is_reconciled is True

    def test_duplicate_fill_settlement_and_unsupported_fee_currency_rejected(self) -> None:
        ledger = PortfolioLedger(
            "p-err",
            {"binance": {"USDT": Decimal("5000")}},
            created_at=_now(),
        )
        exec_ok = _make_execution(
            exec_id="e1",
            orders=(_order("o1", "binance", "buy", "0.01"),),
            fills=(_fill("f-dup", "o1", "binance", "buy", "0.01", "60000", "0.00001", "BTC"),),
        )
        ledger.settle_execution(exec_ok)
        with pytest.raises(ExecutionValidationError, match="DUPLICATE_FILL_SETTLEMENT"):
            ledger.settle_execution(exec_ok)

        exec_bad_fee = _make_execution(
            exec_id="e2",
            orders=(_order("o2", "binance", "buy", "0.01"),),
            fills=(_fill("f-bad", "o2", "binance", "buy", "0.01", "60000", "1", "BNB"),),
        )
        with pytest.raises(ExecutionValidationError, match="UNSUPPORTED_FEE_CURRENCY"):
            ledger.settle_execution(exec_bad_fee)

    def test_atomic_multi_leg_settlement_leaves_no_partial_mutation_on_failure(self) -> None:
        ledger = PortfolioLedger(
            "p-atom",
            {
                "binance": {"USDT": Decimal("1000")},
                "kraken": {"BTC": Decimal("0.001")},  # Underfunded for sell leg!
            },
            created_at=_now(),
        )
        before_state = ledger.snapshot(now=_now())
        before_entries_len = len(ledger.entries)

        exec_multi = _make_execution(
            exec_id="e-multi",
            orders=(
                _order("o1", "binance", "buy", "0.01"),
                _order("o2", "kraken", "sell", "0.01"),
            ),
            fills=(
                _fill("f1", "o1", "binance", "buy", "0.01", "60000", "0.00001", "BTC"),
                _fill("f2", "o2", "kraken", "sell", "0.01", "61500", "1.23", "USDT"),
            ),
        )
        with pytest.raises(ExecutionValidationError, match="INSUFFICIENT_BALANCE"):
            ledger.settle_execution(exec_multi)

        after_state = ledger.snapshot(now=_now())
        assert after_state.balances["binance:USDT"].total == before_state.balances["binance:USDT"].total
        assert "binance:BTC" not in after_state.balances
        assert after_state.balances["kraken:BTC"].total == Decimal("0.001")
        assert len(ledger.entries) == before_entries_len
        assert ledger.reconcile(checked_at=_now()).is_reconciled is True


class TestEnginePortfolioIntegration:
    def _cross_eval(self):
        ts = _now()
        opp = CrossExchangeOpportunity(
            symbol="BTC/USDT",
            base_currency="BTC",
            quote_currency="USDT",
            buy_exchange="binance",
            sell_exchange="kraken",
            requested_quote_amount=Decimal("600"),
            quote_amount_spent=Decimal("600"),
            gross_base_quantity=Decimal("0.01"),
            net_base_quantity=Decimal("0.00999"),
            sell_base_quantity=Decimal("0.00999"),
            net_profit=Decimal("15"),
            net_return_percent=Decimal("2.50"),
            data_freshness_status="fresh",
            constraints_status="passed",
            capital_availability_status="available",
            is_mathematically_profitable=True,
            execution_eligibility="eligible",
            detection_timestamp=ts,
        )
        policy = RiskPolicy(
            currency="USDT",
            max_trade_notional=Decimal("1000"),
            max_daily_loss=Decimal("50"),
            max_open_exposure=Decimal("1000"),
            min_net_profit=Decimal("5"),
            min_net_return_percent=Decimal("0.50"),
        )
        ctx = RiskContext(currency="USDT", daily_pnl=Decimal("0"), open_exposure=Decimal("0"))
        return evaluate_opportunity(opp, RiskEngine(policy), ctx, now=ts)

    def test_valid_funded_cross_exchange_execution_and_summary(self) -> None:
        ts = _now()
        evaluated = self._cross_eval()
        portfolio = PortfolioLedger(
            "p-eng",
            {
                "binance": {"USDT": Decimal("1000")},
                "kraken": {"BTC": Decimal("0.02")},
            },
            created_at=ts,
        )
        books = [
            OrderBookSnapshot(
                exchange="binance",
                symbol="BTC/USDT",
                bids=(OrderBookLevel(price=Decimal("59900"), quantity=Decimal("1")),),
                asks=(OrderBookLevel(price=Decimal("60000"), quantity=Decimal("1")),),
                timestamp=ts,
            ),
            OrderBookSnapshot(
                exchange="kraken",
                symbol="BTC/USDT",
                bids=(OrderBookLevel(price=Decimal("61500"), quantity=Decimal("1")),),
                asks=(OrderBookLevel(price=Decimal("61600"), quantity=Decimal("1")),),
                timestamp=ts,
            ),
        ]
        cfg = PaperTradingConfig(
            enabled=True,
            starting_balance=Decimal("1000"),
            base_currency="USDT",
            fee_mode="exchange_configured",
            max_execution_slippage_percent=Decimal("1.0"),
        )
        schedule = FeeSchedule(
            exchange_taker_fees={"binance": Decimal("0.001"), "kraken": Decimal("0.002")}
        )
        engine = PaperTradingEngine(
            cfg,
            evaluated,
            market_snapshot=books,
            portfolio_ledger=portfolio,
            fee_schedule=schedule,
        )
        req = PaperExecutionRequest(
            opportunity_id="eng-x-1",
            risk_decision=evaluated,
            requested_at=ts,
        )
        execution, state = engine.execute_with_portfolio(req, executed_at=ts)
        assert execution.status == "completed"
        assert state.balances["binance:USDT"].total == Decimal("400")
        assert state.balances["binance:USDT"].reserved == Decimal("0")
        assert state.balances["binance:BTC"].total == Decimal("0.00999")
        assert state.balances["kraken:BTC"].total == Decimal("0.01001")
        assert state.balances["kraken:USDT"].total > Decimal("600")

        summary = engine.get_portfolio_summary(now=ts)
        assert summary.reconciliation_status == "reconciled"
        assert "BTC" in summary.total_fees_by_currency
        assert "USDT" in summary.total_fees_by_currency
        assert portfolio.reconcile(checked_at=ts).is_reconciled is True

    def test_underfunded_portfolio_rejects_without_corrupting_balances(self) -> None:
        ts = _now()
        evaluated = self._cross_eval()
        portfolio = PortfolioLedger(
            "p-low",
            {
                "binance": {"USDT": Decimal("1000")},
                "kraken": {"BTC": Decimal("0.001")},  # Not enough BTC to sell!
            },
            created_at=ts,
        )
        books = [
            OrderBookSnapshot(
                exchange="binance",
                symbol="BTC/USDT",
                bids=(OrderBookLevel(price=Decimal("59900"), quantity=Decimal("1")),),
                asks=(OrderBookLevel(price=Decimal("60000"), quantity=Decimal("1")),),
                timestamp=ts,
            ),
            OrderBookSnapshot(
                exchange="kraken",
                symbol="BTC/USDT",
                bids=(OrderBookLevel(price=Decimal("61500"), quantity=Decimal("1")),),
                asks=(OrderBookLevel(price=Decimal("61600"), quantity=Decimal("1")),),
                timestamp=ts,
            ),
        ]
        cfg = PaperTradingConfig(
            enabled=True,
            starting_balance=Decimal("1000"),
            base_currency="USDT",
            fee_mode="exchange_configured",
            max_execution_slippage_percent=Decimal("1.0"),
        )
        schedule = FeeSchedule(
            exchange_taker_fees={"binance": Decimal("0.001"), "kraken": Decimal("0.002")}
        )
        engine = PaperTradingEngine(
            cfg,
            evaluated,
            market_snapshot=books,
            portfolio_ledger=portfolio,
            fee_schedule=schedule,
        )
        req = PaperExecutionRequest(
            opportunity_id="eng-low-1",
            risk_decision=evaluated,
            requested_at=ts,
        )
        with pytest.raises(ExecutionValidationError, match="INSUFFICIENT_BALANCE"):
            engine.execute(req, executed_at=ts)

        # Binance reservation rolled back cleanly!
        assert portfolio.get_balance("binance", "USDT").available == Decimal("1000")  # type: ignore[union-attr]
        assert portfolio.get_balance("binance", "USDT").reserved == Decimal("0")  # type: ignore[union-attr]
        assert portfolio.get_balance("kraken", "BTC").available == Decimal("0.001")  # type: ignore[union-attr]
        assert portfolio.reconcile(checked_at=ts).is_reconciled is True
