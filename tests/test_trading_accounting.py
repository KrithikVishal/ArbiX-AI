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


class TestMilestone621AccountingIntegrity:
    """Regression tests for Milestone 6.2.1 review fixes."""

    def test_buy_fee_explicit_tracking_and_no_double_counting(self) -> None:
        ledger = PortfolioLedger(
            "p-fee-cost",
            {"binance": {"USDT": Decimal("5000")}},
            created_at=_now(),
        )
        e1 = _make_execution(
            exec_id="buy-1",
            orders=(_order("o1", "binance", "buy", "0.05"),),
            fills=(_fill("f1", "o1", "binance", "buy", "0.05", "60000", "0.00005", "BTC"),),
        )
        ledger.settle_execution(e1)
        pos = ledger.positions["binance:BTC/USDT"]
        assert pos.quantity == Decimal("0.04995")
        assert pos.cost_basis == Decimal("3000")
        assert pos.gross_quantity_acquired == Decimal("0.05")
        assert pos.total_buy_fees_base == Decimal("0.00005")
        assert pos.total_buy_fees_quote_equivalent == Decimal("3.00000")
        # All-in average entry price = 3000 / 0.04995 (higher than 60000 due to base fee)
        assert pos.average_entry_price == Decimal("3000") / Decimal("0.04995")
        assert pos.average_entry_price > Decimal("60000")

        # Selling exact net acquired quantity at exact breakeven (0 sell fee) yields ~0 P&L
        breakeven_price = pos.average_entry_price
        e2 = _make_execution(
            exec_id="sell-be",
            orders=(_order("o2", "binance", "sell", "0.04995"),),
            fills=(
                PaperFill(
                    fill_id="f2",
                    order_id="o2",
                    exchange_id="binance",
                    symbol="BTC/USDT",
                    side="sell",
                    filled_quantity=Decimal("0.04995"),
                    fill_price=breakeven_price,
                    fee_amount=Decimal("0"),
                    fee_currency="USDT",
                    filled_at=_now(),
                ),
            ),
        )
        ledger.settle_execution(e2)
        pos_closed = ledger.positions["binance:BTC/USDT"]
        assert pos_closed.quantity == Decimal("0")
        assert abs(pos_closed.realized_pnl) < Decimal("1e-20")
        assert ledger.reconcile(checked_at=_now()).is_reconciled is True

    def test_buy_fee_equal_or_above_quantity_is_rejected_without_mutation(self) -> None:
        ledger = PortfolioLedger(
            "p-bad-fee",
            {"binance": {"USDT": Decimal("5000")}},
            created_at=_now(),
        )
        before_entries = len(ledger.entries)
        e_bad = _make_execution(
            exec_id="buy-bad-fee",
            orders=(_order("o1", "binance", "buy", "0.05"),),
            fills=(_fill("f1", "o1", "binance", "buy", "0.05", "60000", "0.05", "BTC"),),
        )
        with pytest.raises(ExecutionValidationError, match="INVALID_BUY_FEE"):
            ledger.settle_execution(e_bad)
        assert ledger.get_balance("binance", "USDT").total == Decimal("5000")  # type: ignore[union-attr]
        assert len(ledger.entries) == before_entries
        assert ledger.positions == {}
        assert ledger.reconcile(checked_at=_now()).is_reconciled is True

    def test_excess_sell_from_untracked_initial_inventory_excluded_from_realized_pnl(self) -> None:
        ledger = PortfolioLedger(
            "p-excess",
            {"binance": {"USDT": Decimal("10000"), "BTC": Decimal("0.05")}},
            created_at=_now(),
        )

        # Case 1: sell with no tracked position (pure initial inventory)
        e_init = _make_execution(
            exec_id="sell-init",
            orders=(_order("o0", "binance", "sell", "0.02"),),
            fills=(_fill("f0", "o0", "binance", "sell", "0.02", "60000", "1.2", "USDT"),),
        )
        ledger.settle_execution(e_init)
        p0 = ledger.positions["binance:BTC/USDT"]
        assert p0.quantity == Decimal("0")
        assert p0.untracked_sold_quantity == Decimal("0.02")
        assert p0.realized_pnl == Decimal("0")
        assert not any(e.entry_type == "realized_pnl_adjustment" for e in ledger.entries)

        # Case 2: buy 0.01 BTC (net 0.00999 BTC) then sell 0.02 BTC (exceeds tracked qty by 0.01001)
        e_buy = _make_execution(
            exec_id="buy-track",
            orders=(_order("o1", "binance", "buy", "0.01"),),
            fills=(_fill("f1", "o1", "binance", "buy", "0.01", "60000", "0.00001", "BTC"),),
        )
        ledger.settle_execution(e_buy)
        avg_cost = ledger.positions["binance:BTC/USDT"].average_entry_price

        e_excess = _make_execution(
            exec_id="sell-excess",
            orders=(_order("o2", "binance", "sell", "0.02"),),
            fills=(_fill("f2", "o2", "binance", "sell", "0.02", "65000", "1.3", "USDT"),),
        )
        ledger.settle_execution(e_excess)
        p2 = ledger.positions["binance:BTC/USDT"]
        assert p2.quantity == Decimal("0")
        assert p2.cost_basis == Decimal("0")
        assert p2.untracked_sold_quantity == Decimal("0.03001")  # 0.02 + 0.01001

        # Realized P&L reflects ONLY the 0.00999 tracked BTC
        expected_net_proceeds_tracked = (Decimal("1300") - Decimal("1.3")) * (
            Decimal("0.00999") / Decimal("0.02")
        )
        expected_cost_removed = Decimal("0.00999") * avg_cost
        assert p2.realized_pnl == expected_net_proceeds_tracked - expected_cost_removed
        assert ledger.reconcile(checked_at=_now()).is_reconciled is True

    def test_atomicity_failure_on_second_fill_preserves_all_ledger_state(self) -> None:
        ledger = PortfolioLedger(
            "p-atom-full",
            {
                "binance": {"USDT": Decimal("5000")},
                "kraken": {"BTC": Decimal("0.02")},
            },
            created_at=_now(),
        )
        # Pre-seed an existing reservation and capture full internal snapshot
        ledger.reserve_for_order(
            _order("o1", "binance", "buy", "0.01"),
            estimated_price=Decimal("60000"),
            fee_rate=Decimal("0.001"),
            execution_id="e-atom",
            timestamp=_now(),
        )
        snap_balances = dict(ledger._balances)
        snap_positions = dict(ledger._positions)
        snap_reservations = dict(ledger._reservations)
        snap_entries = list(ledger._entries)
        snap_settled = set(ledger._settled_fill_ids)
        snap_seq = ledger._entry_seq

        # First fill is valid; second fill has unsupported fee currency
        bad_exec = _make_execution(
            exec_id="e-atom",
            orders=(
                _order("o1", "binance", "buy", "0.01"),
                _order("o2", "kraken", "sell", "0.01"),
            ),
            fills=(
                _fill("f1", "o1", "binance", "buy", "0.01", "60000", "0.00001", "BTC"),
                _fill("f2", "o2", "kraken", "sell", "0.01", "61500", "1.0", "BNB"),
            ),
        )
        with pytest.raises(ExecutionValidationError, match="UNSUPPORTED_FEE_CURRENCY"):
            ledger.settle_execution(bad_exec)

        assert ledger._balances == snap_balances
        assert ledger._positions == snap_positions
        assert ledger._reservations == snap_reservations
        assert ledger._entries == snap_entries
        assert ledger._settled_fill_ids == snap_settled
        assert ledger._entry_seq == snap_seq
        assert ledger.reconcile(checked_at=_now()).is_reconciled is True

    def test_reservation_with_zero_output_currency_balance_settles_fees_cleanly(self) -> None:
        # Exact QUOTE for buy (0 BTC), exact BASE for sell (0 USDT)
        ledger = PortfolioLedger(
            "p-exact-res",
            {
                "binance": {"USDT": Decimal("600")},
                "kraken": {"BTC": Decimal("0.01")},
            },
            created_at=_now(),
        )
        buy_order = _order("ob", "binance", "buy", "0.01")
        sell_order = _order("os", "kraken", "sell", "0.01")
        ledger.reserve_for_order(
            buy_order,
            estimated_price=Decimal("60000"),
            fee_rate=Decimal("0.001"),
            slippage_buffer_percent=Decimal("0"),
            execution_id="e-exact",
            timestamp=_now(),
        )
        ledger.reserve_for_order(
            sell_order,
            estimated_price=Decimal("61500"),
            fee_rate=Decimal("0.002"),
            slippage_buffer_percent=Decimal("0"),
            execution_id="e-exact",
            timestamp=_now(),
        )
        exec_ok = _make_execution(
            exec_id="e-exact",
            orders=(buy_order.model_copy(update={"status": "filled"}), sell_order.model_copy(update={"status": "filled"})),
            fills=(
                _fill("fb", "ob", "binance", "buy", "0.01", "60000", "0.00001", "BTC"),
                _fill("fs", "os", "kraken", "sell", "0.01", "61500", "1.23", "USDT"),
            ),
        )
        ledger.settle_execution(exec_ok)
        assert ledger.get_balance("binance", "USDT").total == Decimal("0")  # type: ignore[union-attr]
        assert ledger.get_balance("binance", "BTC").total == Decimal("0.00999")  # type: ignore[union-attr]
        assert ledger.get_balance("kraken", "BTC").total == Decimal("0")  # type: ignore[union-attr]
        assert ledger.get_balance("kraken", "USDT").total == Decimal("613.77")  # type: ignore[union-attr]
        assert ledger.reconcile(checked_at=_now()).is_reconciled is True

    def test_partial_arbitrage_execution_outcome_and_exposure_flags(self) -> None:
        ts = _now()
        evaluated = TestEnginePortfolioIntegration()._cross_eval()
        portfolio = PortfolioLedger(
            "p-part",
            {
                "binance": {"USDT": Decimal("1000")},
                "kraken": {"BTC": Decimal("0.02")},
            },
            created_at=ts,
        )
        # Kraken has only 0.005 BTC liquidity (< 0.00999 requested)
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
                bids=(OrderBookLevel(price=Decimal("61500"), quantity=Decimal("0.005")),),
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
            allow_partial_fills=True,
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
            opportunity_id="eng-part-1",
            risk_decision=evaluated,
            requested_at=ts,
        )
        execution, state = engine.execute_with_portfolio(req, executed_at=ts)
        assert execution.status == "partially_executed"
        assert execution.execution_outcome == "partial_with_exposure"
        assert execution.has_residual_exposure is True
        assert state.balances["binance:BTC"].total == Decimal("0.00999")
        assert state.balances["kraken:BTC"].total == Decimal("0.015")
        assert state.balances["binance:USDT"].reserved == Decimal("0")
        assert state.balances["kraken:BTC"].reserved == Decimal("0")
        assert portfolio.reconcile(checked_at=ts).is_reconciled is True

    def test_failed_second_leg_after_filled_first_leg_reports_residual_exposure(self) -> None:
        ts = _now()
        evaluated = TestEnginePortfolioIntegration()._cross_eval()
        portfolio = PortfolioLedger(
            "p-fexp",
            {
                "binance": {"USDT": Decimal("1000")},
                "kraken": {"BTC": Decimal("0.02")},
            },
            created_at=ts,
        )
        # Kraken has only 0.005 BTC liquidity with partial fills disabled -> leg 1 fills, leg 2 fails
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
                bids=(OrderBookLevel(price=Decimal("61500"), quantity=Decimal("0.005")),),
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
            allow_partial_fills=False,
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
            opportunity_id="eng-fexp-1",
            risk_decision=evaluated,
            requested_at=ts,
        )
        execution, state = engine.execute_with_portfolio(req, executed_at=ts)
        assert execution.status == "failed"
        assert execution.execution_outcome == "failed_with_exposure"
        assert execution.has_residual_exposure is True
        # Leg 1 actual fill is preserved and settled, not fabricated or reversed
        assert state.balances["binance:BTC"].total == Decimal("0.00999")
        assert state.balances["kraken:BTC"].total == Decimal("0.02")
        assert state.balances["kraken:BTC"].reserved == Decimal("0")
        assert portfolio.reconcile(checked_at=ts).is_reconciled is True

    def test_multi_leg_distinct_partial_fills_settled_once_and_reconciled(self) -> None:
        ts = _now()
        evaluated = TestEnginePortfolioIntegration()._cross_eval()
        # Cross-exchange opportunity requests:
        #   leg 1 (buy binance BTC/USDT):  0.01 BTC
        #   leg 2 (sell kraken BTC/USDT):  0.00999 BTC
        # Order books only supply:
        #   binance ask: 0.006 BTC (partial fill #1)
        #   kraken bid:  0.004 BTC (partial fill #2)
        portfolio = PortfolioLedger(
            "p-multi-part",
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
                asks=(OrderBookLevel(price=Decimal("60000"), quantity=Decimal("0.006")),),
                timestamp=ts,
            ),
            OrderBookSnapshot(
                exchange="kraken",
                symbol="BTC/USDT",
                bids=(OrderBookLevel(price=Decimal("61500"), quantity=Decimal("0.004")),),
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
            allow_partial_fills=True,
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
            opportunity_id="eng-mpart-1",
            risk_decision=evaluated,
            requested_at=ts,
        )

        execution, state = engine.execute_with_portfolio(req, executed_at=ts)

        # Execution status & conservative exposure flag
        assert execution.status == "partially_executed"
        assert execution.execution_outcome == "partial_with_exposure"
        assert execution.execution_outcome != "completed"
        assert execution.has_residual_exposure is True

        # Distinct requested and filled quantities; no unfilled quantities fabricated
        buy_order, sell_order = execution.orders
        assert buy_order.status == "partially_filled"
        assert sell_order.status == "partially_filled"
        assert buy_order.requested_quantity == Decimal("0.01")
        assert sell_order.requested_quantity == Decimal("0.00999")
        assert len(execution.fills) == 2

        buy_fill, sell_fill = execution.fills
        assert buy_fill.filled_quantity == Decimal("0.006")
        assert sell_fill.filled_quantity == Decimal("0.004")

        # Each fill settled exactly once (re-settling must raise)
        trade_debit_fills = [
            e.fill_id for e in portfolio.entries if e.entry_type == "trade_debit"
        ]
        assert trade_debit_fills == [buy_fill.fill_id, sell_fill.fill_id]
        with pytest.raises(ExecutionValidationError, match="DUPLICATE_FILL_SETTLEMENT"):
            portfolio.settle_execution(execution, timestamp=ts)

        # Balances reflect actual fills only; unused reservations released
        expected_buy_fee = Decimal("0.006") * Decimal("0.001")  # 0.000006 BTC
        expected_sell_notional = Decimal("0.004") * Decimal("61500")  # 246 USDT
        expected_sell_fee = expected_sell_notional * Decimal("0.002")  # 0.492 USDT

        assert state.balances["binance:USDT"].total == Decimal("1000") - Decimal("360")
        assert state.balances["binance:BTC"].total == Decimal("0.006") - expected_buy_fee
        assert state.balances["kraken:BTC"].total == Decimal("0.02") - Decimal("0.004")
        assert state.balances["kraken:USDT"].total == expected_sell_notional - expected_sell_fee

        for bal in state.balances.values():
            assert bal.total >= Decimal("0")
            assert bal.available >= Decimal("0")
            assert bal.reserved == Decimal("0")
            assert bal.total == bal.available + bal.reserved

        # Positions reflect actual fills (Kraken sell is untracked initial inventory)
        assert portfolio.positions["binance:BTC/USDT"].quantity == Decimal("0.006") - expected_buy_fee
        assert portfolio.positions["binance:BTC/USDT"].cost_basis == Decimal("360")
        assert portfolio.positions["kraken:BTC/USDT"].quantity == Decimal("0")
        assert portfolio.positions["kraken:BTC/USDT"].untracked_sold_quantity == Decimal("0.004")
        assert portfolio.positions["kraken:BTC/USDT"].realized_pnl == Decimal("0")

        # Reconciliation succeeds
        report = portfolio.reconcile(checked_at=ts)
        assert report.is_reconciled is True
        assert report.issues == ()


