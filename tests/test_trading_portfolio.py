"""Deterministic offline tests for Milestone 6.2 portfolio models, allocation, reservations, and reconciliation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.trading.exceptions import ExecutionValidationError
from app.trading.models import PaperOrder
from app.trading.portfolio import (
    PortfolioBalance,
    PortfolioLedger,
    PortfolioLedgerEntry,
    PortfolioState,
)


def _now() -> datetime:
    return datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)


def _order(
    *,
    order_id: str = "ord-1",
    exchange_id: str = "binance",
    symbol: str = "BTC/USDT",
    side: str = "buy",
    qty: str = "0.01",
) -> PaperOrder:
    return PaperOrder(
        order_id=order_id,
        opportunity_id="opp-1",
        exchange_id=exchange_id,
        symbol=symbol,
        side=side,  # type: ignore[arg-type]
        order_type="market",
        requested_quantity=Decimal(qty),
        status="pending",
        created_at=_now(),
        updated_at=_now(),
    )


class TestPortfolioModels:
    def test_balance_normalizes_and_enforces_equation(self) -> None:
        bal = PortfolioBalance(
            exchange_id="Binance",
            currency="usdt",
            total=Decimal("1000"),
            available=Decimal("700"),
            reserved=Decimal("300"),
            updated_at=_now(),
        )
        assert bal.exchange_id == "binance"
        assert bal.currency == "USDT"
        with pytest.raises(ValidationError):
            bal.available = Decimal("0")  # type: ignore[misc]

        with pytest.raises(ValidationError, match="Balance equation"):
            PortfolioBalance(
                exchange_id="binance",
                currency="USDT",
                total=Decimal("1000"),
                available=Decimal("700"),
                reserved=Decimal("200"),
                updated_at=_now(),
            )

    @pytest.mark.parametrize("bad", [-1, "NaN", "Infinity", True, None])
    def test_balance_rejects_invalid_amounts(self, bad: object) -> None:
        with pytest.raises(ValidationError):
            PortfolioBalance(
                exchange_id="binance",
                currency="USDT",
                total=bad,  # type: ignore[arg-type]
                available=Decimal("0"),
                reserved=Decimal("0"),
                updated_at=_now(),
            )

    def test_portfolio_state_is_deeply_immutable(self) -> None:
        bal = PortfolioBalance(
            exchange_id="binance",
            currency="USDT",
            total=Decimal("1000"),
            available=Decimal("1000"),
            reserved=Decimal("0"),
            updated_at=_now(),
        )
        state = PortfolioState(
            portfolio_id="p-1",
            balances={"binance:USDT": bal},
            total_equity={"USDT": Decimal("1000")},
            realized_pnl={},
            unrealized_pnl=None,
            created_at=_now(),
            updated_at=_now(),
        )
        with pytest.raises(TypeError):
            state.balances["binance:BTC"] = bal  # type: ignore[index]
        with pytest.raises(TypeError):
            state.total_equity["USDT"] = Decimal("0")  # type: ignore[index]
        assert state.unrealized_pnl is None


class TestInitialBalanceAllocation:
    def test_valid_multi_exchange_allocation_is_isolated(self) -> None:
        ledger = PortfolioLedger(
            "p-multi",
            {
                "Binance": {"usdt": Decimal("100"), "BTC": Decimal("0.01")},
                "kraken": {"USDT": Decimal("250"), "ETH": Decimal("0.5")},
            },
            created_at=_now(),
        )
        assert ledger.get_balance("binance", "USDT").available == Decimal("100")  # type: ignore[union-attr]
        assert ledger.get_balance("kraken", "USDT").available == Decimal("250")  # type: ignore[union-attr]
        assert ledger.get_balance("binance", "ETH") is None
        assert ledger.get_balance("kraken", "BTC") is None
        assert ledger.reconcile(checked_at=_now()).is_reconciled is True

    def test_rejects_duplicate_normalized_identifiers(self) -> None:
        with pytest.raises(ExecutionValidationError, match="DUPLICATE_EXCHANGE_BALANCE"):
            PortfolioLedger(
                "p-dup-ex",
                {"Binance": {"USDT": Decimal("100")}, "binance": {"USDT": Decimal("50")}},
                created_at=_now(),
            )
        with pytest.raises(ExecutionValidationError, match="DUPLICATE_CURRENCY_BALANCE"):
            PortfolioLedger(
                "p-dup-ccy",
                {"binance": {"USDT": Decimal("100"), "usdt": Decimal("50")}},
                created_at=_now(),
            )

    @pytest.mark.parametrize("bad", [-1, "-0.01", "NaN", "Infinity", "-Infinity", True, None, "abc"])
    def test_rejects_invalid_initial_balance_values(self, bad: object) -> None:
        with pytest.raises((ExecutionValidationError, ValueError)):
            PortfolioLedger("p-bad", {"binance": {"USDT": bad}}, created_at=_now())


class TestReservations:
    def test_buy_and_sell_reservations_and_release(self) -> None:
        ledger = PortfolioLedger(
            "p-res",
            {"binance": {"USDT": Decimal("1000"), "BTC": Decimal("0.05")}},
            created_at=_now(),
        )
        buy_order = _order(order_id="b1", side="buy", qty="0.01")
        reserved_quote = ledger.reserve_for_order(
            buy_order,
            estimated_price=Decimal("60000"),
            fee_rate=Decimal("0.001"),
            slippage_buffer_percent=Decimal("1"),
            execution_id="exec-1",
            timestamp=_now(),
        )
        assert reserved_quote == Decimal("606.00")
        usdt = ledger.get_balance("binance", "USDT")
        assert usdt is not None
        assert usdt.total == Decimal("1000")
        assert usdt.available == Decimal("394.00")
        assert usdt.reserved == Decimal("606.00")

        # Sell reservation on base asset
        sell_order = _order(order_id="s1", side="sell", qty="0.02")
        reserved_base = ledger.reserve_for_order(
            sell_order,
            estimated_price=Decimal("60000"),
            fee_rate=Decimal("0.001"),
            execution_id="exec-1",
            timestamp=_now(),
        )
        assert reserved_base == Decimal("0.02")
        btc = ledger.get_balance("binance", "BTC")
        assert btc is not None
        assert btc.available == Decimal("0.03")
        assert btc.reserved == Decimal("0.02")

        # Release buy reservation
        ledger.release_reservation("b1", execution_id="exec-1", timestamp=_now())
        assert ledger.get_balance("binance", "USDT").available == Decimal("1000")  # type: ignore[union-attr]
        assert ledger.get_balance("binance", "USDT").reserved == Decimal("0")  # type: ignore[union-attr]
        assert ledger.reconcile(checked_at=_now()).is_reconciled is True

    def test_prevents_double_spending_and_insufficient_or_wrong_exchange_balances(self) -> None:
        ledger = PortfolioLedger(
            "p-ds",
            {"binance": {"USDT": Decimal("700"), "BTC": Decimal("0.01")}},
            created_at=_now(),
        )
        o1 = _order(order_id="o1", side="buy", qty="0.01")
        o2 = _order(order_id="o2", side="buy", qty="0.01")
        ledger.reserve_for_order(
            o1,
            estimated_price=Decimal("60000"),
            fee_rate=Decimal("0.001"),
            execution_id="exec-1",
            timestamp=_now(),
        )
        # Competing order fails because only 100 USDT remains available
        with pytest.raises(ExecutionValidationError, match="INSUFFICIENT_BALANCE"):
            ledger.reserve_for_order(
                o2,
                estimated_price=Decimal("60000"),
                fee_rate=Decimal("0.001"),
                execution_id="exec-1",
                timestamp=_now(),
            )
        # Duplicate reservation on same order_id fails
        with pytest.raises(ExecutionValidationError, match="DUPLICATE_RESERVATION"):
            ledger.reserve_for_order(
                o1,
                estimated_price=Decimal("60000"),
                fee_rate=Decimal("0.001"),
                execution_id="exec-1",
                timestamp=_now(),
            )
        # Wrong exchange fails (missing balance)
        o_kraken = _order(order_id="ok", exchange_id="kraken", side="buy", qty="0.001")
        with pytest.raises(ExecutionValidationError, match="INSUFFICIENT_BALANCE"):
            ledger.reserve_for_order(
                o_kraken,
                estimated_price=Decimal("60000"),
                fee_rate=Decimal("0.001"),
                execution_id="exec-1",
                timestamp=_now(),
            )
        assert ledger.reconcile(checked_at=_now()).is_reconciled is True


class TestReconciliationIntegrity:
    def test_detects_corrupted_ledger_balance_mismatch_and_duplicate_entry(self) -> None:
        ledger = PortfolioLedger(
            "p-rec",
            {"binance": {"USDT": Decimal("500")}},
            created_at=_now(),
        )
        assert ledger.reconcile(checked_at=_now()).is_reconciled is True

        # Simulate corruption directly on private state to verify reconcile catches it
        corrupted = ledger._balances[("binance", "USDT")].model_copy(
            update={"total": Decimal("600"), "available": Decimal("600")}
        )
        ledger._balances[("binance", "USDT")] = corrupted
        report = ledger.reconcile(checked_at=_now())
        assert report.is_reconciled is False
        assert any("LEDGER_BALANCE_MISMATCH" in i for i in report.issues)

        # Duplicate ledger entry ID
        dup_entry = PortfolioLedgerEntry(
            entry_id=ledger._entries[0].entry_id,
            exchange_id="binance",
            currency="USDT",
            entry_type="initial_balance",
            amount=Decimal("1"),
            timestamp=_now() + timedelta(seconds=1),
        )
        ledger._entries.append(dup_entry)
        report2 = ledger.reconcile(checked_at=_now())
        assert report2.is_reconciled is False
        assert any("DUPLICATE_LEDGER_ENTRY" in i for i in report2.issues)
