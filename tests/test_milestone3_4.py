"""Offline unit tests for Milestone 3.4 fee-aware residual portfolio valuation."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from app.data.models import OrderBookSnapshot
from app.data.validator import MarketDataValidator
from app.risk.fees import FeeSchedule
from app.strategies.cycle_finder import find_triangular_cycles
from app.strategies.opportunity import MarketConstraints
from app.strategies.triangular import (
    TriangularArbitrageEngine,
    _LiquidityLedger,
    _value_residual_in_start_asset,
)


def _now() -> datetime:
    return datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)


def _book(
    exchange: str,
    symbol: str,
    bids: list[list[str]],
    asks: list[list[str]],
    ts: datetime | None = None,
) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        exchange=exchange,
        symbol=symbol,
        bids=bids,
        asks=asks,
        timestamp=ts or _now(),
    )


def _complete_constraints(
    *,
    amount_precision: int,
    min_amount: str,
    min_cost: str,
) -> MarketConstraints:
    return MarketConstraints(
        min_amount=Decimal(min_amount),
        min_cost=Decimal(min_cost),
        amount_precision=amount_precision,
        amount_precision_mode="decimal_places",
    )


class TestFeeAwareResidualValuation:
    def test_direct_residual_valuation_deducts_taker_fee_from_output(self) -> None:
        t = _now()
        book = _book("binance", "BTC/USDT", [["90000", "1"]], [["90100", "1"]], t)
        val, reason = _value_residual_in_start_asset(
            "BTC",
            Decimal("0.1"),
            "USDT",
            exchange="binance",
            order_books={"BTC/USDT": book},
            validator=MarketDataValidator(max_age_seconds=15),
            fee_rate=Decimal("0.002"),
            reference_timestamps=(t,),
            now=t,
        )
        # Gross = 9000 USDT, fee = 18 USDT (0.2%), net = 8982 USDT
        assert reason is None
        assert val == Decimal("8982.000")

    def test_inverse_residual_valuation_deducts_taker_fee_from_output(self) -> None:
        t = _now()
        book = _book("binance", "USDT/AAA", [["99", "1"]], [["100", "1"], ["110", "2"]], t)
        val, reason = _value_residual_in_start_asset(
            "AAA",
            Decimal("155"),
            "USDT",
            exchange="binance",
            order_books={"USDT/AAA": book},
            validator=MarketDataValidator(max_age_seconds=15),
            fee_rate=Decimal("0.01"),
            reference_timestamps=(t,),
            now=t,
        )
        # Gross = 1.0 + 0.5 = 1.5 USDT, fee = 0.015 USDT (1%), net = 1.485 USDT
        assert reason is None
        assert val == Decimal("1.485")

    def test_zero_fee_residual_valuation_matches_gross_value(self) -> None:
        t = _now()
        book = _book("binance", "BTC/USDT", [["90000", "1"]], [["90100", "1"]], t)
        val, reason = _value_residual_in_start_asset(
            "BTC",
            Decimal("0.1"),
            "USDT",
            exchange="binance",
            order_books={"BTC/USDT": book},
            validator=MarketDataValidator(max_age_seconds=15),
            fee_rate=Decimal("0"),
            reference_timestamps=(t,),
            now=t,
        )
        assert reason is None
        assert val == Decimal("9000")

    def test_residual_valuation_does_not_double_deduct_fee(self) -> None:
        t = _now()
        book = _book("binance", "ETH/USDT", [["3000", "2"]], [["3010", "2"]], t)
        ledger = _LiquidityLedger({"ETH/USDT": book})
        fee = Decimal("0.005")
        val, reason = _value_residual_in_start_asset(
            "ETH",
            Decimal("1"),
            "USDT",
            exchange="binance",
            order_books={"ETH/USDT": book},
            validator=MarketDataValidator(max_age_seconds=15),
            fee_rate=fee,
            ledger=ledger,
            reference_timestamps=(t,),
            now=t,
        )
        assert reason is None
        # Exactly one fee deduction: 3000 * (1 - 0.005) = 2985 (NOT 2970.075)
        assert val == Decimal("2985.000")
        assert val != Decimal("3000") * (Decimal("1") - fee) * (Decimal("1") - fee)

    @pytest.mark.parametrize(
        "bad_fee",
        [Decimal("-0.001"), Decimal("1.0"), Decimal("1.5"), Decimal("NaN"), Decimal("Infinity")],
    )
    def test_rejects_invalid_fee_rates(self, bad_fee: Decimal) -> None:
        t = _now()
        book = _book("binance", "BTC/USDT", [["90000", "1"]], [["90100", "1"]], t)
        with pytest.raises(ValueError):
            _value_residual_in_start_asset(
                "BTC",
                Decimal("0.1"),
                "USDT",
                exchange="binance",
                order_books={"BTC/USDT": book},
                validator=MarketDataValidator(max_age_seconds=15),
                fee_rate=bad_fee,
                now=t,
            )

    def test_insufficient_liquidity_with_fee_still_returns_incomplete(self) -> None:
        t = _now()
        book = _book("binance", "BTC/USDT", [["90000", "0.05"]], [["90100", "1"]], t)
        val, reason = _value_residual_in_start_asset(
            "BTC",
            Decimal("0.1"),
            "USDT",
            exchange="binance",
            order_books={"BTC/USDT": book},
            validator=MarketDataValidator(max_age_seconds=15),
            fee_rate=Decimal("0.001"),
            reference_timestamps=(t,),
            now=t,
        )
        assert val is None
        assert reason is not None and "INSUFFICIENT_LIQUIDITY" in reason

    def test_end_to_end_residual_liquidation_fee_turns_profit_into_loss(self) -> None:
        # Synthetic scenario engineered so that:
        # - Leg 1: 100 USDT -> 1 BTC (gross 1, precision 0 -> 1 BTC), fee 0.1% -> 0.999 BTC?
        # Use coarse precision so a LARGE residual remains to be liquidated!
        # Leg 1: 1000 USDT -> buy BTC/USDT @ 100 -> 10 BTC (cost 1000, residual 0)
        #        fee 0.005 -> 9.95 BTC
        # Leg 2: 9.95 BTC -> buy ETH/BTC @ 1 (precision 0 -> 9 ETH, cost 9 BTC, residual 0.95 BTC)
        #        fee 0.005 -> 8.955 ETH
        # Leg 3: 8.955 ETH -> sell ETH/USDT @ 102 (precision 0 -> 8 ETH -> 816 USDT, residual 0.955 ETH)
        #        fee 0.005 -> 811.92 USDT
        # Residuals:
        #   0.95 BTC @ bid 99.9 -> gross 94.905 USDT
        #   0.955 ETH @ bid 102 -> gross 97.410 USDT
        # WITHOUT residual fees: 811.92 + 94.905 + 97.410 = 1004.235 USDT (+4.235 profit!)
        # With higher residual fee rate (e.g., 0.03 = 3%):
        #   Wait: legs also pay 3%. So check exact fee impact directly by comparing
        #   opp with net residual fee vs gross residual calculation on the EXACT same leg outputs.
        t = _now()
        books = {
            "BTC/USDT": _book("binance", "BTC/USDT", [["99.9", "100"]], [["100", "100"]], t),
            "ETH/BTC": _book("binance", "ETH/BTC", [["0.99", "100"]], [["1", "100"]], t),
            "ETH/USDT": _book("binance", "ETH/USDT", [["102", "100"]], [["103", "100"]], t),
        }
        constraints = {
            "BTC/USDT": _complete_constraints(amount_precision=0, min_amount="1", min_cost="1"),
            "ETH/BTC": _complete_constraints(amount_precision=0, min_amount="1", min_cost="1"),
            "ETH/USDT": _complete_constraints(amount_precision=0, min_amount="1", min_cost="1"),
        }
        cycle = next(
            c
            for c in find_triangular_cycles("binance", list(books.keys()), start_asset="USDT")
            if c.path == "USDT -> BTC -> ETH -> USDT"
        )
        fee_rate = Decimal("0.005")
        engine = TriangularArbitrageEngine(
            fee_schedule=FeeSchedule(exchange_taker_fees={"binance": fee_rate}),
            validator=MarketDataValidator(max_age_seconds=15),
            min_profit_percent=Decimal("0"),
        )
        opp = engine.evaluate_cycle(
            cycle, books, Decimal("1000"), constraints_by_symbol=constraints, now=t
        )

        # Compute what total_portfolio_value WOULD have been WITHOUT residual liquidation fees:
        # final_start = 811.92, btc_residual = 0.95 * 99.9 = 94.905, eth_residual = 0.955 * 102 = 97.410
        assert opp.final_balance == Decimal("811.920")
        unfeed_residual_value = Decimal("0.95") * Decimal("99.9") + Decimal("0.955") * Decimal("102")
        feed_residual_value = unfeed_residual_value * (Decimal("1") - fee_rate)

        assert opp.total_portfolio_value == opp.final_balance + feed_residual_value
        assert opp.total_portfolio_value < opp.final_balance + unfeed_residual_value
        # With exact consistency: gross_profit - total_fees == net_profit
        assert opp.gross_profit is not None
        assert opp.total_fees is not None
        assert opp.net_profit is not None
        assert opp.gross_profit - opp.total_fees == opp.net_profit

        # Now prove the exact threshold flip: with fee_rate=0.005 and gross BTC bid tuned to 99.4,
        # without residual fee total is 811.92 + 94.43 + 97.41 = 1003.76;
        # use tighter ETH bid 100.2 so WITHOUT residual fee total > 1000 (+0.059),
        # and WITH residual fee total < 1000 (-0.90)!
        tight_books = {
            "BTC/USDT": _book("binance", "BTC/USDT", [["99.9", "100"]], [["100", "100"]], t),
            "ETH/BTC": _book("binance", "ETH/BTC", [["0.99", "100"]], [["1", "100"]], t),
            "ETH/USDT": _book("binance", "ETH/USDT", [["101.6", "100"]], [["103", "100"]], t),
        }
        opp_tight = engine.evaluate_cycle(
            cycle, tight_books, Decimal("1000"), constraints_by_symbol=constraints, now=t
        )
        # Check exact values:
        # Leg 3: 8 * 101.6 * (1 - 0.005) = 808.736 USDT
        # Residual BTC: 0.95 * 99.9 = 94.905 gross
        # Residual ETH: 0.955 * 101.6 = 97.028 gross
        # Without residual fee: 808.736 + 94.905 + 97.028 = 1000.669 (> 1000, profitable!)
        # With 0.5% residual fee: 808.736 + (94.905 + 97.028) * 0.995 = 999.709335 (< 1000, unprofitable!)
        without_res_fee = opp_tight.final_balance + Decimal("94.905") + Decimal("97.028")
        assert without_res_fee > Decimal("1000")
        assert opp_tight.total_portfolio_value is not None
        assert opp_tight.total_portfolio_value < Decimal("1000")
        assert opp_tight.net_profit is not None and opp_tight.net_profit < Decimal("0")
        assert opp_tight.is_mathematically_profitable is False
        assert opp_tight.execution_eligibility == "rejected"
