"""Offline unit tests for Milestone 3.1 execution accounting and integration fixes."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from app.data.collector import DEFAULT_TRIANGULAR_SYMBOLS, MarketDataCollector
from app.data.models import OrderBookSnapshot
from app.data.validator import MarketDataValidator
from app.exchanges.factory import create_exchange
from app.risk.fees import FeeSchedule
from app.strategies.cycle_finder import find_triangular_cycles
from app.strategies.opportunity import MarketConstraints
from app.strategies.triangular import (
    ConversionError,
    TriangularArbitrageEngine,
    convert_using_order_book,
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
    amount_precision: Decimal | int = 3,
    amount_mode: str = "decimal_places",
    min_amount: Decimal = Decimal("0.001"),
    min_cost: Decimal = Decimal("10"),
) -> MarketConstraints:
    return MarketConstraints(
        min_amount=min_amount,
        min_cost=min_cost,
        amount_precision=amount_precision,
        amount_precision_mode=amount_mode,
    )


class TestPrecisionAndResidualAccounting:
    def test_buy_side_decimal_places_rounding_keeps_leftover_quote(self) -> None:
        # Ask is 90,000 USDT/BTC. Spending 90.99 USDT buys 0.001011 BTC raw,
        # which rounds down to 0.001 BTC (cost: 90.00 USDT, residual: 0.99 USDT).
        book = _book("binance", "BTC/USDT", [["89900", "1"]], [["90000", "1"]])
        constraints = _complete_constraints(amount_precision=3, amount_mode="decimal_places")

        res = convert_using_order_book(
            book,
            input_asset="USDT",
            input_amount=Decimal("90.99"),
            fee_rate=Decimal("0"),
            constraints=constraints,
        )

        assert res.direction == "buy_base"
        assert res.requested_input_amount == Decimal("90.99")
        assert res.executed_input_amount == Decimal("90.000")
        assert res.residual_input_amount == Decimal("0.990")
        assert res.requested_notional == Decimal("90.99")
        assert res.executed_notional == Decimal("90.000")
        assert res.gross_output_before_rounding > Decimal("0.001")
        assert res.gross_output_amount == Decimal("0.001")
        assert res.net_output_amount == Decimal("0.001")
        assert res.executed_input_amount + res.residual_input_amount == res.requested_input_amount
        assert res.constraints_status == "passed"

    def test_sell_side_decimal_places_rounding_keeps_leftover_base(self) -> None:
        # Selling 0.00145 BTC at precision=3 executes 0.001 BTC, leaving 0.00045 BTC residual.
        book = _book("binance", "BTC/USDT", [["90000", "1"]], [["90100", "1"]])
        constraints = _complete_constraints(amount_precision=3, amount_mode="decimal_places")

        res = convert_using_order_book(
            book,
            input_asset="BTC",
            input_amount=Decimal("0.00145"),
            fee_rate=Decimal("0"),
            constraints=constraints,
        )

        assert res.direction == "sell_base"
        assert res.requested_input_amount == Decimal("0.00145")
        assert res.executed_input_amount == Decimal("0.001")
        assert res.residual_input_amount == Decimal("0.00045")
        assert res.executed_notional == Decimal("90.000")
        assert res.requested_notional == Decimal("130.50000")
        assert res.gross_output_amount == Decimal("90.000")
        assert res.executed_input_amount + res.residual_input_amount == res.requested_input_amount

    def test_tick_size_precision_buy_and_sell(self) -> None:
        # tick_size = 0.002 BTC step
        book = _book("binance", "BTC/USDT", [["89900", "1"]], [["90000", "1"]])
        constraints = _complete_constraints(
            amount_precision=Decimal("0.002"),
            amount_mode="tick_size",
            min_amount=Decimal("0.002"),
            min_cost=Decimal("10"),
        )

        buy_res = convert_using_order_book(
            book,
            input_asset="USDT",
            input_amount=Decimal("300"),  # raw ~0.003333 BTC -> rounds down to 0.002 BTC (180 USDT)
            fee_rate=Decimal("0"),
            constraints=constraints,
        )
        assert buy_res.gross_output_amount == Decimal("0.002")
        assert buy_res.executed_input_amount == Decimal("180.000")
        assert buy_res.residual_input_amount == Decimal("120.000")

        sell_res = convert_using_order_book(
            book,
            input_asset="BTC",
            input_amount=Decimal("0.0057"),  # rounds down to 0.004 BTC
            fee_rate=Decimal("0"),
            constraints=constraints,
        )
        assert sell_res.executed_input_amount == Decimal("0.004")
        assert sell_res.residual_input_amount == Decimal("0.0017")
        assert sell_res.gross_output_amount == Decimal("359.600")

    def test_unsupported_or_ambiguous_precision_modes_rejected(self) -> None:
        # Missing mode when precision is set
        with pytest.raises(ValidationError, match="amount_precision_mode"):
            MarketConstraints(amount_precision=3)

        # Unsupported mode string
        with pytest.raises(ValidationError, match="Unsupported amount_precision_mode"):
            MarketConstraints(amount_precision=3, amount_precision_mode="significant_digits")

        # Invalid fractional decimal_places
        with pytest.raises(ValidationError, match="non-negative integer"):
            MarketConstraints(amount_precision=Decimal("2.5"), amount_precision_mode="decimal_places")

        # Invalid non-positive tick_size
        with pytest.raises(ValidationError, match="positive finite Decimal"):
            MarketConstraints(amount_precision=Decimal("0"), amount_precision_mode="tick_size")

    def test_insufficient_liquidity_or_zero_after_precision_rounding(self) -> None:
        book = _book("binance", "BTC/USDT", [["89900", "0.0005"]], [["90000", "0.0005"]])
        constraints = _complete_constraints(
            amount_precision=3,
            amount_mode="decimal_places",
            min_amount=Decimal("0.0001"),
            min_cost=Decimal("1"),
        )
        # 50 USDT buys 0.000555 BTC raw; book only has 0.0005 -> INSUFFICIENT_LIQUIDITY
        with pytest.raises(ConversionError) as exc_info:
            convert_using_order_book(
                book,
                input_asset="USDT",
                input_amount=Decimal("50"),
                fee_rate=Decimal("0"),
                constraints=constraints,
            )
        assert exc_info.value.code == "INSUFFICIENT_LIQUIDITY"

        # Small amount rounds down to zero
        big_book = _book("binance", "BTC/USDT", [["89900", "1"]], [["90000", "1"]])
        with pytest.raises(ConversionError) as exc_zero:
            convert_using_order_book(
                big_book,
                input_asset="USDT",
                input_amount=Decimal("5"),  # raw 0.0000555 BTC -> rounds to 0 at 3 decimals
                fee_rate=Decimal("0"),
                constraints=constraints,
            )
        assert exc_zero.value.code == "PRECISION_ROUNDED_ZERO"

    def test_residual_balances_carried_across_three_legs_and_valued_in_portfolio(self) -> None:
        t = _now()
        books = {
            "BTC/USDT": _book("binance", "BTC/USDT", [["89900", "10"]], [["90000", "10"]], t),
            "ETH/BTC": _book("binance", "ETH/BTC", [["0.0399", "100"]], [["0.0400", "100"]], t),
            "ETH/USDT": _book("binance", "ETH/USDT", [["3680", "100"]], [["3690", "100"]], t),
        }
        constraints = {
            "BTC/USDT": _complete_constraints(
                amount_precision=3,
                amount_mode="decimal_places",
                min_amount=Decimal("0.001"),
                min_cost=Decimal("10"),
            ),
            "ETH/BTC": _complete_constraints(
                amount_precision=2,
                amount_mode="decimal_places",
                min_amount=Decimal("0.01"),
                min_cost=Decimal("0.0001"),
            ),
            "ETH/USDT": _complete_constraints(
                amount_precision=2,
                amount_mode="decimal_places",
                min_amount=Decimal("0.01"),
                min_cost=Decimal("10"),
            ),
        }
        cycle = next(
            c
            for c in find_triangular_cycles("binance", list(books.keys()), start_asset="USDT")
            if c.path == "USDT -> BTC -> ETH -> USDT"
        )
        engine = TriangularArbitrageEngine(
            fee_schedule=FeeSchedule(exchange_taker_fees={"binance": Decimal("0.001")}),
            validator=MarketDataValidator(max_age_seconds=15),
            min_profit_percent=Decimal("0.30"),
        )
        # 1000 USDT -> 0.011 BTC (cost 990, residual 10 USDT)
        # 0.010989 BTC -> 0.27 ETH (cost 0.0108 BTC, residual 0.000189 BTC)
        # 0.26973 ETH -> 0.26 ETH (residual 0.00973 ETH)
        opp = engine.evaluate_cycle(
            cycle,
            books,
            Decimal("1000"),
            constraints_by_symbol=constraints,
            now=t,
        )
        assert opp.constraints_status == "passed"
        assert len(opp.residual_balances) >= 2
        assert opp.unvalued_residuals == ()
        assert opp.total_portfolio_value is not None
        assert opp.final_balance is not None
        assert opp.total_portfolio_value > opp.final_balance
        # Net profit must reflect total portfolio value including residuals
        assert opp.net_profit == opp.total_portfolio_value - opp.initial_investment


class TestExecutionEligibilityStatuses:
    def test_distinguishes_mathematical_profit_from_execution_eligibility(self) -> None:
        t = _now()
        books = {
            "BTC/USDT": _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]], t),
            "ETH/BTC": _book("binance", "ETH/BTC", [["0.0399", "50"]], [["0.0400", "50"]], t),
            "ETH/USDT": _book("binance", "ETH/USDT", [["3672", "50"]], [["3680", "50"]], t),
        }
        cycle = next(
            c
            for c in find_triangular_cycles("binance", list(books.keys()), start_asset="USDT")
            if c.path == "USDT -> BTC -> ETH -> USDT"
        )
        engine = TriangularArbitrageEngine(
            fee_schedule=FeeSchedule(exchange_taker_fees={"binance": Decimal("0.001")}),
            validator=MarketDataValidator(max_age_seconds=15),
            min_profit_percent=Decimal("0.30"),
        )

        # Without market constraints -> mathematically profitable, NOT execution-verified
        opp_unverified = engine.evaluate_cycle(cycle, books, Decimal("1000"), now=t)
        assert opp_unverified.is_mathematically_profitable is True
        assert opp_unverified.constraints_status == "unavailable"
        assert opp_unverified.execution_eligibility == "unverified"

        # With complete valid constraints -> eligible
        full_constraints = {
            "BTC/USDT": _complete_constraints(
                amount_precision=6, amount_mode="decimal_places", min_amount=Decimal("0.0001"), min_cost=Decimal("5")
            ),
            "ETH/BTC": _complete_constraints(
                amount_precision=6, amount_mode="decimal_places", min_amount=Decimal("0.001"), min_cost=Decimal("0.0001")
            ),
            "ETH/USDT": _complete_constraints(
                amount_precision=6, amount_mode="decimal_places", min_amount=Decimal("0.001"), min_cost=Decimal("5")
            ),
        }
        opp_eligible = engine.evaluate_cycle(
            cycle, books, Decimal("1000"), constraints_by_symbol=full_constraints, now=t
        )
        assert opp_eligible.is_mathematically_profitable is True
        assert opp_eligible.constraints_status == "passed"
        assert opp_eligible.execution_eligibility == "eligible"

        # Partial constraints (missing min_cost) -> still unavailable, unverified
        partial_constraints = {
            sym: MarketConstraints(min_amount=Decimal("0.0001")) for sym in books
        }
        opp_partial = engine.evaluate_cycle(
            cycle, books, Decimal("1000"), constraints_by_symbol=partial_constraints, now=t
        )
        assert opp_partial.is_mathematically_profitable is True
        assert opp_partial.constraints_status == "unavailable"
        assert opp_partial.execution_eligibility == "unverified"


class TestTriangularUniverseAndMarketFiltering:
    def test_default_triangular_universe_yields_cycles(self) -> None:
        cycles = find_triangular_cycles("binance", DEFAULT_TRIANGULAR_SYMBOLS, start_asset="USDT")
        assert len(cycles) >= 4
        assert "BTC/USDT" in DEFAULT_TRIANGULAR_SYMBOLS
        assert "ETH/BTC" in DEFAULT_TRIANGULAR_SYMBOLS
        assert "ETH/USDT" in DEFAULT_TRIANGULAR_SYMBOLS

    def test_collector_skips_unsupported_markets_per_exchange(self) -> None:
        now = _now()
        now_ms = int(now.timestamp() * 1000)

        client = MagicMock()
        client.enableRateLimit = True
        client.fetch_time.return_value = now_ms
        # Kraken mock supports BTC/USDT, ETH/USDT, ETH/BTC — NOT BNB/USDT or BNB/BTC
        client.markets = {
            "BTC/USDT": {"active": True, "spot": True},
            "ETH/USDT": {"active": True, "spot": True},
            "ETH/BTC": {"active": True, "spot": True},
            "OLD/USDT": {"active": False, "spot": True},
        }
        client.fetch_ticker.side_effect = lambda sym: {
            "symbol": sym,
            "bid": 100.0,
            "ask": 101.0,
            "last": 100.5,
            "baseVolume": 10.0,
            "timestamp": now_ms,
        }
        client.fetch_order_book.side_effect = lambda sym, limit=20: {
            "bids": [[100.0, 1.0]],
            "asks": [[101.0, 1.0]],
            "timestamp": now_ms,
        }

        adapter = create_exchange("kraken", client=client)
        collector = MarketDataCollector(
            [adapter],
            validator=MarketDataValidator(max_age_seconds=15),
            symbols=DEFAULT_TRIANGULAR_SYMBOLS,
            filter_by_exchange_markets=True,
        )

        snapshot = collector.collect_once(now=now)
        fetched_symbols = {t.symbol for t in snapshot.tickers}
        assert fetched_symbols == {"BTC/USDT", "ETH/USDT", "ETH/BTC"}
        assert client.fetch_ticker.call_count == 3
        assert client.fetch_order_book.call_count == 3
        assert snapshot.errors == ()
