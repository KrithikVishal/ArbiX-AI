"""Offline unit tests for Milestone 3.3 liquidity consumption ledger and market identity validation."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock

import pytest

from app.data.models import OrderBookSnapshot
from app.data.validator import MarketDataValidator
from app.exchanges.factory import create_exchange
from app.risk.fees import FeeSchedule
from app.strategies.cycle_finder import find_triangular_cycles
from app.strategies.opportunity import MarketConstraints
from app.strategies.triangular import (
    ConversionError,
    TriangularArbitrageEngine,
    _LiquidityLedger,
    _value_residual_in_start_asset,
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


class TestLiquidityLedgerConsumption:
    def test_partial_bid_consumption_leaves_only_remaining_quantity(self) -> None:
        t = _now()
        eth_book = _book(
            "binance",
            "ETH/USDT",
            [["3680", "0.265"], ["3600", "1.0"]],
            [["3690", "10"]],
            t,
        )
        ledger = _LiquidityLedger({"ETH/USDT": eth_book})

        # Leg consumes 0.26 ETH from 3680 bid level (leaving 0.005 @ 3680 + 1.0 @ 3600)
        res = convert_using_order_book(
            eth_book,
            input_asset="ETH",
            input_amount=Decimal("0.26"),
            fee_rate=Decimal("0"),
            ledger=ledger,
        )
        assert res.gross_output_amount == Decimal("0.26") * Decimal("3680")

        # Residual valuation of 0.01 ETH must take 0.005 @ 3680 + 0.005 @ 3600
        # = 18.40 + 18.00 = 36.40 (NOT 0.01 * 3680 = 36.80!)
        val, reason = _value_residual_in_start_asset(
            "ETH",
            Decimal("0.01"),
            "USDT",
            exchange="binance",
            order_books={"ETH/USDT": eth_book},
            validator=MarketDataValidator(max_age_seconds=15),
            ledger=ledger,
            reference_timestamps=(t,),
            now=t,
        )
        assert reason is None
        assert val == Decimal("36.400")

        # Original snapshot was NOT mutated.
        assert eth_book.bids[0].quantity == Decimal("0.265")
        assert eth_book.bids[1].quantity == Decimal("1.0")

    def test_exhausted_bid_level_cannot_be_reused_by_residual_valuation(self) -> None:
        t = _now()
        # ETH/USDT has exactly 0.26 ETH on bids.
        # Leg 3 sells 0.26 ETH, exhausting bids completely.
        # Leftover residual 0.00973 ETH MUST fail valuation!
        books = {
            "BTC/USDT": _book("binance", "BTC/USDT", [["89900", "10"]], [["90000", "10"]], t),
            "ETH/BTC": _book("binance", "ETH/BTC", [["0.0399", "100"]], [["0.0400", "100"]], t),
            "ETH/USDT": _book("binance", "ETH/USDT", [["3680", "0.26"]], [["3690", "100"]], t),
        }
        constraints = {
            "BTC/USDT": _complete_constraints(amount_precision=3, min_amount="0.001", min_cost="10"),
            "ETH/BTC": _complete_constraints(amount_precision=2, min_amount="0.01", min_cost="0.0001"),
            "ETH/USDT": _complete_constraints(amount_precision=2, min_amount="0.01", min_cost="10"),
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
        opp = engine.evaluate_cycle(cycle, books, Decimal("1000"), constraints_by_symbol=constraints, now=t)

        assert opp.residual_valuation_status == "partial"
        assert any(r.asset == "ETH" for r in opp.unvalued_residuals)
        assert opp.total_portfolio_value is None
        assert opp.net_profit is None
        assert opp.net_return_percent is None
        assert opp.is_mathematically_profitable is False
        assert opp.execution_eligibility == "rejected"
        # Original snapshot untouched.
        assert books["ETH/USDT"].bids[0].quantity == Decimal("0.26")

    def test_ask_side_liquidity_consumption_and_exhaustion(self) -> None:
        t = _now()
        inv_book = _book(
            "binance",
            "USDT/AAA",
            [["99", "1"]],
            [["100", "1"], ["110", "1"]],
            t,
        )
        ledger = _LiquidityLedger({"USDT/AAA": inv_book})

        # First conversion spends 100 AAA, exhausting level 1 (1 USDT @ 100).
        res = convert_using_order_book(
            inv_book,
            input_asset="AAA",
            input_amount=Decimal("100"),
            fee_rate=Decimal("0"),
            ledger=ledger,
        )
        assert res.gross_output_amount == Decimal("1")

        # Valuation of 110 AAA must consume level 2 (1 USDT @ 110), returning 1 USDT.
        val, reason = _value_residual_in_start_asset(
            "AAA",
            Decimal("110"),
            "USDT",
            exchange="binance",
            order_books={"USDT/AAA": inv_book},
            validator=MarketDataValidator(max_age_seconds=15),
            ledger=ledger,
            reference_timestamps=(t,),
            now=t,
        )
        assert reason is None
        assert val == Decimal("1")

        # Second valuation sees exhausted asks and fails.
        val2, reason2 = _value_residual_in_start_asset(
            "AAA",
            Decimal("10"),
            "USDT",
            exchange="binance",
            order_books={"USDT/AAA": inv_book},
            validator=MarketDataValidator(max_age_seconds=15),
            ledger=ledger,
            reference_timestamps=(t,),
            now=t,
        )
        assert val2 is None
        assert reason2 is not None and (
            "INSUFFICIENT_LIQUIDITY" in reason2 or "EMPTY_ORDER_BOOK" in reason2
        )
        assert inv_book.asks[0].quantity == Decimal("1")
        assert inv_book.asks[1].quantity == Decimal("1")

    def test_multiple_conversions_consuming_same_price_level(self) -> None:
        book = _book("binance", "BTC/USDT", [["90000", "1.0"]], [["90100", "1.0"]])
        ledger = _LiquidityLedger({"BTC/USDT": book})

        r1 = convert_using_order_book(
            book, input_asset="BTC", input_amount=Decimal("0.4"), fee_rate=Decimal("0"), ledger=ledger
        )
        r2 = convert_using_order_book(
            book, input_asset="BTC", input_amount=Decimal("0.5"), fee_rate=Decimal("0"), ledger=ledger
        )
        assert r1.gross_output_amount == Decimal("36000")
        assert r2.gross_output_amount == Decimal("45000")

        with pytest.raises(ConversionError) as exc_info:
            convert_using_order_book(
                book, input_asset="BTC", input_amount=Decimal("0.2"), fee_rate=Decimal("0"), ledger=ledger
            )
        assert exc_info.value.code == "INSUFFICIENT_LIQUIDITY"
        # Original snapshot still has full 1.0 BTC on bids.
        assert book.bids[0].quantity == Decimal("1.0")

    def test_gross_and_fee_inclusive_simulations_use_independent_ledgers(self) -> None:
        t = _now()
        # ETH/USDT has 0.27 ETH on bids (just enough for leg3 0.26 + residual 0.00973 = 0.26973)
        # If gross-reference shared the fee ledger, it would fail with INSUFFICIENT_LIQUIDITY!
        books = {
            "BTC/USDT": _book("binance", "BTC/USDT", [["89900", "10"]], [["90000", "10"]], t),
            "ETH/BTC": _book("binance", "ETH/BTC", [["0.0399", "100"]], [["0.0400", "100"]], t),
            "ETH/USDT": _book("binance", "ETH/USDT", [["3680", "0.27"]], [["3690", "100"]], t),
        }
        constraints = {
            "BTC/USDT": _complete_constraints(amount_precision=3, min_amount="0.001", min_cost="10"),
            "ETH/BTC": _complete_constraints(amount_precision=2, min_amount="0.01", min_cost="0.0001"),
            "ETH/USDT": _complete_constraints(amount_precision=2, min_amount="0.01", min_cost="10"),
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
        opp = engine.evaluate_cycle(cycle, books, Decimal("1000"), constraints_by_symbol=constraints, now=t)

        assert opp.residual_valuation_status == "complete"
        assert opp.total_portfolio_value is not None
        assert opp.gross_profit is not None
        assert opp.total_fees is not None
        assert opp.gross_profit > opp.net_profit


class TestSymbolIdentityValidation:
    def test_cycle_book_symbol_mismatch_rejected(self) -> None:
        t = _now()
        books = {
            "BTC/USDT": _book("binance", "BTC/USDT", [["89900", "10"]], [["90000", "10"]], t),
            # Dict key is ETH/BTC, exchange is binance, but internal symbol is WRONG!
            "ETH/BTC": _book("binance", "SOL/BTC", [["0.0399", "100"]], [["0.0400", "100"]], t),
            "ETH/USDT": _book("binance", "ETH/USDT", [["3680", "100"]], [["3690", "100"]], t),
        }
        cycle = next(
            c
            for c in find_triangular_cycles("binance", list(books.keys()), start_asset="USDT")
            if c.path == "USDT -> BTC -> ETH -> USDT"
        )
        engine = TriangularArbitrageEngine(
            fee_schedule=FeeSchedule(exchange_taker_fees={"binance": Decimal("0.001")}),
            validator=MarketDataValidator(max_age_seconds=15),
        )
        opp = engine.evaluate_cycle(cycle, books, Decimal("1000"), now=t)
        assert opp.is_mathematically_profitable is False
        assert opp.execution_eligibility == "rejected"
        assert any("SYMBOL_MISMATCH" in r for r in opp.rejection_reasons)

    def test_valuation_book_symbol_mismatch_rejected(self) -> None:
        t = _now()
        wrong_symbol_book = _book("binance", "ETH/USDT", [["90000", "1"]], [["90100", "1"]], t)
        val, reason = _value_residual_in_start_asset(
            "BTC",
            Decimal("0.1"),
            "USDT",
            exchange="binance",
            order_books={"BTC/USDT": wrong_symbol_book},
            validator=MarketDataValidator(max_age_seconds=15),
            now=t,
        )
        assert val is None
        assert reason is not None and "SYMBOL_MISMATCH" in reason


class TestPositiveSpotMetadataClassification:
    def test_rejects_missing_non_dict_and_ambiguous_metadata(self) -> None:
        client = MagicMock()
        client.enableRateLimit = True
        client.markets = {
            "BTC/USDT": {"active": True, "spot": True, "type": "spot"},
            "ETH/USDT": {"active": True, "type": "spot"},
            "LTC/USDT": {"active": True, "spot": True},
            # Must ALL be rejected:
            "UNKNOWN/USDT": {"active": True},
            "EMPTY/USDT": {},
            "NONE/USDT": None,
            "BAD/USDT": "not-a-dict",
            "AMBIGUOUS/USDT": {"active": True, "spot": True, "type": "swap"},
            "DERIV/USDT": {"active": True, "spot": False, "type": "spot"},
            "PERP/USDT:USDT": {"active": True, "spot": True, "type": "spot"},
            "INACTIVE/USDT": {"active": False, "spot": True, "type": "spot"},
        }
        adapter = create_exchange("binance", client=client)
        supported = adapter.get_supported_symbols()
        assert supported == ("BTC/USDT", "ETH/USDT", "LTC/USDT")
