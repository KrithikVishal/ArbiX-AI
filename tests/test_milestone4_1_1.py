"""Deterministic tests for Milestone 4.1.1 normalized capital identifier collisions."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from app.data.models import OrderBookSnapshot
from app.risk.fees import FeeSchedule
from app.strategies.cross_exchange import CrossExchangeArbitrageEngine
from app.strategies.opportunity import MarketConstraints


def _now() -> datetime:
    return datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)


def _book(
    exchange: str,
    symbol: str,
    bids: list[list[str]],
    asks: list[list[str]],
) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        exchange=exchange,
        symbol=symbol,
        bids=bids,
        asks=asks,
        timestamp=_now(),
    )


def _complete_constraints() -> MarketConstraints:
    return MarketConstraints(
        min_amount=Decimal("0.0001"),
        min_cost=Decimal("5"),
        amount_precision=6,
        amount_precision_mode="decimal_places",
    )


def _evaluate(available_balances: object):
    t = _now()
    buy_book = _book("binance", "BTC/USDT", [["89900", "2"]], [["90000", "2"]])
    sell_book = _book("kraken", "BTC/USDT", [["91000", "2"]], [["91100", "2"]])
    c = _complete_constraints()
    engine = CrossExchangeArbitrageEngine(
        fee_schedule=FeeSchedule(
            exchange_taker_fees={"binance": Decimal("0.001"), "kraken": Decimal("0.001")}
        ),
        min_profit_percent=Decimal("0.30"),
    )
    return engine.evaluate_direction(
        symbol="BTC/USDT",
        buy_exchange="binance",
        sell_exchange="kraken",
        buy_book=buy_book,
        sell_book=sell_book,
        quote_amount=Decimal("9000"),
        buy_constraints=c,
        sell_constraints=c,
        available_balances=available_balances,  # type: ignore[arg-type]
        now=t,
    )


@pytest.mark.parametrize(
    "colliding_balances",
    [
        # 1. Duplicate normalized exchange identifiers
        {"Binance": {"USDT": "10000"}, "binance": {"USDT": "0"}, "kraken": {"BTC": "1"}},
        # 2. Reversed insertion order for exchange collision
        {"binance": {"USDT": "0"}, "Binance": {"USDT": "10000"}, "kraken": {"BTC": "1"}},
        # 3. Duplicate normalized asset identifiers on buy exchange
        {"binance": {"USDT": "10000", "usdt": "0"}, "kraken": {"BTC": "1"}},
        # 4. Reversed insertion order for asset collision
        {"binance": {"usdt": "0", "USDT": "10000"}, "kraken": {"BTC": "1"}},
        # 5. Duplicate normalized asset identifiers on sell exchange
        {"binance": {"USDT": "10000"}, "kraken": {"BTC": "1", " btc ": "0"}},
        # 6. Both exchange and asset collisions together
        {
            "Binance": {"USDT": "10000", "usdt": "0"},
            "binance": {"USDT": "10000"},
            "kraken": {"BTC": "1", "btc": "0"},
        },
    ],
)
def test_rejects_normalized_capital_identifier_collisions(colliding_balances: object) -> None:
    opp = _evaluate(colliding_balances)
    assert opp.capital_availability_status == "unverified"
    assert opp.execution_eligibility != "eligible"
    assert any("INVALID_CAPITAL_BALANCE" in r for r in opp.rejection_reasons)


def test_valid_non_colliding_capital_mapping_remains_available_and_eligible() -> None:
    opp = _evaluate(
        {
            "Binance": {"usdt": "10000", "eth": "5"},
            "Kraken": {"btc": "1", "sol": "10"},
        }
    )
    assert opp.capital_availability_status == "available"
    assert opp.execution_eligibility == "eligible"
