"""Unit tests for immutable historical market data models (Milestone 10.1)."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.historical import (
    CandleRecord,
    HistoricalOrderBookSnapshotEvent,
    IncrementalOrderBookDeltaEvent,
    TradeRecord,
)

T0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
T1 = datetime(2026, 9, 1, 12, 1, 0, tzinfo=timezone.utc)


def test_exact_decimal_rejects_binary_float_and_bool() -> None:
    with pytest.raises(ValidationError, match="binary float"):
        TradeRecord(
            exchange="binance",
            symbol="BTC/USDT",
            exchange_timestamp_utc=T0,
            price=60000.1,  # type: ignore[arg-type]
            quantity="0.5",
        )
    with pytest.raises(ValidationError, match="not bool"):
        TradeRecord(
            exchange="binance",
            symbol="BTC/USDT",
            exchange_timestamp_utc=T0,
            price=True,  # type: ignore[arg-type]
            quantity="0.5",
        )
    t = TradeRecord(
        exchange="Binance",
        symbol="btc/usdt",
        exchange_timestamp_utc=T0,
        price="60000.1234567890",
        quantity="0.00050000",
        side="buy",
    )
    assert t.exchange == "binance"
    assert t.symbol == "BTC/USDT"
    assert t.price == Decimal("60000.1234567890")
    assert t.quantity == Decimal("0.00050000")
    assert t.model_dump(mode="json")["price"] == "60000.1234567890"


def test_session_fields_and_timestamp_invariants() -> None:
    with pytest.raises(ValidationError, match="At least one"):
        TradeRecord(
            exchange="binance",
            symbol="BTC/USDT",
            price="100",
            quantity="1",
        )
    with pytest.raises(ValidationError, match="capture_sequence requires collector_session_id"):
        TradeRecord(
            exchange="binance",
            symbol="BTC/USDT",
            ingestion_timestamp_utc=T0,
            capture_sequence=1,
            price="100",
            quantity="1",
        )
    with pytest.raises(ValidationError, match="naive datetimes"):
        TradeRecord(
            exchange="binance",
            symbol="BTC/USDT",
            exchange_timestamp_utc="2026-09-01T12:00:00",
            price="100",
            quantity="1",
        )


def test_candle_ohlc_and_snapshot_crossed_book_validation() -> None:
    with pytest.raises(ValidationError, match="high must be"):
        CandleRecord(
            exchange="binance",
            symbol="BTC/USDT",
            timeframe="1m",
            open_time_utc=T0,
            close_time_utc=T1,
            exchange_timestamp_utc=T1,
            open="100",
            high="99",
            low="95",
            close="98",
            volume="10",
        )

    with pytest.raises(ValidationError, match="Crossed order book"):
        HistoricalOrderBookSnapshotEvent(
            exchange="binance",
            symbol="BTC/USDT",
            ingestion_timestamp_utc=T0,
            bids=[{"price": "60001", "quantity": "1"}],
            asks=[{"price": "60000", "quantity": "1"}],
        )

    delta = IncrementalOrderBookDeltaEvent(
        exchange="binance",
        symbol="BTC/USDT",
        exchange_timestamp_utc=T0,
        first_update_id=10,
        final_update_id=12,
        prev_final_update_id=9,
    )
    assert delta.event_type == "orderbook_delta"
