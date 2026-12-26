"""Tests for deterministic EventScheduler ordering, contradictions, and ambiguity tracking."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from app.historical import (
    HistoricalOrderBookSnapshotEvent,
    compute_event_payload_sha256,
)
from app.replay import (
    EventScheduler,
    OrderingContradictionError,
    ReplayLimitExceededError,
    ScheduledEnvelope,
)


def _env(
    *,
    exchange: str,
    symbol: str,
    ing_ts: datetime,
    ex_ts: datetime | None = None,
    session_id: str | None = "sess-alpha",
    capture_seq: int | None = 1,
    capture_mono_ns: int | None = None,
    sequence_id: int | None = None,
    bid: str = "60000",
    ask: str = "60001",
    availability_mode: str = "arrival_time",
    ordinal: int = 0,
) -> ScheduledEnvelope:
    ev = HistoricalOrderBookSnapshotEvent(
        exchange=exchange,
        symbol=symbol,
        exchange_timestamp_utc=ex_ts,
        ingestion_timestamp_utc=ing_ts,
        collector_session_id=session_id,
        capture_sequence=capture_seq,
        capture_monotonic_ns=capture_mono_ns,
        sequence_id=sequence_id,
        bids=[{"price": Decimal(bid), "quantity": Decimal("1")}],
        asks=[{"price": Decimal(ask), "quantity": Decimal("1")}],
    )
    eff = ing_ts if availability_mode == "arrival_time" else ex_ts
    assert eff is not None
    return ScheduledEnvelope(
        event=ev,
        effective_ts=eff,
        payload_sha256=compute_event_payload_sha256(ev),
        partition_relative_path="test/part.jsonl.gz",
        logical_line_index=ordinal,
        source_ordinal=ordinal,
    )


def test_same_session_capture_sequence_beats_exchange_and_symbol_alpha() -> None:
    ts = datetime(2026, 9, 1, 12, 0, 0, 500000, tzinfo=timezone.utc)
    first = _env(
        exchange="kraken",
        symbol="ETH/USDT",
        ing_ts=ts,
        session_id="sess-alpha",
        capture_seq=1,
        bid="3000",
        ask="3001",
    )
    second = _env(
        exchange="binance",
        symbol="BTC/USDT",
        ing_ts=ts,
        session_id="sess-alpha",
        capture_seq=2,
        bid="60000",
        ask="60001",
    )
    sched = EventScheduler(availability_mode="arrival_time")
    # Push out of alphabetical and sequence order.
    sched.push(second)
    sched.push(first)
    out = sched.drain()
    assert [(e.event.exchange, e.event.symbol, e.event.capture_sequence) for e in out] == [
        ("kraken", "ETH/USDT", 1),
        ("binance", "BTC/USDT", 2),
    ]
    assert sched.ambiguous_ordering_events() == ()


def test_timestamp_sequence_contradiction_rejected() -> None:
    t1 = datetime(2026, 9, 1, 12, 0, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 9, 1, 12, 0, 2, tzinfo=timezone.utc)
    e1 = _env(exchange="binance", symbol="BTC/USDT", ing_ts=t2, session_id="s1", capture_seq=1)
    e2 = _env(exchange="binance", symbol="BTC/USDT", ing_ts=t1, session_id="s1", capture_seq=2)

    sched = EventScheduler(availability_mode="arrival_time")
    sched.push(e1)
    with pytest.raises(OrderingContradictionError, match="TIMESTAMP_SEQUENCE_CONTRADICTION"):
        sched.push(e2)


def test_timestamp_sequence_contradiction_detected_after_emit() -> None:
    t1 = datetime(2026, 9, 1, 12, 0, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 9, 1, 12, 0, 2, tzinfo=timezone.utc)
    e1 = _env(exchange="binance", symbol="BTC/USDT", ing_ts=t2, session_id="s1", capture_seq=5)
    e2 = _env(exchange="binance", symbol="BTC/USDT", ing_ts=t1, session_id="s1", capture_seq=6)

    sched = EventScheduler(availability_mode="arrival_time")
    sched.push(e1)
    sched.pop_next()
    with pytest.raises(OrderingContradictionError, match="TIMESTAMP_SEQUENCE_CONTRADICTION"):
        sched.push(e2)


def test_monotonic_ns_contradiction_rejected() -> None:
    ts = datetime(2026, 9, 1, 12, 0, 1, tzinfo=timezone.utc)
    e1 = _env(
        exchange="binance",
        symbol="BTC/USDT",
        ing_ts=ts,
        session_id="s1",
        capture_seq=1,
        capture_mono_ns=2000,
    )
    e2 = _env(
        exchange="binance",
        symbol="ETH/USDT",
        ing_ts=ts,
        session_id="s1",
        capture_seq=2,
        capture_mono_ns=1000,
        bid="3000",
        ask="3001",
    )
    sched = EventScheduler(availability_mode="arrival_time")
    sched.push(e1)
    with pytest.raises(OrderingContradictionError, match="MONOTONIC_SEQUENCE_CONTRADICTION"):
        sched.push(e2)


def test_cross_session_timestamp_tie_never_compares_capture_sequence() -> None:
    ts = datetime(2026, 9, 1, 12, 0, 0, 500000, tzinfo=timezone.utc)
    # sess-alpha has higher capture_sequence (42), sess-beta has lower (3).
    # Cross-session tie must break by (session_id, payload_sha256) -> sess-alpha first.
    alpha = _env(
        exchange="binance",
        symbol="BTC/USDT",
        ing_ts=ts,
        session_id="sess-alpha",
        capture_seq=42,
        bid="60000",
        ask="60001",
    )
    beta = _env(
        exchange="kraken",
        symbol="ETH/USDT",
        ing_ts=ts,
        session_id="sess-beta",
        capture_seq=3,
        bid="3000",
        ask="3001",
    )
    sched = EventScheduler(availability_mode="arrival_time")
    sched.push(beta)
    sched.push(alpha)
    out = sched.drain()
    assert [e.event.collector_session_id for e in out] == ["sess-alpha", "sess-beta"]

    ambig = sched.ambiguous_ordering_events()
    assert len(ambig) == 1
    assert ambig[0].reason == "CROSS_SESSION_TIMESTAMP_TIE"
    assert ambig[0].sessions == ("sess-alpha", "sess-beta")


def test_exchange_time_ordering_and_tie_recording() -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=1)
    e_a = _env(
        exchange="binance",
        symbol="BTC/USDT",
        ing_ts=t1,
        ex_ts=t0,
        sequence_id=10,
        availability_mode="exchange_time",
    )
    e_b = _env(
        exchange="kraken",
        symbol="BTC/USDT",
        ing_ts=t0,
        ex_ts=t0,
        sequence_id=1,
        availability_mode="exchange_time",
    )
    sched = EventScheduler(availability_mode="exchange_time")
    sched.push(e_b)
    sched.push(e_a)
    out = sched.drain()
    assert [e.event.exchange for e in out] == ["binance", "kraken"]
    ambig = sched.ambiguous_ordering_events()
    assert len(ambig) == 1
    assert ambig[0].reason == "EXCHANGE_TIME_TIE"


def test_reorder_buffer_limit_and_late_event_tracking() -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    t5 = t0 + timedelta(seconds=5)
    t10 = t0 + timedelta(seconds=10)

    sched = EventScheduler(
        availability_mode="arrival_time",
        max_reorder_buffer_events=2,
        max_reorder_window_ms=1000,
    )
    assert sched.push(_env(exchange="binance", symbol="BTC/USDT", ing_ts=t0, capture_seq=1))
    assert sched.push(_env(exchange="binance", symbol="BTC/USDT", ing_ts=t5, capture_seq=2))
    with pytest.raises(ReplayLimitExceededError, match="REORDER_BUFFER_LIMIT_EXCEEDED"):
        sched.push(_env(exchange="binance", symbol="BTC/USDT", ing_ts=t10, capture_seq=3))

    # Pop ready up to watermark t10 -> cutoff t9 -> releases t0 and t5.
    ready = sched.pop_ready(t10)
    assert [e.effective_ts for e in ready] == [t0, t5]

    # Event arriving behind watermark t10 is dropped explicitly and recorded.
    late = _env(exchange="binance", symbol="ETH/USDT", ing_ts=t5, capture_seq=1, session_id="s-late")
    assert sched.push(late) is False
    assert sched.late_dropped_events == 1
    assert sched.late_event_records[0].effective_ts == t5
    assert sched.late_event_records[0].watermark_ts == t10


def test_non_monotonic_watermark_rejected() -> None:
    t1 = datetime(2026, 9, 1, 12, 0, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 9, 1, 12, 0, 2, tzinfo=timezone.utc)
    sched = EventScheduler()
    sched.pop_ready(t2)
    with pytest.raises(OrderingContradictionError, match="NON_MONOTONIC_WATERMARK"):
        sched.pop_ready(t1)
