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


def test_three_sessions_multiple_events_per_session_and_shuffled_determinism() -> None:
    import random

    ts = datetime(2026, 9, 1, 12, 0, 0, 500000, tzinfo=timezone.utc)
    events = [
        _env(exchange="binance", symbol="BTC/USDT", ing_ts=ts, session_id="sess-a", capture_seq=10, bid="60000", ask="60001"),
        _env(exchange="binance", symbol="ETH/USDT", ing_ts=ts, session_id="sess-a", capture_seq=11, bid="3000", ask="3001"),
        _env(exchange="kraken", symbol="BTC/USDT", ing_ts=ts, session_id="sess-b", capture_seq=2, bid="60002", ask="60003"),
        _env(exchange="kraken", symbol="ETH/USDT", ing_ts=ts, session_id="sess-b", capture_seq=3, bid="3002", ask="3003"),
        _env(exchange="coinbase", symbol="SOL/USDT", ing_ts=ts, session_id="sess-c", capture_seq=1, bid="150", ask="151"),
        _env(exchange="coinbase", symbol="BTC/USDT", ing_ts=ts, session_id="sess-c", capture_seq=2, bid="60004", ask="60005"),
    ]
    expected_hashes = tuple(sorted({e.payload_sha256 for e in events}))
    expected_sessions = ("sess-a", "sess-b", "sess-c")

    baseline_order = None
    baseline_ambig = None
    rng = random.Random(42)
    for _ in range(10):
        shuffled = list(events)
        rng.shuffle(shuffled)
        sched = EventScheduler(availability_mode="arrival_time")
        for item in shuffled:
            sched.push(item)
        # Must NOT emit a premature incomplete record before tie group is finalized.
        assert sched.ambiguous_ordering_events() == ()
        assert sched.total_ambiguity_events == 0

        out = sched.drain()
        order = [(e.event.collector_session_id, e.event.capture_sequence, e.payload_sha256) for e in out]
        ambig = sched.ambiguous_ordering_events()

        assert len(ambig) == 1
        assert sched.total_ambiguity_events == 1
        assert not sched.ambiguity_records_truncated
        assert ambig[0].reason == "CROSS_SESSION_TIMESTAMP_TIE"
        assert ambig[0].sessions == expected_sessions
        assert ambig[0].payload_hashes == expected_hashes
        assert not ambig[0].payload_hashes_truncated
        assert sched.active_tie_group_count == 0

        if baseline_order is None:
            baseline_order = order
            baseline_ambig = ambig
        else:
            assert order == baseline_order
            assert ambig == baseline_ambig


def test_three_venues_exchange_time_tie_aggregates_all_venues_and_hashes() -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    t_ing = t0 + timedelta(seconds=1)
    events = [
        _env(exchange="coinbase", symbol="BTC/USDT", ing_ts=t_ing, ex_ts=t0, sequence_id=1, availability_mode="exchange_time", bid="60000", ask="60001"),
        _env(exchange="binance", symbol="BTC/USDT", ing_ts=t_ing, ex_ts=t0, sequence_id=5, availability_mode="exchange_time", bid="60002", ask="60003"),
        _env(exchange="kraken", symbol="BTC/USDT", ing_ts=t_ing, ex_ts=t0, sequence_id=2, availability_mode="exchange_time", bid="60004", ask="60005"),
    ]
    expected_hashes = tuple(sorted({e.payload_sha256 for e in events}))
    sched = EventScheduler(availability_mode="exchange_time")
    for item in events:
        sched.push(item)
    assert sched.ambiguous_ordering_events() == ()
    sched.drain()

    ambig = sched.ambiguous_ordering_events()
    assert len(ambig) == 1
    assert ambig[0].reason == "EXCHANGE_TIME_TIE"
    assert ambig[0].sessions == ("binance:BTC/USDT", "coinbase:BTC/USDT", "kraken:BTC/USDT")
    assert ambig[0].payload_hashes == expected_hashes
    assert sched.active_tie_group_count == 0


def test_ambiguity_retention_cap_and_payload_hash_cap_preserve_exact_counts() -> None:
    base = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    sched = EventScheduler(
        availability_mode="arrival_time",
        max_retained_ambiguity_records=2,
        max_payload_hashes_per_tie=2,
    )
    for i in range(5):
        ts = base + timedelta(seconds=i)
        sched.push(_env(exchange="binance", symbol="BTC/USDT", ing_ts=ts, session_id="s1", capture_seq=i + 1, bid=str(60000 + i), ask=str(60001 + i)))
        sched.push(_env(exchange="kraken", symbol="BTC/USDT", ing_ts=ts, session_id="s2", capture_seq=i + 1, bid=str(60010 + i), ask=str(60011 + i)))
        sched.push(_env(exchange="coinbase", symbol="BTC/USDT", ing_ts=ts, session_id="s3", capture_seq=i + 1, bid=str(60020 + i), ask=str(60021 + i)))
    sched.drain()

    assert sched.total_ambiguity_events == 5
    assert sched.ambiguity_records_truncated is True
    retained = sched.ambiguous_ordering_events()
    assert len(retained) == 2
    assert [r.effective_ts for r in retained] == [base, base + timedelta(seconds=1)]
    for rec in retained:
        assert rec.sessions == ("s1", "s2", "s3")
        assert len(rec.payload_hashes) == 2
        assert rec.payload_hashes_truncated is True


def test_late_event_retention_cap_preserves_exact_total_count() -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    wm = t0 + timedelta(seconds=100)
    sched = EventScheduler(max_retained_late_records=3)
    sched.pop_ready(wm)

    for i in range(10):
        late = _env(
            exchange="binance",
            symbol="BTC/USDT",
            ing_ts=t0 + timedelta(seconds=i),
            session_id="s-late",
            capture_seq=i + 1,
        )
        assert sched.push(late) is False

    assert sched.late_dropped_events == 10
    assert sched.late_records_truncated is True
    assert len(sched.late_event_records) == 3
    assert [r.effective_ts for r in sched.late_event_records] == [
        t0,
        t0 + timedelta(seconds=1),
        t0 + timedelta(seconds=2),
    ]


def test_long_stream_keeps_diagnostic_storage_bounded() -> None:
    base = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    sched = EventScheduler(
        availability_mode="arrival_time",
        max_reorder_buffer_events=50,
        max_reorder_window_ms=0,
        max_retained_ambiguity_records=10,
        max_retained_late_records=10,
    )
    for i in range(500):
        ts = base + timedelta(seconds=i)
        sched.push(_env(exchange="binance", symbol="BTC/USDT", ing_ts=ts, session_id="s1", capture_seq=i + 1, bid=str(60000 + i), ask=str(60001 + i)))
        sched.push(_env(exchange="kraken", symbol="BTC/USDT", ing_ts=ts, session_id="s2", capture_seq=i + 1, bid=str(60010 + i), ask=str(60011 + i)))
        ready = sched.pop_ready(ts)
        assert len(ready) == 2

    # End-of-stream drain closes the final timestamp (base + 499s == watermark).
    assert sched.drain() == []
    assert sched.active_tie_group_count == 0
    assert sched.total_ambiguity_events == 500
    assert sched.ambiguity_records_truncated is True
    assert len(sched.ambiguous_ordering_events()) == 10


def test_pop_next_never_finalizes_prematurely_and_fails_closed_at_tie_limit() -> None:
    t1 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    t2 = t1 + timedelta(seconds=1)
    t3 = t1 + timedelta(seconds=2)
    t4 = t1 + timedelta(seconds=3)

    sched = EventScheduler(
        availability_mode="arrival_time",
        max_reorder_buffer_events=10,
        max_reorder_window_ms=0,
        max_active_tie_groups=3,
    )

    # 1. Push and pop all events at T1 via pop_next().
    sched.push(_env(exchange="binance", symbol="BTC/USDT", ing_ts=t1, session_id="s1", capture_seq=1, bid="60000", ask="60001"))
    sched.push(_env(exchange="kraken", symbol="BTC/USDT", ing_ts=t1, session_id="s2", capture_seq=1, bid="60002", ask="60003"))
    assert sched.pop_next() is not None
    assert sched.pop_next() is not None
    assert sched.pending_count == 0
    assert sched.active_tie_group_count == 1
    assert sched.ambiguous_ordering_events() == ()

    # 2. Push and pop distinct later timestamps to reach active tie-group limit (3).
    sched.push(_env(exchange="binance", symbol="BTC/USDT", ing_ts=t2, session_id="s1", capture_seq=2, bid="60010", ask="60011"))
    assert sched.pop_next() is not None
    sched.push(_env(exchange="binance", symbol="BTC/USDT", ing_ts=t3, session_id="s1", capture_seq=3, bid="60020", ask="60021"))
    assert sched.pop_next() is not None
    assert sched.active_tie_group_count == 3

    # 3. Attempt another distinct timestamp -> must fail closed instead of finalizing T1.
    with pytest.raises(ReplayLimitExceededError, match="ACTIVE_TIE_GROUPS_LIMIT_EXCEEDED"):
        sched.push(_env(exchange="binance", symbol="BTC/USDT", ing_ts=t4, session_id="s1", capture_seq=4))

    # 4. T1 was NOT finalized prematurely and remains open for a third session.
    assert sched.ambiguous_ordering_events() == ()
    assert sched.total_ambiguity_events == 0
    sched.push(_env(exchange="coinbase", symbol="BTC/USDT", ing_ts=t1, session_id="s3", capture_seq=1, bid="60004", ask="60005"))

    # 5. Valid watermark strictly past T1 closes T1 and emits complete record once.
    ready = sched.pop_ready(t2)
    assert len(ready) == 1
    ambig = sched.ambiguous_ordering_events()
    assert len(ambig) == 1
    assert sched.total_ambiguity_events == 1
    assert ambig[0].effective_ts == t1
    assert ambig[0].sessions == ("s1", "s2", "s3")

    # 6. Late event for T1 after watermark is rejected as late; no second ambiguity record.
    late = _env(exchange="okx", symbol="BTC/USDT", ing_ts=t1, session_id="s4", capture_seq=1, bid="60006", ask="60007")
    assert sched.push(late) is False
    assert sched.late_dropped_events == 1
    assert sched.total_ambiguity_events == 1
    assert len(sched.ambiguous_ordering_events()) == 1


def test_participant_cap_below_at_above_and_shuffled_determinism() -> None:
    import random

    ts = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)

    # Below cap (2 < 3)
    s_below = EventScheduler(max_participants_per_tie=3, max_payload_hashes_per_tie=10)
    for sid in ("sess-b", "sess-a"):
        s_below.push(_env(exchange="binance", symbol="BTC/USDT", ing_ts=ts, session_id=sid, capture_seq=1))
    s_below.drain()
    r_below = s_below.ambiguous_ordering_events()[0]
    assert r_below.sessions == ("sess-a", "sess-b")
    assert r_below.sessions_truncated is False

    # Exactly at cap (3 == 3)
    s_at = EventScheduler(max_participants_per_tie=3, max_payload_hashes_per_tie=10)
    for sid in ("sess-c", "sess-a", "sess-b"):
        s_at.push(_env(exchange="binance", symbol="BTC/USDT", ing_ts=ts, session_id=sid, capture_seq=1))
    s_at.drain()
    r_at = s_at.ambiguous_ordering_events()[0]
    assert r_at.sessions == ("sess-a", "sess-b", "sess-c")
    assert r_at.sessions_truncated is False

    # Above cap (5 > 3), independent of payload-hash cap (10). Shuffles yield identical sample.
    events = [
        _env(exchange="binance", symbol="BTC/USDT", ing_ts=ts, session_id=sid, capture_seq=1, bid=str(60000 + i), ask=str(60001 + i))
        for i, sid in enumerate(("sess-e", "sess-c", "sess-a", "sess-d", "sess-b"))
    ]
    rng = random.Random(123)
    for _ in range(8):
        shuffled = list(events)
        rng.shuffle(shuffled)
        s_above = EventScheduler(max_participants_per_tie=3, max_payload_hashes_per_tie=10)
        for ev in shuffled:
            s_above.push(ev)
        s_above.drain()
        rec = s_above.ambiguous_ordering_events()[0]
        assert s_above.total_ambiguity_events == 1
        assert rec.sessions == ("sess-a", "sess-b", "sess-c")
        assert rec.sessions_truncated is True
        assert len(rec.payload_hashes) == 5
        assert rec.payload_hashes_truncated is False


def test_tracked_session_cap_and_constructor_validation() -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=1)
    sched = EventScheduler(max_tracked_sessions=2)
    sched.push(_env(exchange="binance", symbol="BTC/USDT", ing_ts=t0, session_id="s1", capture_seq=1))
    sched.pop_next()
    sched.push(_env(exchange="binance", symbol="BTC/USDT", ing_ts=t0, session_id="s2", capture_seq=1))
    assert sched.tracked_session_count == 2

    # Third distinct session fails closed without mutating state.
    with pytest.raises(ReplayLimitExceededError, match="TRACKED_SESSIONS_LIMIT_EXCEEDED"):
        sched.push(_env(exchange="binance", symbol="BTC/USDT", ing_ts=t1, session_id="s3", capture_seq=1))
    assert sched.tracked_session_count == 2

    # Contradiction detection for already-emitted session s1 remains active.
    t_earlier = t0 - timedelta(seconds=1)
    with pytest.raises(OrderingContradictionError, match="TIMESTAMP_SEQUENCE_CONTRADICTION"):
        sched.push(_env(exchange="binance", symbol="BTC/USDT", ing_ts=t_earlier, session_id="s1", capture_seq=2))

    with pytest.raises(ValueError, match="max_participants_per_tie"):
        EventScheduler(max_participants_per_tie=1)
    with pytest.raises(ValueError, match="max_active_tie_groups"):
        EventScheduler(max_active_tie_groups=0)
    with pytest.raises(ValueError, match="max_tracked_sessions"):
        EventScheduler(max_tracked_sessions=0)
