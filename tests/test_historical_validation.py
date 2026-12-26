"""Unit tests for historical validation, ordering, conflict/gap/skew, and multi-session checks."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.historical import (
    DatasetIntegrityError,
    DatasetLimitExceededError,
    validate_and_order_events,
)


def _snap(
    *,
    exchange: str = "binance",
    symbol: str = "BTC/USDT",
    ex_ts: str | None = "2026-09-01T12:00:00+00:00",
    ing_ts: str | None = "2026-09-01T12:00:01+00:00",
    bid: str = "60000",
    ask: str = "60001",
    seq: int | None = None,
    session_id: str | None = None,
    cap_seq: int | None = None,
    cap_mono: int | None = None,
) -> dict[str, object]:
    ev: dict[str, object] = {
        "event_type": "orderbook_snapshot",
        "exchange": exchange,
        "symbol": symbol,
        "bids": [{"price": bid, "quantity": "1.5"}],
        "asks": [{"price": ask, "quantity": "2.0"}],
    }
    if ex_ts is not None:
        ev["exchange_timestamp_utc"] = ex_ts
    if ing_ts is not None:
        ev["ingestion_timestamp_utc"] = ing_ts
    if seq is not None:
        ev["sequence_id"] = seq
    if session_id is not None:
        ev["collector_session_id"] = session_id
    if cap_seq is not None:
        ev["capture_sequence"] = cap_seq
    if cap_mono is not None:
        ev["capture_monotonic_ns"] = cap_mono
    return ev


def test_arrival_time_vs_exchange_time_ordering_never_uses_max() -> None:
    # Event A arrived FIRST (ing=01s) but has LATER exchange ts (ex=05s).
    # Event B arrived SECOND (ing=02s) but has EARLIER exchange ts (ex=01s).
    a = _snap(exchange="binance", ex_ts="2026-09-01T12:00:05+00:00", ing_ts="2026-09-01T12:00:01+00:00", bid="60000", ask="60001")
    b = _snap(exchange="kraken", ex_ts="2026-09-01T12:00:01+00:00", ing_ts="2026-09-01T12:00:02+00:00", bid="60002", ask="60003")

    arr_ordered, _ = validate_and_order_events(
        [a, b],
        dataset_id="d-arr",
        fidelity_tier="orderbook_l2_snapshot",
        availability_mode="arrival_time",
        skew_policy="flag",
    )
    assert [ev.exchange for ev, _ in arr_ordered] == ["binance", "kraken"]

    ex_ordered, _ = validate_and_order_events(
        [a, b],
        dataset_id="d-ex",
        fidelity_tier="orderbook_l2_snapshot",
        availability_mode="exchange_time",
        skew_policy="flag",
    )
    assert [ev.exchange for ev, _ in ex_ordered] == ["kraken", "binance"]


def test_strict_duplicate_and_conflict_vs_research_quarantine() -> None:
    ev1 = _snap(seq=10, bid="60000", ask="60001")
    ev1_dup = _snap(seq=10, bid="60000", ask="60001")
    ev1_conflict = _snap(seq=10, bid="59999", ask="60001")
    ev2 = _snap(seq=11, ing_ts="2026-09-01T12:00:02+00:00", bid="60000", ask="60002")

    with pytest.raises(DatasetIntegrityError, match="DUPLICATE_EVENT"):
        validate_and_order_events(
            [ev1, ev1_dup],
            dataset_id="d-dup",
            fidelity_tier="orderbook_l2_snapshot",
            validation_mode="strict",
        )

    with pytest.raises(DatasetIntegrityError, match="CONFLICTING_DUPLICATE_EVENT"):
        validate_and_order_events(
            [ev1, ev1_conflict],
            dataset_id="d-conf",
            fidelity_tier="orderbook_l2_snapshot",
            validation_mode="strict",
        )

    # research_quarantine quarantines BOTH conflicting events (never silently picks one).
    ordered, report = validate_and_order_events(
        [ev1, ev1_conflict, ev2],
        dataset_id="d-quar",
        fidelity_tier="orderbook_l2_snapshot",
        validation_mode="research_quarantine",
    )
    assert len(ordered) == 1
    assert ordered[0][0].sequence_id == 11
    assert report.conflict_count == 1
    assert report.quarantined_count == 2
    assert report.conflicts[0].action == "quarantined_both"


def test_sequence_gap_clock_skew_and_overlapping_sessions() -> None:
    events = [
        _snap(ex_ts="2026-09-01T12:00:00+00:00", ing_ts="2026-09-01T12:00:10+00:00", seq=1, session_id="sess-A", cap_seq=1, cap_mono=100),
        _snap(ex_ts="2026-09-01T12:00:12+00:00", ing_ts="2026-09-01T12:00:12+00:00", seq=5, session_id="sess-B", cap_seq=1, cap_mono=10),
        _snap(ex_ts="2026-09-01T12:00:15+00:00", ing_ts="2026-09-01T12:00:15+00:00", seq=6, session_id="sess-A", cap_seq=2, cap_mono=5000),
    ]

    with pytest.raises(DatasetIntegrityError, match="EXCESSIVE_CLOCK_SKEW"):
        validate_and_order_events(
            events,
            dataset_id="d-skew",
            fidelity_tier="orderbook_l2_snapshot",
            skew_policy="reject",
            max_skew_seconds=Decimal("5"),
        )

    ordered, report = validate_and_order_events(
        events,
        dataset_id="d-ok",
        fidelity_tier="orderbook_l2_snapshot",
        skew_policy="flag",
        max_skew_seconds=Decimal("5"),
    )
    assert len(ordered) == 3
    assert len(report.clock_skews) == 1
    assert report.clock_skews[0].direction == "exchange_behind"
    assert len(report.sequence_gaps) == 1
    assert report.sequence_gaps[0].expected_sequence_id == 2
    assert report.sequence_gaps[0].actual_sequence_id == 5
    assert len(report.overlapping_sessions) == 1
    assert {report.overlapping_sessions[0].session_a, report.overlapping_sessions[0].session_b} == {"sess-A", "sess-B"}


def test_non_monotonic_capture_sequence_and_active_symbol_limit() -> None:
    bad_seq = [
        _snap(ing_ts="2026-09-01T12:00:01+00:00", session_id="s1", cap_seq=2, cap_mono=100),
        _snap(ing_ts="2026-09-01T12:00:02+00:00", session_id="s1", cap_seq=1, cap_mono=200),
    ]
    with pytest.raises(DatasetIntegrityError, match="NON_MONOTONIC_CAPTURE_SEQUENCE"):
        validate_and_order_events(
            bad_seq,
            dataset_id="d-mono",
            fidelity_tier="orderbook_l2_snapshot",
        )

    two_syms = [
        _snap(symbol="BTC/USDT"),
        _snap(symbol="ETH/USDT"),
    ]
    with pytest.raises(DatasetLimitExceededError, match="MAX_ACTIVE_SYMBOLS_EXCEEDED"):
        validate_and_order_events(
            two_syms,
            dataset_id="d-lim",
            fidelity_tier="orderbook_l2_snapshot",
            max_active_symbols=1,
        )
