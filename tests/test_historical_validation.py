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
    # Snapshot-only L2 data MUST NOT infer incremental sequence gaps.
    assert len(report.sequence_gaps) == 0
    assert report.stale_book_check_status == "unavailable"
    assert report.stale_book_count is None
    assert len(report.overlapping_sessions) == 1
    assert {report.overlapping_sessions[0].session_a, report.overlapping_sessions[0].session_b} == {"sess-A", "sess-B"}


def test_incremental_l2_gap_and_missing_baseline_note() -> None:
    deltas = [
        {
            "event_type": "orderbook_delta",
            "exchange": "binance",
            "symbol": "BTC/USDT",
            "exchange_timestamp_utc": "2026-09-01T12:00:00+00:00",
            "first_update_id": 10,
            "final_update_id": 12,
            "prev_final_update_id": 9,
        },
        {
            "event_type": "orderbook_delta",
            "exchange": "binance",
            "symbol": "BTC/USDT",
            "exchange_timestamp_utc": "2026-09-01T12:00:01+00:00",
            "first_update_id": 15,
            "final_update_id": 16,
            "prev_final_update_id": 14,
        },
    ]
    ordered, report = validate_and_order_events(
        deltas,
        dataset_id="d-inc",
        fidelity_tier="orderbook_l2_incremental",
        availability_mode="exchange_time",
    )
    assert len(ordered) == 2
    assert len(report.sequence_gaps) == 2
    assert report.sequence_gaps[0].expected_sequence_id == 12
    assert report.sequence_gaps[0].actual_sequence_id == 14
    assert report.sequence_gaps[1].expected_sequence_id == 13
    assert report.sequence_gaps[1].actual_sequence_id == 15
    assert any("INVALID_RECONSTRUCTION_STATE" in n for n in report.notes)


def test_reorder_buffer_limit_and_quality_counter_reconciliation() -> None:
    many = [
        _snap(ing_ts="2026-09-01T12:00:01+00:00", seq=1),
        _snap(ing_ts="2026-09-01T12:00:02+00:00", seq=2),
        _snap(ing_ts="2026-09-01T12:00:03+00:00", seq=3),
    ]
    with pytest.raises(DatasetLimitExceededError, match="MAX_REORDER_BUFFER_EVENTS_EXCEEDED"):
        validate_and_order_events(
            many,
            dataset_id="d-buf",
            fidelity_tier="orderbook_l2_snapshot",
            max_reorder_buffer_events=2,
        )

    # 3-way conflict + 1 exact duplicate + 1 malformed + 1 valid = 6 input records.
    ev_a = _snap(seq=10, bid="60000", ask="60001")
    ev_b = _snap(seq=10, bid="59999", ask="60001")
    ev_c = _snap(seq=10, bid="59998", ask="60001")
    ev_ok = _snap(seq=11, ing_ts="2026-09-01T12:00:02+00:00", bid="60000", ask="60002")
    ev_ok_dup = _snap(seq=11, ing_ts="2026-09-01T12:00:02+00:00", bid="60000", ask="60002")
    ev_bad = {"event_type": "orderbook_snapshot", "exchange": "binance"}  # malformed

    ordered, report = validate_and_order_events(
        [ev_a, ev_b, ev_c, ev_ok, ev_ok_dup, ev_bad],
        dataset_id="d-acc",
        fidelity_tier="orderbook_l2_snapshot",
        validation_mode="research_quarantine",
    )
    assert len(ordered) == 1
    assert report.total_input_records == 6
    assert report.accepted_records == 1
    assert report.quarantined_count == 3
    assert report.duplicate_count == 1
    assert report.rejected_records == 1
    assert (
        report.accepted_records
        + report.rejected_records
        + report.duplicate_count
        + report.quarantined_count
        == report.total_input_records
    )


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


def _delta(
    ts: str,
    first_id: int,
    final_id: int,
    prev_final_id: int | None = None,
) -> dict[str, object]:
    d: dict[str, object] = {
        "event_type": "orderbook_delta",
        "exchange": "binance",
        "symbol": "BTC/USDT",
        "exchange_timestamp_utc": ts,
        "first_update_id": first_id,
        "final_update_id": final_id,
    }
    if prev_final_id is not None:
        d["prev_final_update_id"] = prev_final_id
    return d


def test_incremental_l2_continuity_matrix() -> None:
    # 1. Valid contiguous update intervals -> zero gaps, still notes missing baseline.
    _, rep_ok = validate_and_order_events(
        [
            _delta("2026-09-01T12:00:00+00:00", 10, 12, 9),
            _delta("2026-09-01T12:00:01+00:00", 13, 15, 12),
        ],
        dataset_id="d-inc-ok",
        fidelity_tier="orderbook_l2_incremental",
        availability_mode="exchange_time",
    )
    assert len(rep_ok.sequence_gaps) == 0
    assert any("no baseline snapshot attached" in n for n in rep_ok.notes)

    # 2. Missing interval despite MATCHING prev_final_update_id -> MUST flag gap!
    _, rep_gap = validate_and_order_events(
        [
            _delta("2026-09-01T12:00:00+00:00", 10, 12, 9),
            _delta("2026-09-01T12:00:01+00:00", 14, 16, 12),
        ],
        dataset_id="d-inc-gap",
        fidelity_tier="orderbook_l2_incremental",
        availability_mode="exchange_time",
    )
    assert len(rep_gap.sequence_gaps) == 1
    assert rep_gap.sequence_gaps[0].expected_sequence_id == 13
    assert rep_gap.sequence_gaps[0].actual_sequence_id == 14
    assert any("missing update interval" in n for n in rep_gap.notes)

    # 3. Incorrect predecessor ID -> flagged.
    _, rep_pred = validate_and_order_events(
        [
            _delta("2026-09-01T12:00:00+00:00", 10, 12, 9),
            _delta("2026-09-01T12:00:01+00:00", 13, 15, 99),
        ],
        dataset_id="d-inc-pred",
        fidelity_tier="orderbook_l2_incremental",
        availability_mode="exchange_time",
    )
    assert len(rep_pred.sequence_gaps) == 1
    assert any("predecessor mismatch" in n for n in rep_pred.notes)

    # 4. Overlapping interval -> flagged.
    _, rep_ov = validate_and_order_events(
        [
            _delta("2026-09-01T12:00:00+00:00", 10, 12, 9),
            _delta("2026-09-01T12:00:01+00:00", 12, 14, 12),
        ],
        dataset_id="d-inc-ov",
        fidelity_tier="orderbook_l2_incremental",
        availability_mode="exchange_time",
    )
    assert len(rep_ov.sequence_gaps) == 1
    assert any("overlapping update interval" in n for n in rep_ov.notes)

    # 5. Repeated update range -> rejected as BOTH DUPLICATE_EVENT and INVALID_RECONSTRUCTION_STATE.
    with pytest.raises(DatasetIntegrityError, match="DUPLICATE_EVENT / INVALID_RECONSTRUCTION_STATE"):
        validate_and_order_events(
            [
                _delta("2026-09-01T12:00:00+00:00", 10, 12, 9),
                _delta("2026-09-01T12:00:00+00:00", 10, 12, 9),
            ],
            dataset_id="d-inc-rep",
            fidelity_tier="orderbook_l2_incremental",
            availability_mode="exchange_time",
        )

    # 6. Non-monotonic interval -> flagged.
    _, rep_nm = validate_and_order_events(
        [
            _delta("2026-09-01T12:00:00+00:00", 10, 12, 9),
            _delta("2026-09-01T12:00:01+00:00", 8, 11, 12),
        ],
        dataset_id="d-inc-nm",
        fidelity_tier="orderbook_l2_incremental",
        availability_mode="exchange_time",
    )
    assert len(rep_nm.sequence_gaps) == 1
    assert any("non-monotonic update interval" in n for n in rep_nm.notes)


def test_repeated_incremental_intervals_classification() -> None:
    d_base = _delta("2026-09-01T12:00:00+00:00", 10, 12, 9)
    d_next = _delta("2026-09-01T12:00:02+00:00", 13, 15, 12)

    # A. Identical repeated interval in research_quarantine retains INVALID_RECONSTRUCTION_STATE.
    ordered_dup, rep_dup = validate_and_order_events(
        [d_base, d_base, d_next],
        dataset_id="d-rep-dup-q",
        fidelity_tier="orderbook_l2_incremental",
        availability_mode="exchange_time",
        validation_mode="research_quarantine",
    )
    assert len(ordered_dup) == 2
    assert rep_dup.duplicate_count == 1
    assert rep_dup.conflict_count == 0
    assert len(rep_dup.sequence_gaps) == 1
    assert rep_dup.sequence_gaps[0].expected_sequence_id == 13
    assert rep_dup.sequence_gaps[0].actual_sequence_id == 10
    assert any("exact duplicate" in n and "INVALID_RECONSTRUCTION_STATE" in n for n in rep_dup.notes)

    # B. Same interval with different timestamp (strict & research_quarantine).
    d_diff_ts = _delta("2026-09-01T12:00:01+00:00", 10, 12, 9)
    with pytest.raises(
        DatasetIntegrityError,
        match="CONFLICTING_DUPLICATE_EVENT / INVALID_RECONSTRUCTION_STATE",
    ):
        validate_and_order_events(
            [d_base, d_diff_ts],
            dataset_id="d-rep-ts-s",
            fidelity_tier="orderbook_l2_incremental",
            availability_mode="exchange_time",
            validation_mode="strict",
        )

    ordered_ts, rep_ts = validate_and_order_events(
        [d_base, d_diff_ts, d_next],
        dataset_id="d-rep-ts-q",
        fidelity_tier="orderbook_l2_incremental",
        availability_mode="exchange_time",
        validation_mode="research_quarantine",
    )
    assert len(ordered_ts) == 1
    assert rep_ts.conflict_count == 1
    assert rep_ts.quarantined_count == 2
    assert rep_ts.conflicts[0].action == "quarantined_both"
    assert len(rep_ts.sequence_gaps) == 1
    assert any("conflicting payload/timestamp" in n and "INVALID_RECONSTRUCTION_STATE" in n for n in rep_ts.notes)

    # C. Same interval with conflicting bid_updates payload (strict & research_quarantine).
    d_diff_payload = {
        **d_base,
        "bid_updates": [{"price": "60000", "quantity": "2.5"}],
    }
    with pytest.raises(
        DatasetIntegrityError,
        match="CONFLICTING_DUPLICATE_EVENT / INVALID_RECONSTRUCTION_STATE",
    ):
        validate_and_order_events(
            [d_base, d_diff_payload],
            dataset_id="d-rep-pay-s",
            fidelity_tier="orderbook_l2_incremental",
            availability_mode="exchange_time",
            validation_mode="strict",
        )

    ordered_pay, rep_pay = validate_and_order_events(
        [d_base, d_diff_payload, d_next],
        dataset_id="d-rep-pay-q",
        fidelity_tier="orderbook_l2_incremental",
        availability_mode="exchange_time",
        validation_mode="research_quarantine",
    )
    assert len(ordered_pay) == 1
    assert rep_pay.conflict_count == 1
    assert rep_pay.quarantined_count == 2
    assert rep_pay.conflicts[0].action == "quarantined_both"
    assert len(rep_pay.sequence_gaps) == 1
    assert any("INVALID_RECONSTRUCTION_STATE" in n and "repeated update interval" in n for n in rep_pay.notes)
