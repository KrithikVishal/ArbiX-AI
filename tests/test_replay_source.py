"""Tests for integrity-gated HistoricalDatasetSource (Milestone 10.2a)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from app.historical import (
    HistoricalDatasetStore,
    HistoricalOrderBookSnapshotEvent,
    compute_event_payload_sha256,
)
from app.historical.models import DataQualityReport
from app.replay import (
    DatasetIntegrityError,
    HistoricalDatasetSource,
    ReplayConfigError,
    ReplayLimitExceededError,
    ReplayLimits,
)


def _make_snapshot(
    exchange: str,
    symbol: str,
    ing_ts: datetime,
    *,
    ex_ts: datetime | None = None,
    session_id: str | None = "sess-1",
    capture_seq: int | None = 1,
    bid: str = "60000",
    ask: str = "60001",
) -> HistoricalOrderBookSnapshotEvent:
    return HistoricalOrderBookSnapshotEvent(
        exchange=exchange,
        symbol=symbol,
        exchange_timestamp_utc=ex_ts,
        ingestion_timestamp_utc=ing_ts,
        collector_session_id=session_id,
        capture_sequence=capture_seq,
        bids=[{"price": Decimal(bid), "quantity": Decimal("1")}],
        asks=[{"price": Decimal(ask), "quantity": Decimal("1")}],
    )


def _write_test_dataset(
    root: Path,
    dataset_id: str,
    events: list[HistoricalOrderBookSnapshotEvent],
    *,
    availability_mode: str = "arrival_time",
):
    store = HistoricalDatasetStore(root)
    ordered = [(ev, compute_event_payload_sha256(ev)) for ev in events]
    report = DataQualityReport(
        dataset_id=dataset_id,
        fidelity_tier="orderbook_l2_snapshot",
        availability_mode=availability_mode,  # type: ignore[arg-type]
        validation_mode="strict",
        total_input_records=len(events),
        accepted_records=len(events),
        rejected_records=0,
        duplicate_count=0,
        conflict_count=0,
        quarantined_count=0,
        stale_book_check_status="unavailable",
        stale_book_count=None,
    )
    return store.write_dataset(
        dataset_id=dataset_id,
        ordered_events=ordered,
        quality_report=report,
        fidelity_tier="orderbook_l2_snapshot",
        availability_mode=availability_mode,  # type: ignore[arg-type]
        validation_mode="strict",
        skew_policy="flag",
    )


def test_source_verifies_and_streams_sequential_envelopes(tmp_path: Path) -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 9, 1, 12, 0, 1, tzinfo=timezone.utc)
    ev0 = _make_snapshot("binance", "BTC/USDT", t0, ex_ts=t0, capture_seq=1)
    ev1 = _make_snapshot("binance", "BTC/USDT", t1, ex_ts=t1, capture_seq=2)
    manifest = _write_test_dataset(tmp_path, "ds_src_ok", [ev0, ev1])

    source = HistoricalDatasetSource(
        tmp_path,
        "ds_src_ok",
        expected_manifest_sha256=manifest.manifest_sha256,
        availability_mode="arrival_time",
    )
    envelopes = list(source.verify_and_stream())
    assert len(envelopes) == 2
    assert [e.logical_line_index for e in envelopes] == [0, 1]
    assert [e.source_ordinal for e in envelopes] == [0, 1]
    assert envelopes[0].effective_ts == t0
    assert envelopes[1].effective_ts == t1
    assert envelopes[0].partition_relative_path == manifest.partitions[0].relative_path


def test_source_rejects_expected_manifest_sha_mismatch(tmp_path: Path) -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    _write_test_dataset(tmp_path, "ds_sha_bad", [_make_snapshot("binance", "BTC/USDT", t0)])

    source = HistoricalDatasetSource(
        tmp_path,
        "ds_sha_bad",
        expected_manifest_sha256="f" * 64,
    )
    with pytest.raises(DatasetIntegrityError, match="MANIFEST_CHECKSUM_MISMATCH"):
        list(source.verify_and_stream())


def test_source_rejects_corrupted_partition_before_yielding_any_event(tmp_path: Path) -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    manifest = _write_test_dataset(
        tmp_path, "ds_corrupt", [_make_snapshot("binance", "BTC/USDT", t0)]
    )
    part_path = tmp_path / "ds_corrupt" / manifest.partitions[0].relative_path
    raw = bytearray(part_path.read_bytes())
    raw[-1] ^= 0xFF
    part_path.write_bytes(bytes(raw))

    source = HistoricalDatasetSource(tmp_path, "ds_corrupt")
    with pytest.raises(DatasetIntegrityError, match="PARTITION_CHECKSUM_MISMATCH"):
        next(source.verify_and_stream())


def test_source_rejects_missing_exchange_timestamp_in_exchange_time_mode(tmp_path: Path) -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    _write_test_dataset(
        tmp_path,
        "ds_no_ex_ts",
        [_make_snapshot("binance", "BTC/USDT", t0, ex_ts=None)],
    )
    source = HistoricalDatasetSource(tmp_path, "ds_no_ex_ts", availability_mode="exchange_time")
    with pytest.raises(DatasetIntegrityError, match="MISSING_EXCHANGE_TIMESTAMP"):
        list(source.verify_and_stream())


def test_source_enforces_max_active_symbols_and_event_bytes(tmp_path: Path) -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    events = [
        _make_snapshot("binance", "BTC/USDT", t0, capture_seq=1),
        _make_snapshot("binance", "ETH/USDT", t0, capture_seq=2),
    ]
    _write_test_dataset(tmp_path, "ds_limits", events)

    sym_source = HistoricalDatasetSource(
        tmp_path,
        "ds_limits",
        limits=ReplayLimits(max_active_symbols=1),
    )
    with pytest.raises(ReplayLimitExceededError, match="MAX_ACTIVE_SYMBOLS_EXCEEDED"):
        list(sym_source.verify_and_stream())

    byte_source = HistoricalDatasetSource(
        tmp_path,
        "ds_limits",
        limits=ReplayLimits(max_event_bytes=32),
    )
    with pytest.raises(ReplayLimitExceededError, match="EVENT_TOO_LARGE"):
        list(byte_source.verify_and_stream())


def test_source_rejects_disallowed_fidelity_tier(tmp_path: Path) -> None:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    _write_test_dataset(
        tmp_path, "ds_tier_block", [_make_snapshot("binance", "BTC/USDT", t0)]
    )
    source = HistoricalDatasetSource(
        tmp_path,
        "ds_tier_block",
        allowed_fidelity_tiers=("orderbook_l2_incremental",),
    )
    with pytest.raises(ReplayConfigError, match="UNSUPPORTED_FIDELITY_TIER"):
        source.verify()
    # Ensure manifest.json remains intact & readable.
    manifest_file = tmp_path / "ds_tier_block" / "manifest.json"
    assert json.loads(manifest_file.read_text(encoding="utf-8"))["dataset_id"] == "ds_tier_block"
