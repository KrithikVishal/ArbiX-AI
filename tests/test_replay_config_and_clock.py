"""Tests for ReplayLimits, SyncConfig, ReplayConfig, ReplaySpec, RunManifest, and SimulationClock."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.replay import (
    DEFAULT_MEMORY_TARGET_BYTES,
    REPLAY_WORKSPACE_KIND,
    LookAheadViolationError,
    ReplayConfig,
    ReplayLimits,
    ReplaySpec,
    RunManifest,
    SimulationClock,
    SyncConfig,
)

_MANIFEST_SHA = "a" * 64


def test_sync_config_requires_explicit_positive_max_book_age() -> None:
    with pytest.raises(ValidationError):
        SyncConfig()  # type: ignore[call-arg]

    for bad in (Decimal("0"), Decimal("-1"), Decimal("NaN"), Decimal("Infinity"), 1.5, True):
        with pytest.raises(ValidationError):
            SyncConfig(max_book_age_seconds=bad)  # type: ignore[arg-type]

    cfg = SyncConfig(max_book_age_seconds=Decimal("2.5"))
    assert cfg.max_book_age_seconds == Decimal("2.5")
    assert cfg.max_venue_skew_ms is None


def test_cross_exchange_requires_explicit_max_venue_skew_ms() -> None:
    with pytest.raises(ValidationError, match="MISSING_OR_INVALID_MAX_VENUE_SKEW"):
        ReplayConfig(
            dataset_id="ds_cross_01",
            dataset_manifest_sha256=_MANIFEST_SHA,
            scope="cross_exchange",
            exchanges=("binance", "kraken"),
            symbols=("BTC/USDT",),
            sync=SyncConfig(max_book_age_seconds=Decimal("2.0")),
        )

    cfg = ReplayConfig(
        dataset_id="ds_cross_01",
        dataset_manifest_sha256=_MANIFEST_SHA,
        scope="cross_exchange",
        exchanges=("kraken", "binance"),
        symbols=("eth/usdt", "btc/usdt"),
        sync=SyncConfig(max_book_age_seconds=Decimal("2.0"), max_venue_skew_ms=500),
    )
    assert cfg.exchanges == ("binance", "kraken")
    assert cfg.symbols == ("BTC/USDT", "ETH/USDT")
    assert cfg.sync.max_venue_skew_ms == 500


def test_single_exchange_allows_none_skew_but_rejects_multiple_exchanges() -> None:
    cfg = ReplayConfig(
        dataset_id="ds_single_01",
        dataset_manifest_sha256=_MANIFEST_SHA,
        scope="single_exchange",
        exchanges=("binance",),
        symbols=("BTC/USDT",),
        sync=SyncConfig(max_book_age_seconds=Decimal("1")),
    )
    assert cfg.sync.max_venue_skew_ms is None

    with pytest.raises(ValidationError, match="INVALID_SCOPE"):
        ReplayConfig(
            dataset_id="ds_bad_scope",
            dataset_manifest_sha256=_MANIFEST_SHA,
            scope="single_exchange",
            exchanges=("binance", "kraken"),
            sync=SyncConfig(max_book_age_seconds=Decimal("1"), max_venue_skew_ms=100),
        )


def test_unsupported_fidelity_tier_rejected() -> None:
    for tier in ("ohlcv_approx", "trade_replay"):
        with pytest.raises(ValidationError, match="UNSUPPORTED_FIDELITY_TIER"):
            ReplayConfig(
                dataset_id="ds_tier",
                dataset_manifest_sha256=_MANIFEST_SHA,
                fidelity_tier=tier,  # type: ignore[arg-type]
                sync=SyncConfig(max_book_age_seconds=Decimal("1")),
            )


def test_replay_spec_id_is_deterministic_and_normalizes_decimal_and_order() -> None:
    cfg1 = ReplayConfig(
        dataset_id="ds_det",
        dataset_manifest_sha256=_MANIFEST_SHA,
        scope="cross_exchange",
        exchanges=("kraken", "binance"),
        symbols=("ETH/USDT", "BTC/USDT"),
        sync=SyncConfig(max_book_age_seconds=Decimal("2.00"), max_venue_skew_ms=250),
    )
    cfg2 = ReplayConfig(
        dataset_id="ds_det",
        dataset_manifest_sha256=_MANIFEST_SHA,
        scope="cross_exchange",
        exchanges=("binance", "kraken"),
        symbols=("BTC/USDT", "ETH/USDT"),
        sync=SyncConfig(max_book_age_seconds=Decimal("2"), max_venue_skew_ms=250),
    )
    spec1 = cfg1.to_replay_spec()
    spec2 = ReplaySpec.from_config(cfg2)
    assert spec1.replay_spec_id == spec2.replay_spec_id
    assert len(spec1.replay_spec_id) == 64

    cfg3 = cfg2.model_copy(update={"l2_gap_policy": "resync_on_snapshot"})
    assert cfg3.to_replay_spec().replay_spec_id != spec1.replay_spec_id


def test_replay_limits_defaults_and_non_finite_rejection() -> None:
    limits = ReplayLimits()
    assert limits.memory_target_bytes == DEFAULT_MEMORY_TARGET_BYTES
    assert limits.max_event_bytes == 1024 * 1024
    assert limits.max_reorder_buffer_events == 10_000

    with pytest.raises(ValidationError):
        ReplayLimits(max_processing_seconds=float("inf"))
    with pytest.raises(ValidationError):
        ReplayLimits(max_processing_seconds=float("nan"))
    with pytest.raises(ValidationError):
        ReplayLimits(max_reorder_buffer_events=0)


def test_run_manifest_validates_ownership_and_utc_timestamp() -> None:
    now = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    manifest = RunManifest(
        run_id="run_001",
        replay_spec_id="b" * 64,
        dataset_id="ds_001",
        dataset_manifest_sha256=_MANIFEST_SHA,
        availability_mode="arrival_time",
        fidelity_tier="orderbook_l2_snapshot",
        created_at_utc=now,
    )
    assert manifest.workspace_kind == REPLAY_WORKSPACE_KIND
    assert manifest.created_at_utc.tzinfo == timezone.utc
    assert manifest.financial_output_digest is None

    with pytest.raises(ValidationError):
        RunManifest(
            run_id="run_001",
            replay_spec_id="b" * 64,
            dataset_id="ds_001",
            dataset_manifest_sha256=_MANIFEST_SHA,
            availability_mode="arrival_time",
            fidelity_tier="orderbook_l2_snapshot",
            created_at_utc=datetime(2026, 9, 1, 12, 0, 0),  # naive
        )


def test_simulation_clock_strictly_monotonic_and_utc_only() -> None:
    clock = SimulationClock()
    assert not clock.is_initialized
    with pytest.raises(LookAheadViolationError, match="CLOCK_UNINITIALIZED"):
        clock.now()

    t1 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    t2 = t1 + timedelta(seconds=5)
    assert clock.advance_to(t1) == t1
    assert clock.is_initialized
    assert clock.now() == t1
    # Equal timestamp is a valid no-op.
    assert clock.advance_to(t1) == t1
    # Forward jump works.
    assert clock.advance_to(t2) == t2
    # Backward jump raises LookAheadViolationError.
    with pytest.raises(LookAheadViolationError, match="CLOCK_BACKWARD_JUMP"):
        clock.advance_to(t1)
    # Naive datetime, float, int, and bool are rejected.
    for bad in (datetime(2026, 9, 1, 12, 0, 10), 1700000000.0, 1700000000, True):
        with pytest.raises(LookAheadViolationError, match="INVALID_CLOCK_TIMESTAMP"):
            clock.advance_to(bad)  # type: ignore[arg-type]
