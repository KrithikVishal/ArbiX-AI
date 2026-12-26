"""Integration tests for CheckpointManager, ReplayEngine determinism, and BacktestEngine."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from app.backtesting import BacktestConfig, BacktestEngine
from app.historical import (
    HistoricalDatasetStore,
    HistoricalOrderBookSnapshotEvent,
    compute_event_payload_sha256,
)
from app.historical.models import DataQualityReport
from app.replay import (
    CheckpointCompatibilityError,
    CheckpointIntegrityError,
    CheckpointManager,
    DeterminismMismatchError,
    ReplayCheckpoint,
    ReplayConfig,
    SyncConfig,
    verify_determinism,
)
from app.risk.policy import RiskPolicy
from app.trading.config import PaperTradingConfig

_SPEC_SHA = "1" * 64
_DS_SHA = "2" * 64


def _write_cross_exchange_dataset(root: Path, dataset_id: str) -> str:
    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=1)
    events = [
        # Wide spread: buy BTC on binance at 60000, sell on kraken at 61200 (~2% gross).
        HistoricalOrderBookSnapshotEvent(
            exchange="binance",
            symbol="BTC/USDT",
            ingestion_timestamp_utc=t0,
            exchange_timestamp_utc=t0,
            collector_session_id="s1",
            capture_sequence=1,
            bids=[{"price": Decimal("59990"), "quantity": Decimal("1")}],
            asks=[{"price": Decimal("60000"), "quantity": Decimal("1")}],
        ),
        HistoricalOrderBookSnapshotEvent(
            exchange="kraken",
            symbol="BTC/USDT",
            ingestion_timestamp_utc=t0,
            exchange_timestamp_utc=t0,
            collector_session_id="s1",
            capture_sequence=2,
            bids=[{"price": Decimal("61200"), "quantity": Decimal("1")}],
            asks=[{"price": Decimal("61210"), "quantity": Decimal("1")}],
        ),
        # Second snapshot where spread closes (no opportunity).
        HistoricalOrderBookSnapshotEvent(
            exchange="binance",
            symbol="BTC/USDT",
            ingestion_timestamp_utc=t1,
            exchange_timestamp_utc=t1,
            collector_session_id="s1",
            capture_sequence=3,
            bids=[{"price": Decimal("60500"), "quantity": Decimal("1")}],
            asks=[{"price": Decimal("60510"), "quantity": Decimal("1")}],
        ),
        HistoricalOrderBookSnapshotEvent(
            exchange="kraken",
            symbol="BTC/USDT",
            ingestion_timestamp_utc=t1,
            exchange_timestamp_utc=t1,
            collector_session_id="s1",
            capture_sequence=4,
            bids=[{"price": Decimal("60505"), "quantity": Decimal("1")}],
            asks=[{"price": Decimal("60515"), "quantity": Decimal("1")}],
        ),
    ]
    report = DataQualityReport(
        dataset_id=dataset_id,
        fidelity_tier="orderbook_l2_snapshot",
        availability_mode="arrival_time",
        validation_mode="strict",
        total_input_records=len(events),
        accepted_records=len(events),
        stale_book_check_status="unavailable",
        stale_book_count=None,
    )
    manifest = HistoricalDatasetStore(root).write_dataset(
        dataset_id=dataset_id,
        ordered_events=[(ev, compute_event_payload_sha256(ev)) for ev in events],
        quality_report=report,
        fidelity_tier="orderbook_l2_snapshot",
        availability_mode="arrival_time",
        validation_mode="strict",
        skew_policy="flag",
    )
    return manifest.manifest_sha256


def test_checkpoint_atomic_save_verify_and_divergence_matrix(tmp_path: Path) -> None:
    cfg = ReplayConfig(
        dataset_id="ds_ckpt",
        dataset_manifest_sha256=_DS_SHA,
        scope="cross_exchange",
        exchanges=("binance", "kraken"),
        symbols=("BTC/USDT",),
        sync=SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=500),
    )
    spec = cfg.to_replay_spec()
    mgr = CheckpointManager(tmp_path / "checkpoints")
    ckpt = ReplayCheckpoint(
        replay_spec_id=spec.replay_spec_id,
        dataset_manifest_sha256=spec.dataset_manifest_sha256,
        availability_mode="arrival_time",
        fidelity_tier="orderbook_l2_snapshot",
        partition_relative_path="binance/BTC_2f_USDT/2026-09-01.jsonl.gz",
        logical_line_index=5,
        emitted_event_count=6,
        last_event_hash="a" * 64,
        clock_now_utc=datetime(2026, 9, 1, 12, 0, 5, tzinfo=timezone.utc),
        next_execution_ordinal=2,
        replay_db_entry_seq=4,
        last_persisted_execution_id="exec-0001",
        persisted_execution_count=1,
        portfolio_state_digest="b" * 64,
    )
    path = mgr.save_atomic(ckpt, sequence=1)
    assert path.is_file()

    # Exact anchor match succeeds.
    loaded = mgr.load_and_verify(
        path,
        expected_spec=spec,
        recovered_entry_seq=4,
        recovered_last_execution_id="exec-0001",
        recovered_execution_count=1,
        recovered_portfolio_state_digest="b" * 64,
    )
    assert loaded.logical_line_index == 5

    # DB ahead of checkpoint halts loudly.
    with pytest.raises(CheckpointIntegrityError, match="DB_AHEAD_OF_CHECKPOINT_OPERATOR_REQUIRED"):
        mgr.load_and_verify(
            path,
            expected_spec=spec,
            recovered_entry_seq=5,
            recovered_last_execution_id="exec-0002",
            recovered_execution_count=2,
            recovered_portfolio_state_digest="b" * 64,
        )

    # Checkpoint ahead of DB halts loudly.
    with pytest.raises(CheckpointIntegrityError, match="CHECKPOINT_AHEAD_OF_DB_OPERATOR_REQUIRED"):
        mgr.load_and_verify(
            path,
            expected_spec=spec,
            recovered_entry_seq=2,
            recovered_last_execution_id=None,
            recovered_execution_count=0,
            recovered_portfolio_state_digest="b" * 64,
        )

    # Mismatched anchor digest halts loudly.
    with pytest.raises(CheckpointIntegrityError, match="PERSISTENCE_ANCHOR_MISMATCH"):
        mgr.load_and_verify(
            path,
            expected_spec=spec,
            recovered_entry_seq=4,
            recovered_last_execution_id="exec-0001",
            recovered_execution_count=1,
            recovered_portfolio_state_digest="f" * 64,
        )

    # Spec mismatch raises CheckpointCompatibilityError.
    other_spec = cfg.model_copy(update={"l2_gap_policy": "resync_on_snapshot"}).to_replay_spec()
    with pytest.raises(CheckpointCompatibilityError, match="CHECKPOINT_SPEC_MISMATCH"):
        mgr.load_and_verify(
            path,
            expected_spec=other_spec,
            recovered_entry_seq=4,
            recovered_last_execution_id="exec-0001",
            recovered_execution_count=1,
            recovered_portfolio_state_digest="b" * 64,
        )

    # Tampered JSON checksum raises CHECKPOINT_CHECKSUM_MISMATCH.
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["logical_line_index"] = 99
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError, match="CHECKPOINT_CHECKSUM_MISMATCH"):
        mgr.load_and_verify(
            path,
            expected_spec=spec,
            recovered_entry_seq=4,
            recovered_last_execution_id="exec-0001",
            recovered_execution_count=1,
            recovered_portfolio_state_digest="b" * 64,
        )


def test_backtest_engine_deterministic_repeat_and_accounting(tmp_path: Path) -> None:
    ds_root = tmp_path / "historical"
    replay_root = tmp_path / "replays"
    manifest_sha = _write_cross_exchange_dataset(ds_root, "ds_bt_01")

    t0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)
    t_end = t0 + timedelta(seconds=10)
    bt_cfg = BacktestConfig(
        dataset_id="ds_bt_01",
        dataset_manifest_sha256=manifest_sha,
        strategy_kind="cross_exchange",
        exchanges=("binance", "kraken"),
        symbols=("BTC/USDT",),
        start_utc=t0,
        end_utc=t_end,
        initial_balances={
            "binance": {"USDT": Decimal("5000"), "BTC": Decimal("0")},
            "kraken": {"USDT": Decimal("5000"), "BTC": Decimal("0.5")},
        },
        trade_quote_amount=Decimal("600"),
        min_profit_percent=Decimal("0.30"),
        sync=SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=1000),
        risk_policy=RiskPolicy(
            currency="USDT",
            max_trade_notional=Decimal("2000"),
            max_open_exposure=Decimal("5000"),
            min_net_profit=Decimal("0"),
            min_net_return_percent=Decimal("0.30"),
            max_daily_loss=Decimal("500"),
        ),
        paper_config=PaperTradingConfig(
            enabled=True,
            starting_balance=Decimal("10000"),
            max_order_book_age_seconds=10,
        ),
        fixed_fee_rate=Decimal("0.001"),
    )
    engine = BacktestEngine(dataset_root=ds_root, replay_root=replay_root)
    r1 = engine.run(bt_cfg, run_id="bt_run_01", portfolio_id="bt-shared")
    r2 = engine.run(bt_cfg, run_id="bt_run_02", portfolio_id="bt-shared")

    # Identical replay specs across two fresh run_ids produce identical financial digests.
    verify_determinism(
        r1.financial_output_digest,
        r2.financial_output_digest,
        replay_spec_id=r1.replay_result.replay_spec_id,
    )
    assert r1.metrics.initial_equity > Decimal("10000")  # includes 0.5 BTC valued at start_utc
    assert r1.metrics.net_pnl == r1.metrics.gross_pnl - r1.metrics.total_fees
    assert r1.metrics.net_pnl == r1.metrics.final_equity - r1.metrics.initial_equity
    assert r1.metrics.realized_pnl + r1.metrics.unrealized_pnl == r1.metrics.net_pnl
    assert r1.equity_curve[-1].equity == r1.metrics.final_equity
    assert r1.metrics.sufficient_sample is False
    assert r1.metrics.annualized_return_percent is None  # duration < 1 day
    assert r1.replay_result.status == "completed"

    with pytest.raises(DeterminismMismatchError, match="DETERMINISM_MISMATCH"):
        verify_determinism("a" * 64, "b" * 64, replay_spec_id=r1.replay_result.replay_spec_id)
