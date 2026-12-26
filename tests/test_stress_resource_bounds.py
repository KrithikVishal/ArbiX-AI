"""Milestone 10.4 stress and resource-bound verification tests.

Distinguishes deterministic correctness/bound assertions from performance benchmarks.
Avoids flaky assertions tied to machine-specific wall-clock execution speed.
"""

from __future__ import annotations

import tracemalloc
from datetime import datetime, timedelta, timezone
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
    CheckpointManager,
    ReplayCheckpoint,
    ReplayConfig,
    ReplayEngine,
    ReplayLimitExceededError,
    ReplayLimits,
    SyncConfig,
    verify_determinism,
)
from app.risk.engine import RiskEngine
from app.risk.fees import FeeSchedule
from app.risk.policy import RiskPolicy
from app.strategies.cross_exchange import CrossExchangeArbitrageEngine
from app.trading.config import PaperTradingConfig
from scripts.benchmark_replay import run_replay_benchmark


def _snap(ex: str, sym: str, ts: datetime, bid: str, ask: str, seq: int) -> HistoricalOrderBookSnapshotEvent:
    return HistoricalOrderBookSnapshotEvent(
        exchange=ex,
        symbol=sym,
        ingestion_timestamp_utc=ts,
        exchange_timestamp_utc=ts,
        collector_session_id="stress-s1",
        capture_sequence=seq,
        bids=[{"price": Decimal(bid), "quantity": Decimal("2")}],
        asks=[{"price": Decimal(ask), "quantity": Decimal("2")}],
    )


def _write_ds(root: Path, dataset_id: str, events: list) -> str:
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
    return HistoricalDatasetStore(root).write_dataset(
        dataset_id=dataset_id,
        ordered_events=[(ev, compute_event_payload_sha256(ev)) for ev in events],
        quality_report=report,
        fidelity_tier="orderbook_l2_snapshot",
        availability_mode="arrival_time",
        validation_mode="strict",
        skew_policy="flag",
    ).manifest_sha256


def test_checkpoint_size_limit_rejects_oversized_without_corrupting_prior(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    mgr_ok = CheckpointManager(ckpt_dir, max_checkpoint_bytes=100_000)
    base = ReplayCheckpoint(
        replay_spec_id="a" * 64,
        dataset_manifest_sha256="b" * 64,
        availability_mode="arrival_time",
        fidelity_tier="orderbook_l2_snapshot",
        partition_relative_path="binance/BTC_2f_USDT/2026-09-01.jsonl.gz",
        logical_line_index=1,
        emitted_event_count=2,
        last_event_hash="c" * 64,
        clock_now_utc=datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc),
        next_execution_ordinal=1,
        replay_db_entry_seq=2,
        last_persisted_execution_id=None,
        persisted_execution_count=0,
        portfolio_state_digest="d" * 64,
    )
    valid_path = mgr_ok.save_atomic(base, sequence=1)
    assert valid_path.is_file()
    orig_bytes = valid_path.read_bytes()

    mgr_tiny = CheckpointManager(ckpt_dir, max_checkpoint_bytes=64)
    with pytest.raises(ReplayLimitExceededError, match="CHECKPOINT_TOO_LARGE"):
        mgr_tiny.save_atomic(base, sequence=2)

    assert valid_path.read_bytes() == orig_bytes
    assert not (ckpt_dir / "ckpt_00000002.json").exists()


def test_long_running_replay_keeps_buffer_and_diagnostics_bounded(tmp_path: Path) -> None:
    ds_root = tmp_path / "historical"
    replay_root = tmp_path / "replays"
    base_ts = datetime(2026, 9, 1, 0, 0, 0, tzinfo=timezone.utc)
    events = []
    seq = 1
    for i in range(1000):
        ts = base_ts + timedelta(milliseconds=i * 500)
        events.append(_snap("binance", "BTC/USDT", ts, "59990", "60000", seq))
        seq += 1
        events.append(_snap("kraken", "BTC/USDT", ts, "60005", "60015", seq))
        seq += 1
    manifest_sha = _write_ds(ds_root, "ds_long_stress", events)

    cfg = ReplayConfig(
        dataset_id="ds_long_stress",
        dataset_manifest_sha256=manifest_sha,
        scope="cross_exchange",
        exchanges=("binance", "kraken"),
        symbols=("BTC/USDT",),
        sync=SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=1000),
        limits=ReplayLimits(max_reorder_buffer_events=16, max_reorder_window_ms=1000),
    )
    policy = RiskPolicy(
        currency="USDT",
        max_trade_notional=Decimal("5000"),
        max_open_exposure=Decimal("10000"),
        min_net_profit=Decimal("0"),
        min_net_return_percent=Decimal("0.30"),
        max_daily_loss=Decimal("500"),
    )
    strategy = CrossExchangeArbitrageEngine(
        FeeSchedule(exchange_taker_fees={"binance": Decimal("0.001"), "kraken": Decimal("0.001")}),
        min_profit_percent=Decimal("0.30"),
    )

    from app.replay import CandidateSpec

    def _gen(_env, _ms, _t):
        return [
            CandidateSpec(
                required_legs=(("binance", "BTC/USDT"), ("kraken", "BTC/USDT")),
                recalculate=lambda books, now_ts: strategy.evaluate_direction(
                    symbol="BTC/USDT",
                    buy_exchange="binance",
                    sell_exchange="kraken",
                    buy_book=books.get(("binance", "BTC/USDT")),
                    sell_book=books.get(("kraken", "BTC/USDT")),
                    quote_amount=Decimal("600"),
                    now=now_ts,
                ),
            )
        ]

    engine = ReplayEngine(
        replay_config=cfg,
        paper_config=PaperTradingConfig(enabled=True, starting_balance=Decimal("10000"), max_order_book_age_seconds=10),
        risk_engine=RiskEngine(policy),
        dataset_root=ds_root,
        replay_root=replay_root,
        initial_balances={"binance": {"USDT": Decimal("5000")}, "kraken": {"USDT": Decimal("5000")}},
        max_resync_records=5,
        max_retained_rejection_reasons=10,
    )

    tracemalloc.start()
    try:
        res = engine.run(run_id="long_stress_01", candidate_generator=_gen)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert res.events_processed == 2000
    assert res.peak_scheduler_buffer <= 16
    assert len(res.rejection_reasons) == 10
    assert res.rejection_reasons_truncated is True
    assert res.executions_rejected > 10
    # Verifies replay-phase allocation only (synthetic dataset is built before tracemalloc.start()).
    assert peak_bytes > 0


def test_benchmark_harness_deterministic_and_reports_metrics() -> None:
    m1 = run_replay_benchmark(num_events=400, seed=7, max_reorder_buffer_events=32)
    m2 = run_replay_benchmark(num_events=400, seed=7, max_reorder_buffer_events=32)

    assert m1["events_processed"] == 400
    assert m1["peak_scheduler_buffer"] <= 32
    assert m1["throughput_events_per_sec"] > 0
    assert m1["replay_phase_peak_tracemalloc_bytes"] > 0
    assert m1["peak_rss_kb"] > 0
    assert "replay-phase" in m1["limitations"]
    verify_determinism(
        m1["financial_output_digest"],
        m2["financial_output_digest"],
        replay_spec_id="bench-spec",
    )


def test_benchmark_imports_without_resource_module(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    import importlib
    import scripts.benchmark_replay as bench_mod

    real_import = builtins.__import__

    def _block_resource(name: str, *args, **kwargs):
        if name == "resource":
            raise ModuleNotFoundError("No module named 'resource'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_resource)
    reloaded = importlib.reload(bench_mod)
    assert hasattr(reloaded, "_get_peak_rss_kb")
    assert hasattr(reloaded, "run_replay_benchmark")


def test_get_peak_rss_kb_windows_api_and_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes
    import sys
    import scripts.benchmark_replay as bench_mod

    def _make_fake_windll(*, ok: bool, peak_bytes: int):
        class _FakeFn:
            argtypes: object = None
            restype: object = None

            def __call__(self, *args):
                if len(args) == 0:
                    return 1  # GetCurrentProcess handle
                counters_ptr = args[1]
                counters_obj = counters_ptr._obj
                counters_obj.PeakWorkingSetSize = peak_bytes
                return 1 if ok else 0

        class _FakeKernel32:
            def __init__(self) -> None:
                self.GetCurrentProcess = _FakeFn()
                self.K32GetProcessMemoryInfo = _FakeFn()

        return lambda name, use_last_error=False: _FakeKernel32()

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", _make_fake_windll(ok=True, peak_bytes=65 * 1024 * 1024), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 0, raising=False)
    assert bench_mod._get_peak_rss_kb() == 65 * 1024

    # API failure raises explicitly instead of fabricating a value
    monkeypatch.setattr(ctypes, "WinDLL", _make_fake_windll(ok=False, peak_bytes=0), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
    with pytest.raises(RuntimeError, match="GetProcessMemoryInfo failed"):
        bench_mod._get_peak_rss_kb()

    # Non-positive PeakWorkingSetSize raises explicitly
    monkeypatch.setattr(ctypes, "WinDLL", _make_fake_windll(ok=True, peak_bytes=0), raising=False)
    with pytest.raises(RuntimeError, match="non-positive PeakWorkingSetSize"):
        bench_mod._get_peak_rss_kb()


def test_get_peak_rss_kb_unix_linux_and_darwin(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types
    import scripts.benchmark_replay as bench_mod

    fake_resource = types.SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _who: types.SimpleNamespace(ru_maxrss=1024 * 50),
    )
    monkeypatch.setitem(sys.modules, "resource", fake_resource)

    monkeypatch.setattr(sys, "platform", "linux")
    assert bench_mod._get_peak_rss_kb() == 1024 * 50

    monkeypatch.setattr(sys, "platform", "darwin")
    assert bench_mod._get_peak_rss_kb() == 50
