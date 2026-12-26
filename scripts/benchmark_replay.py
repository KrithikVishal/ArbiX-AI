#!/usr/bin/env python3
"""Deterministic replay throughput & memory benchmark harness (Milestone 10.4).

Measures reproducible synthetic L2 replay throughput, peak scheduler buffer depth,
Python tracemalloc peak bytes, and process peak RSS (``resource.getrusage`` on
Unix, ``GetProcessMemoryInfo`` / ``PeakWorkingSetSize`` on Windows).

Environmental limitations:
    Reported throughput and memory numbers reflect this specific host environment,
    Python allocator behavior, filesystem speed, and synthetic two-venue snapshot
    workload. They are NOT universal production latency or memory guarantees.
    ``tracemalloc`` starts after dataset generation (measures replay-phase Python
    allocations only); ``generate_synthetic_l2_dataset()`` accumulates events in
    memory before writing, so this script does not claim end-to-end bounded memory.

Usage:
    python3 scripts/benchmark_replay.py --events 10000
    python3 scripts/benchmark_replay.py --events 100000 --seed 42
"""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import random
import sqlite3
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

# Allow running directly as `python3 scripts/benchmark_replay.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.historical import (
    HistoricalDatasetStore,
    HistoricalOrderBookSnapshotEvent,
    compute_event_payload_sha256,
)
from app.historical.models import DataQualityReport
from app.replay import (
    ReplayConfig,
    ReplayEngine,
    ReplayLimits,
    SyncConfig,
)
from app.risk.engine import RiskEngine
from app.risk.policy import RiskPolicy
from app.trading.config import PaperTradingConfig


def generate_synthetic_l2_dataset(
    dataset_root: Path,
    dataset_id: str,
    *,
    num_events: int,
    seed: int = 42,
    spike_probability: float = 0.0,
) -> str:
    """Generate a deterministic two-venue BTC/USDT snapshot dataset and return its manifest SHA."""
    if num_events < 2:
        raise ValueError("num_events must be >= 2.")
    rng = random.Random(seed)
    base_ts = datetime(2026, 9, 1, 0, 0, 0, tzinfo=timezone.utc)
    exchanges = ("binance", "kraken")

    events: list[HistoricalOrderBookSnapshotEvent] = []
    for i in range(num_events):
        ex = exchanges[i % 2]
        ts = base_ts + timedelta(milliseconds=(i // 2) * 500)
        drift = rng.randint(-50, 50)
        spike = rng.randint(500, 1500) if rng.random() < spike_probability else 0
        mid = 60_000 + drift + spike
        events.append(
            HistoricalOrderBookSnapshotEvent(
                exchange=ex,
                symbol="BTC/USDT",
                ingestion_timestamp_utc=ts,
                exchange_timestamp_utc=ts,
                collector_session_id="bench-s1",
                capture_sequence=i + 1,
                bids=[{"price": Decimal(mid - 5), "quantity": Decimal("2")}],
                asks=[{"price": Decimal(mid + 5), "quantity": Decimal("2")}],
            )
        )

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
    manifest = HistoricalDatasetStore(dataset_root).write_dataset(
        dataset_id=dataset_id,
        ordered_events=[(ev, compute_event_payload_sha256(ev)) for ev in events],
        quality_report=report,
        fidelity_tier="orderbook_l2_snapshot",
        availability_mode="arrival_time",
        validation_mode="strict",
        skew_policy="flag",
    )
    return manifest.manifest_sha256


def _get_windows_peak_rss_kb() -> int:
    """Read current process PeakWorkingSetSize via native Win32 API and return KB."""
    from ctypes import wintypes

    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.argtypes = ()
        get_current_process.restype = wintypes.HANDLE

        get_memory_info = getattr(kernel32, "K32GetProcessMemoryInfo", None)
        if get_memory_info is None:
            psapi = ctypes.WinDLL("psapi", use_last_error=True)  # type: ignore[attr-defined]
            get_memory_info = psapi.GetProcessMemoryInfo

        get_memory_info.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        )
        get_memory_info.restype = wintypes.BOOL

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        ok = get_memory_info(get_current_process(), ctypes.byref(counters), counters.cb)
    except OSError as exc:
        raise RuntimeError(f"Failed to invoke Windows GetProcessMemoryInfo: {exc}") from exc

    if not ok:
        err = ctypes.get_last_error() if hasattr(ctypes, "get_last_error") else 0
        raise RuntimeError(f"Windows GetProcessMemoryInfo failed with error code {err}.")

    peak_kb = int(counters.PeakWorkingSetSize) // 1024
    if peak_kb <= 0:
        raise RuntimeError(
            "Windows GetProcessMemoryInfo returned a non-positive PeakWorkingSetSize."
        )
    return peak_kb


def _get_peak_rss_kb() -> int:
    """Return process peak RSS (working set on Windows) normalized to kilobytes."""
    if sys.platform == "win32":
        return _get_windows_peak_rss_kb()

    try:
        import resource
    except ImportError as exc:
        raise RuntimeError(
            f"Process peak RSS measurement is unavailable on platform '{sys.platform}'."
        ) from exc

    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Linux reports ru_maxrss in KB; macOS/Darwin reports bytes.
    peak_kb = raw // 1024 if sys.platform == "darwin" else raw
    if peak_kb <= 0:
        raise RuntimeError("resource.getrusage returned a non-positive ru_maxrss.")
    return peak_kb


def run_replay_benchmark(
    *,
    num_events: int = 10_000,
    seed: int = 42,
    max_reorder_buffer_events: int = 64,
    max_reorder_window_ms: int = 1_000,
    spike_probability: float = 0.0,
) -> dict[str, Any]:
    """Run one isolated synthetic replay benchmark and return structured metrics."""
    with tempfile.TemporaryDirectory(prefix="arbix_bench_") as tmp_dir:
        base = Path(tmp_dir)
        ds_root = base / "historical"
        replay_root = base / "replays"
        dataset_id = f"bench_{num_events}_{seed}"
        manifest_sha = generate_synthetic_l2_dataset(
            ds_root,
            dataset_id,
            num_events=num_events,
            seed=seed,
            spike_probability=spike_probability,
        )

        cfg = ReplayConfig(
            dataset_id=dataset_id,
            dataset_manifest_sha256=manifest_sha,
            scope="cross_exchange",
            exchanges=("binance", "kraken"),
            symbols=("BTC/USDT",),
            sync=SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=1000),
            limits=ReplayLimits(
                max_reorder_buffer_events=max_reorder_buffer_events,
                max_reorder_window_ms=max_reorder_window_ms,
            ),
        )
        policy = RiskPolicy(
            currency="USDT",
            max_trade_notional=Decimal("5000"),
            max_open_exposure=Decimal("10000"),
            min_net_profit=Decimal("0"),
            min_net_return_percent=Decimal("0.30"),
            max_daily_loss=Decimal("500"),
        )
        engine = ReplayEngine(
            replay_config=cfg,
            paper_config=PaperTradingConfig(
                enabled=True,
                starting_balance=Decimal("10000"),
                max_order_book_age_seconds=10,
            ),
            risk_engine=RiskEngine(policy),
            dataset_root=ds_root,
            replay_root=replay_root,
            initial_balances={
                "binance": {"USDT": Decimal("5000"), "BTC": Decimal("0")},
                "kraken": {"USDT": Decimal("5000"), "BTC": Decimal("0.5")},
            },
        )

        tracemalloc.start()
        t_start = time.perf_counter()
        try:
            result = engine.run(
                run_id=f"bench_run_{num_events}_{seed}",
                candidate_generator=lambda _e, _m, _t: (),
            )
            elapsed = time.perf_counter() - t_start
            _, peak_tracemalloc = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        peak_rss_kb = _get_peak_rss_kb()
        throughput = result.events_processed / elapsed if elapsed > 0 else 0.0

        return {
            "events_requested": num_events,
            "events_processed": result.events_processed,
            "seed": seed,
            "elapsed_seconds": round(elapsed, 6),
            "throughput_events_per_sec": round(throughput, 2),
            "peak_scheduler_buffer": result.peak_scheduler_buffer,
            "max_reorder_buffer_events": max_reorder_buffer_events,
            "replay_phase_peak_tracemalloc_bytes": peak_tracemalloc,
            "peak_rss_kb": peak_rss_kb,
            "ambiguity_count": result.ambiguity_count,
            "late_dropped_events": result.late_dropped_events,
            "financial_output_digest": result.financial_output_digest,
            "python_version": sys.version.split()[0],
            "sqlite_version": sqlite3.sqlite_version,
            "platform": platform.platform(),
            "limitations": (
                "Measured on this host VM with synthetic two-venue L2 snapshots and no "
                "order execution callbacks; not a universal production guarantee. "
                "replay_phase_peak_tracemalloc_bytes starts after dataset generation and "
                "measures replay-phase Python allocations only. "
                "generate_synthetic_l2_dataset() accumulates all synthetic events in memory "
                "before writing; this benchmark does not claim end-to-end bounded memory."
            ),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="ArbiX AI deterministic replay benchmark")
    parser.add_argument("--events", type=int, default=10_000, help="Number of synthetic events")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed")
    parser.add_argument("--buffer", type=int, default=64, help="max_reorder_buffer_events")
    parser.add_argument("--window-ms", type=int, default=1000, help="max_reorder_window_ms")
    parser.add_argument("--spike-prob", type=float, default=0.0, help="Price spike probability")
    args = parser.parse_args()

    metrics = run_replay_benchmark(
        num_events=args.events,
        seed=args.seed,
        max_reorder_buffer_events=args.buffer,
        max_reorder_window_ms=args.window_ms,
        spike_probability=args.spike_prob,
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
