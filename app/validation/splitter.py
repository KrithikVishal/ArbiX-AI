"""Chronological train/validation/test and walk-forward splitters (Milestone 10.3).

Strictly prevents overlapping windows and future-data leakage via purge gaps.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

from app.validation.models import (
    SplitConfig,
    TimeWindow,
    WalkForwardConfig,
    WalkForwardWindow,
)


def create_chronological_splits(
    start_utc: datetime,
    end_utc: datetime,
    config: SplitConfig,
) -> tuple[TimeWindow, TimeWindow, TimeWindow]:
    """Split ``[start_utc, end_utc]`` into non-overlapping train/validation/test windows."""
    if start_utc.tzinfo is None or end_utc.tzinfo is None:
        raise ValueError("Timestamps must be timezone-aware UTC datetimes.")
    total_s = Decimal(str((end_utc - start_utc).total_seconds()))
    purge_total = Decimal(config.purge_gap_seconds * 2)
    usable_s = total_s - purge_total
    if usable_s <= Decimal("0"):
        raise ValueError(
            "INSUFFICIENT_SPAN: total duration cannot accommodate two purge gaps."
        )

    train_s = usable_s * config.train_fraction
    val_s = usable_s * config.validation_fraction
    gap = timedelta(seconds=config.purge_gap_seconds)

    train_end = start_utc + timedelta(seconds=float(train_s))
    val_start = train_end + gap
    val_end = val_start + timedelta(seconds=float(val_s))
    test_start = val_end + gap

    if not (start_utc < train_end <= val_start < val_end <= test_start < end_utc):
        raise ValueError("INSUFFICIENT_SPAN: split produced empty or overlapping windows.")

    return (
        TimeWindow(start_utc=start_utc, end_utc=train_end),
        TimeWindow(start_utc=val_start, end_utc=val_end),
        TimeWindow(start_utc=test_start, end_utc=end_utc),
    )


def create_walk_forward_windows(
    start_utc: datetime,
    end_utc: datetime,
    config: WalkForwardConfig,
) -> tuple[WalkForwardWindow, ...]:
    """Generate chronological rolling or anchored walk-forward windows with purge gaps."""
    if start_utc.tzinfo is None or end_utc.tzinfo is None:
        raise ValueError("Timestamps must be timezone-aware UTC datetimes.")
    if end_utc <= start_utc:
        raise ValueError("end_utc must be strictly after start_utc.")

    train_delta = timedelta(seconds=config.train_window_seconds)
    test_delta = timedelta(seconds=config.test_window_seconds)
    step_delta = timedelta(seconds=config.step_seconds)
    purge_delta = timedelta(seconds=config.purge_gap_seconds)

    windows: list[WalkForwardWindow] = []
    idx = 0
    while True:
        offset = step_delta * idx
        train_start = start_utc if config.mode == "anchored" else start_utc + offset
        train_end = start_utc + train_delta + offset
        test_start = train_end + purge_delta
        test_end = test_start + test_delta
        if test_end > end_utc:
            break
        windows.append(
            WalkForwardWindow(
                index=idx,
                train=TimeWindow(start_utc=train_start, end_utc=train_end),
                test=TimeWindow(start_utc=test_start, end_utc=test_end),
                purge_gap_seconds=config.purge_gap_seconds,
            )
        )
        idx += 1

    if not windows:
        raise ValueError(
            "INSUFFICIENT_SPAN: dataset span is too short to form a single walk-forward window."
        )
    return tuple(windows)


__all__ = [
    "create_chronological_splits",
    "create_walk_forward_windows",
]
