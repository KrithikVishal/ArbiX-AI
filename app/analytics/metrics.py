"""Reusable exact-Decimal metric helpers for ArbiX AI analytics (Milestones 7.0–7.1)."""

from __future__ import annotations

import math
from datetime import datetime
from decimal import Decimal
from typing import Sequence

from app.analytics.models import DurationStatistics, FillRatioDistribution
from app.data.models import _normalize_utc_timestamp


def compute_execution_duration_seconds(
    started_at: datetime,
    completed_at: datetime | None,
) -> Decimal | None:
    """Return exact elapsed seconds between UTC start and completion, or ``None``.

    Returns ``None`` when ``completed_at`` is absent or precedes ``started_at``
    rather than fabricating zero duration.
    """
    if completed_at is None:
        return None
    start = _normalize_utc_timestamp(started_at)
    end = _normalize_utc_timestamp(completed_at)
    if end < start:
        return None
    delta = end - start
    return (
        Decimal(delta.days) * Decimal("86400")
        + Decimal(delta.seconds)
        + Decimal(delta.microseconds) / Decimal("1000000")
    )


def compute_fill_ratio(
    filled_quantity: Decimal,
    requested_quantity: Decimal,
) -> Decimal | None:
    """Return ``filled / requested`` as exact Decimal, or ``None`` if requested <= 0."""
    if requested_quantity <= Decimal("0"):
        return None
    return filled_quantity / requested_quantity


def compute_unfilled_quantity(
    requested_quantity: Decimal,
    filled_quantity: Decimal,
) -> Decimal:
    """Return non-negative unfilled base quantity using exact Decimal subtraction."""
    diff = requested_quantity - filled_quantity
    return diff if diff > Decimal("0") else Decimal("0")


def compute_rate(numerator: int, denominator: int) -> Decimal | None:
    """Return exact Decimal fraction ``numerator / denominator``, or ``None`` if denominator <= 0."""
    if denominator <= 0:
        return None
    return Decimal(numerator) / Decimal(denominator)


def compute_average_decimal(values: Sequence[Decimal]) -> Decimal | None:
    """Return exact arithmetic mean of ``values``, or ``None`` when empty."""
    if not values:
        return None
    return sum(values, Decimal("0")) / Decimal(len(values))


def compute_nearest_rank_percentile(
    sorted_values: Sequence[Decimal],
    percentile: int,
) -> Decimal | None:
    """Return nearest-rank percentile for pre-sorted values (requires >= 2 observations)."""
    n = len(sorted_values)
    if n < 2:
        return None
    rank = math.ceil((percentile / 100) * n)
    idx = max(0, min(n - 1, rank - 1))
    return sorted_values[idx]


def compute_duration_statistics(
    durations: Sequence[Decimal | None],
) -> DurationStatistics:
    """Compute exact Decimal duration statistics, excluding ``None`` / negative values."""
    valid = sorted(d for d in durations if d is not None and d >= Decimal("0"))
    excluded = len(durations) - len(valid)
    n = len(valid)
    if n == 0:
        return DurationStatistics(observation_count=0, excluded_count=excluded)

    if n % 2 == 1:
        median = valid[n // 2]
    else:
        median = (valid[n // 2 - 1] + valid[n // 2]) / Decimal("2")

    return DurationStatistics(
        observation_count=n,
        excluded_count=excluded,
        average_seconds=compute_average_decimal(valid),
        median_seconds=median,
        min_seconds=valid[0],
        max_seconds=valid[-1],
        p90_seconds=compute_nearest_rank_percentile(valid, 90),
        p95_seconds=compute_nearest_rank_percentile(valid, 95),
    )


def compute_fill_ratio_distribution(
    ratios: Sequence[Decimal | None],
) -> FillRatioDistribution:
    """Bucket per-order fill ratios into deterministic distribution counts."""
    zero = 0
    gt_0_to_25 = 0
    gt_25_to_50 = 0
    gt_50_to_75 = 0
    gt_75_lt_100 = 0
    full_100 = 0
    invalid = 0

    for ratio in ratios:
        if ratio is None or not ratio.is_finite() or ratio < Decimal("0") or ratio > Decimal("1"):
            invalid += 1
        elif ratio == Decimal("0"):
            zero += 1
        elif ratio <= Decimal("0.25"):
            gt_0_to_25 += 1
        elif ratio <= Decimal("0.50"):
            gt_25_to_50 += 1
        elif ratio <= Decimal("0.75"):
            gt_50_to_75 += 1
        elif ratio < Decimal("1"):
            gt_75_lt_100 += 1
        else:
            full_100 += 1

    return FillRatioDistribution(
        zero=zero,
        gt_0_to_25=gt_0_to_25,
        gt_25_to_50=gt_25_to_50,
        gt_50_to_75=gt_50_to_75,
        gt_75_lt_100=gt_75_lt_100,
        full_100=full_100,
        invalid_or_unavailable=invalid,
    )
