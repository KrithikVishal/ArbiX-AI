"""Reusable exact-Decimal metric helpers for ArbiX AI analytics (Milestone 7.0)."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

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
    # Exact Decimal from integer components (never binary float)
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
