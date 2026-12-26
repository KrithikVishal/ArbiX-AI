"""Pure UTC reporting-period parsing and validation (Milestone 8.2).

Zero Streamlit imports. All timestamps are normalized to UTC, and inverted
periods (``since > until``) raise ``AnalyticsDataError("INVALID_PERIOD: ...")``.
"""

from __future__ import annotations

from datetime import date, datetime, time, timezone

from app.analytics.exceptions import AnalyticsDataError
from app.data.models import _normalize_utc_timestamp


def validate_utc_period(
    since: datetime | None,
    until: datetime | None,
) -> tuple[datetime | None, datetime | None]:
    """Normalize optional period bounds to UTC and reject ``since > until``."""
    try:
        period_start = _normalize_utc_timestamp(since) if since is not None else None
        period_end = _normalize_utc_timestamp(until) if until is not None else None
    except ValueError as exc:
        raise AnalyticsDataError(f"INVALID_PERIOD: {exc}") from exc

    if period_start is not None and period_end is not None and period_start > period_end:
        raise AnalyticsDataError(
            f"INVALID_PERIOD: period_start ({period_start.isoformat()}) "
            f"exceeds period_end ({period_end.isoformat()}).",
            details={
                "period_start": period_start.isoformat(),
                "period_end": period_end.isoformat(),
            },
        )
    return period_start, period_end


def parse_utc_period(
    *,
    enabled: bool,
    since_date: date | None = None,
    since_time: time | None = None,
    until_date: date | None = None,
    until_time: time | None = None,
) -> tuple[datetime | None, datetime | None]:
    """Build and validate UTC ``(since, until)`` bounds from date/time inputs."""
    if not enabled:
        return None, None

    since_dt: datetime | None = None
    until_dt: datetime | None = None

    if since_date is not None:
        t_start = since_time if since_time is not None else time(0, 0, 0)
        if t_start.tzinfo is not None:
            since_dt = datetime.combine(since_date, t_start).astimezone(timezone.utc)
        else:
            since_dt = datetime.combine(since_date, t_start, tzinfo=timezone.utc)

    if until_date is not None:
        t_end = until_time if until_time is not None else time(23, 59, 59)
        if t_end.tzinfo is not None:
            until_dt = datetime.combine(until_date, t_end).astimezone(timezone.utc)
        else:
            until_dt = datetime.combine(until_date, t_end, tzinfo=timezone.utc)

    return validate_utc_period(since_dt, until_dt)
