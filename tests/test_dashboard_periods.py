"""Pure UTC reporting-period parsing and validation tests (Milestone 8.2)."""

from __future__ import annotations

import ast
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pytest

from app.analytics.exceptions import AnalyticsDataError
from app.dashboard.periods import parse_utc_period, validate_utc_period


def test_periods_module_has_no_streamlit_imports() -> None:
    tree = ast.parse(Path("app/dashboard/periods.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("streamlit")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("streamlit")


def test_parse_utc_period_disabled_and_enabled() -> None:
    assert parse_utc_period(enabled=False, since_date=date(2026, 1, 1)) == (None, None)

    s, u = parse_utc_period(
        enabled=True,
        since_date=date(2026, 5, 1),
        since_time=time(10, 0, 0),
        until_date=date(2026, 5, 2),
        until_time=time(12, 30, 0),
    )
    assert s == datetime(2026, 5, 1, 10, 0, 0, tzinfo=timezone.utc)
    assert u == datetime(2026, 5, 2, 12, 30, 0, tzinfo=timezone.utc)


def test_validate_utc_period_normalizes_and_rejects_inverted() -> None:
    ist = timezone(timedelta(hours=5, minutes=30))
    t1 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=ist)
    t2 = t1.astimezone(timezone.utc)
    s, u = validate_utc_period(t1, t2)
    assert s == u
    assert s is not None and s.tzinfo == timezone.utc

    with pytest.raises(AnalyticsDataError, match="INVALID_PERIOD") as exc_info:
        validate_utc_period(t2 + timedelta(seconds=1), t2)
    assert "period_start" in exc_info.value.details
    assert "period_end" in exc_info.value.details

    with pytest.raises(AnalyticsDataError, match="INVALID_PERIOD"):
        parse_utc_period(
            enabled=True,
            since_date=date(2026, 6, 2),
            until_date=date(2026, 6, 1),
        )
