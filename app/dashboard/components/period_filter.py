"""Streamlit-only UTC reporting-period filter component (Milestone 8.2).

Delegates all parsing and validation to ``app/dashboard/periods.py``.
"""

from __future__ import annotations

from datetime import datetime, time

import streamlit as st

from app.dashboard.periods import parse_utc_period


def render_period_filter(
    *,
    key_prefix: str,
) -> tuple[datetime | None, datetime | None]:
    """Render optional UTC ``since`` / ``until`` controls and return validated bounds."""
    enabled = st.sidebar.checkbox(
        "Filter by UTC reporting period",
        value=False,
        key=f"{key_prefix}_period_enabled",
    )
    if not enabled:
        return None, None

    since_date = st.sidebar.date_input("Since date (UTC)", key=f"{key_prefix}_since_date")
    since_time = st.sidebar.time_input(
        "Since time (UTC)",
        value=time(0, 0, 0),
        key=f"{key_prefix}_since_time",
    )
    until_date = st.sidebar.date_input("Until date (UTC)", key=f"{key_prefix}_until_date")
    until_time = st.sidebar.time_input(
        "Until time (UTC)",
        value=time(23, 59, 59),
        key=f"{key_prefix}_until_time",
    )
    return parse_utc_period(
        enabled=True,
        since_date=since_date,
        since_time=since_time,
        until_date=until_date,
        until_time=until_time,
    )
