"""Shared header component: title, PAPER TRADING ONLY banner, selector, and refresh."""

from __future__ import annotations

from datetime import datetime
from typing import Sequence

import streamlit as st


def render_header(
    *,
    app_name: str,
    portfolio_ids: Sequence[str],
    retrieved_at_utc: datetime | None = None,
) -> tuple[str | None, bool]:
    """Render shared dashboard header and return ``(selected_portfolio_id, refresh_clicked)``."""
    st.title(app_name)
    st.warning("PAPER TRADING ONLY — Read-only research dashboard. No real trading or credentials.")

    col_sel, col_btn, col_ts = st.columns([3, 1, 2])
    selected: str | None = None
    with col_sel:
        if portfolio_ids:
            selected = st.selectbox(
                "Portfolio",
                options=list(portfolio_ids),
                key="selected_portfolio_id",
            )
        else:
            st.info("No persisted portfolios found.")

    with col_btn:
        st.write("")
        refresh_clicked = st.button("Refresh", use_container_width=True)

    with col_ts:
        if retrieved_at_utc is not None:
            st.caption(f"Retrieved at (UTC): {retrieved_at_utc.isoformat()}")
        else:
            st.caption("Retrieved at (UTC): —")

    return selected, refresh_clicked
