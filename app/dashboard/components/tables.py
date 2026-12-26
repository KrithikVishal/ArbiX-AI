"""Small reusable currency-map and key-value count table renderers (Milestone 8.2)."""

from __future__ import annotations

from typing import Sequence

import streamlit as st


def render_currency_entries_table(
    entries: Sequence[tuple[str, str]],
    *,
    value_label: str = "Amount",
    empty_message: str = "No records for the selected period.",
) -> None:
    """Render currency-isolated ``(currency, formatted_amount)`` rows."""
    if not entries:
        st.info(empty_message)
        return
    rows = [{"Currency": ccy, value_label: amt} for ccy, amt in entries]
    st.dataframe(rows, use_container_width=True, hide_index=True)


def render_count_entries_table(
    entries: Sequence[tuple[str, int]],
    *,
    key_label: str = "Category",
    value_label: str = "Count",
    empty_message: str = "No records available.",
) -> None:
    """Render ``(label, count)`` rows without mixing categories."""
    if not entries:
        st.info(empty_message)
        return
    rows = [{key_label: label, value_label: count} for label, count in entries]
    st.dataframe(rows, use_container_width=True, hide_index=True)
