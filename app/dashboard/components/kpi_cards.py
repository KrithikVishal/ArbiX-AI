"""Per-exchange, per-currency KPI balance cards (never combines currencies)."""

from __future__ import annotations

import streamlit as st

from app.dashboard.view_models import ExchangeBalancesViewModel


def render_exchange_balance_cards(exchange_vm: ExchangeBalancesViewModel) -> None:
    """Render isolated balance cards for one exchange and each currency inside it."""
    st.subheader(f"Exchange: {exchange_vm.exchange_id.upper()}")
    if not exchange_vm.balances:
        st.info("No persisted balances recorded for this exchange.")
        return

    for row in exchange_vm.balances:
        cols = st.columns(3)
        cols[0].metric(f"{row.currency} Total", row.total_text)
        cols[1].metric(f"{row.currency} Available", row.available_text)
        cols[2].metric(f"{row.currency} Reserved", row.reserved_text)
