"""Portfolio Overview page (Milestone 8.1 — strictly read-only)."""

from __future__ import annotations

import streamlit as st

from app.dashboard.components.kpi_cards import render_exchange_balance_cards
from app.dashboard.components.status_badges import render_limitations_panel
from app.dashboard.view_models import PortfolioOverviewViewModel


def render_portfolio_overview(vm: PortfolioOverviewViewModel) -> None:
    """Render the Portfolio Overview page from an immutable view model."""
    st.header(f"Portfolio Overview — {vm.portfolio_id}")
    st.caption(
        f"Schema v{vm.schema_version} · Retrieved at (UTC): {vm.retrieved_at_utc.isoformat()} "
        "(retrieval time, not an exact database snapshot commit timestamp)"
    )

    counts = st.columns(4)
    counts[0].metric("Executions", str(vm.total_executions))
    counts[1].metric("Orders", str(vm.total_orders))
    counts[2].metric("Fills", str(vm.total_fills))
    counts[3].metric("Ledger Entries", str(vm.ledger_entry_count))

    st.divider()
    st.subheader("Balances (Isolated by Exchange & Currency)")
    if not vm.exchanges:
        st.info("No persisted balance records found for this portfolio.")
    else:
        for exchange_vm in vm.exchanges:
            render_exchange_balance_cards(exchange_vm)

    st.divider()
    st.subheader("Current Positions")
    st.info(f"**Unrealized P&L:** {vm.unrealized_pnl_status_text}")
    if not vm.positions:
        st.info("No persisted spot positions found for this portfolio.")
    else:
        rows = [
            {
                "Exchange": p.exchange_id,
                "Symbol": p.symbol,
                "Quantity": p.quantity_text,
                "Avg Entry Price": p.average_entry_price_text,
                "Cost Basis": p.cost_basis_text,
                "Realized P&L": p.realized_pnl_text,
                "Unrealized P&L": "Unavailable",
                "Untracked Sold": p.untracked_sold_quantity_text,
                "Updated (UTC)": p.updated_at_utc.isoformat(),
            }
            for p in vm.positions
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)

    render_limitations_panel(vm.data_limitations)
