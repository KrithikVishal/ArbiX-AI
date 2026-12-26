"""Profitability Analytics page (Milestone 8.2 — strictly read-only)."""

from __future__ import annotations

import streamlit as st

from app.dashboard.components.status_badges import render_limitations_panel
from app.dashboard.components.tables import render_currency_entries_table
from app.dashboard.profitability_view_models import ProfitabilityViewModel


def render_profitability_page(vm: ProfitabilityViewModel) -> None:
    """Render the Profitability Analytics page from an immutable view model."""
    st.header(f"Profitability Analytics — {vm.portfolio_id}")
    st.caption(
        f"Schema v{vm.schema_version} · Retrieved at (UTC): {vm.retrieved_at_utc.isoformat()} "
        "(retrieval time, not an exact database snapshot commit timestamp)"
    )

    if vm.period_start_utc is not None or vm.period_end_utc is not None:
        p_start = vm.period_start_utc.isoformat() if vm.period_start_utc else "Beginning"
        p_end = vm.period_end_utc.isoformat() if vm.period_end_utc else "Latest"
        st.info(f"**Active Period (UTC):** {p_start} → {p_end}. {vm.period_disclosure_text}")
    else:
        st.caption(vm.period_disclosure_text)

    st.subheader("Realized P&L by Currency")
    st.caption(
        "Fee-inclusive average-cost realized P&L in each currency. "
        "Do NOT sum different currencies or subtract fees again."
    )
    if not vm.realized_pnl_entries:
        st.info("No realized P&L records found for this portfolio.")
    else:
        cols = st.columns(len(vm.realized_pnl_entries))
        for col, (ccy, amount_text) in zip(cols, vm.realized_pnl_entries):
            col.metric(f"{ccy} Realized P&L", amount_text)

    st.info(f"**Unrealized P&L:** {vm.unrealized_pnl_note}")

    counts = st.columns(5)
    counts[0].metric("Positive P&L Positions", str(vm.positive_pnl_position_count))
    counts[1].metric("Negative P&L Positions", str(vm.negative_pnl_position_count))
    counts[2].metric("Zero P&L Positions", str(vm.zero_pnl_position_count))
    counts[3].metric("Tracked Inventory", str(vm.tracked_inventory_position_count))
    counts[4].metric("Untracked-Only", str(vm.untracked_only_position_count))

    st.divider()
    st.subheader("Trading Fees by Currency (Informational — Already Included in Realized P&L)")
    fee_cols = st.columns(3)
    with fee_cols[0]:
        st.markdown("**Total Fees**")
        render_currency_entries_table(vm.fees_entries, value_label="Total Fees", empty_message="No fees.")
    with fee_cols[1]:
        st.markdown("**Buy-Side Fees**")
        render_currency_entries_table(vm.buy_fees_entries, value_label="Buy Fees", empty_message="No buy fees.")
    with fee_cols[2]:
        st.markdown("**Sell-Side Fees**")
        render_currency_entries_table(vm.sell_fees_entries, value_label="Sell Fees", empty_message="No sell fees.")

    st.divider()
    st.subheader("Position Profitability")
    if not vm.positions:
        st.info("No persisted positions found for this portfolio.")
    else:
        st.dataframe(
            [
                {
                    "Exchange": p.exchange_id,
                    "Symbol": p.symbol,
                    "Quantity": p.quantity_text,
                    "Gross Acquired": p.gross_quantity_acquired_text,
                    "Avg Entry Price": p.average_entry_price_text,
                    "Cost Basis": p.cost_basis_text,
                    "Realized P&L": p.realized_pnl_text,
                    "Unrealized P&L": "Unavailable",
                    "Buy Fees (Base)": p.total_buy_fees_base_text,
                    "Buy Fees (Quote Equiv)": p.total_buy_fees_quote_equiv_text,
                    "Untracked Sold": p.untracked_sold_quantity_text,
                    "Updated (UTC)": p.updated_at_utc.isoformat(),
                }
                for p in vm.positions
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.subheader("Exchange-Level Profitability Breakdown")
    if not vm.by_exchange:
        st.info("No exchange profitability data available.")
    else:
        for ex in vm.by_exchange:
            with st.expander(f"{ex.exchange_id.upper()} (positions={ex.position_count}, fills={ex.fill_count})"):
                ec = st.columns(3)
                with ec[0]:
                    st.markdown("**Realized P&L**")
                    render_currency_entries_table(ex.realized_pnl_entries, value_label="P&L", empty_message="None")
                with ec[1]:
                    st.markdown("**Buy Fees**")
                    render_currency_entries_table(ex.buy_fees_entries, value_label="Buy Fees", empty_message="None")
                with ec[2]:
                    st.markdown("**Sell Fees**")
                    render_currency_entries_table(ex.sell_fees_entries, value_label="Sell Fees", empty_message="None")

    st.subheader("Symbol-Level Profitability Breakdown")
    if not vm.by_symbol:
        st.info("No symbol profitability data available.")
    else:
        for sym in vm.by_symbol:
            with st.expander(f"{sym.symbol} (exchanges={', '.join(sym.exchanges)}, positions={sym.position_count}, fills={sym.fill_count})"):
                sc = st.columns(3)
                with sc[0]:
                    st.markdown("**Realized P&L**")
                    render_currency_entries_table(sym.realized_pnl_entries, value_label="P&L", empty_message="None")
                with sc[1]:
                    st.markdown("**Buy Fees**")
                    render_currency_entries_table(sym.buy_fees_entries, value_label="Buy Fees", empty_message="None")
                with sc[2]:
                    st.markdown("**Sell Fees**")
                    render_currency_entries_table(sym.sell_fees_entries, value_label="Sell Fees", empty_message="None")

    st.subheader("Side Fee Breakdown (Buy vs. Sell)")
    if not vm.by_side_fees:
        st.info("No side fee data available.")
    else:
        for sf in vm.by_side_fees:
            st.markdown(f"**{sf.side.upper()}** (fills={sf.fill_count})")
            render_currency_entries_table(sf.fees_entries, value_label="Fees", empty_message="None")

    st.divider()
    st.subheader("Untracked Inventory")
    st.caption("Sold quantities exceeding tracked spot inventory are excluded from average-cost realized P&L.")
    if not vm.untracked_inventory:
        st.info("No untracked inventory sales recorded.")
    else:
        st.dataframe(
            [
                {
                    "Exchange": u.exchange_id,
                    "Symbol": u.symbol,
                    "Untracked Sold": u.untracked_sold_quantity_text,
                    "Remaining Tracked": u.remaining_tracked_quantity_text,
                    "Has Tracked Inventory": "Yes" if u.has_tracked_inventory else "No",
                    "Updated (UTC)": u.updated_at_utc.isoformat(),
                }
                for u in vm.untracked_inventory
            ],
            use_container_width=True,
            hide_index=True,
        )

    if vm.accounting_conventions:
        with st.expander("Accounting Conventions", expanded=False):
            for conv in vm.accounting_conventions:
                st.markdown(f"- {conv}")
    render_limitations_panel(vm.data_limitations)
