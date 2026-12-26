"""Execution Analytics page (Milestone 8.2 — strictly read-only)."""

from __future__ import annotations

import streamlit as st

from app.dashboard.components.tables import render_count_entries_table
from app.dashboard.execution_view_models import ExecutionAnalyticsViewModel


def render_execution_analytics_page(vm: ExecutionAnalyticsViewModel) -> None:
    """Render the Execution Analytics page from an immutable view model."""
    st.header(f"Execution Analytics — {vm.portfolio_id}")
    st.caption(
        f"Retrieved at (UTC): {vm.retrieved_at_utc.isoformat()} "
        "(retrieval time, not an exact database snapshot commit timestamp)"
    )

    if vm.period_start_utc is not None or vm.period_end_utc is not None:
        p_start = vm.period_start_utc.isoformat() if vm.period_start_utc else "Beginning"
        p_end = vm.period_end_utc.isoformat() if vm.period_end_utc else "Latest"
        st.info(f"**Active Period (UTC, started_at):** {p_start} → {p_end}. {vm.period_disclosure_text}")
    else:
        st.caption(vm.period_disclosure_text)

    r = vm.rates
    st.subheader("Execution Counts & Lifecycle Rates")
    c1 = st.columns(4)
    c1[0].metric("Total Executions", str(r.total_executions))
    c1[1].metric("Terminal Executions", str(r.terminal_executions))
    c1[2].metric("Pending", str(r.pending_executions))
    c1[3].metric("Residual Exposure", str(r.executions_with_residual_exposure))

    c2 = st.columns(6)
    c2[0].metric("Completion Rate", r.completion_rate_text, help="completed / total_executions")
    c2[1].metric("Partial Rate", r.partial_execution_rate_text, help="partially_executed / total_executions")
    c2[2].metric("Failure Rate", r.failure_rate_text, help="failed / total_executions")
    c2[3].metric("Cancellation Rate", r.cancellation_rate_text, help="cancelled / total_executions")
    c2[4].metric("Residual Exposure Rate", r.residual_exposure_rate_text, help="residual_exposure / total_executions")
    c2[5].metric("Terminal Completion Rate", r.terminal_completion_rate_text, help="completed / terminal_executions")

    st.divider()
    st.subheader("Execution Duration Statistics")
    ds = vm.durations
    st.caption(
        f"Observations: {ds.observation_count} · Excluded (missing/invalid): {ds.excluded_count} "
        "(missing durations are never treated as zero; P90/P95 require >= 2 observations)"
    )
    dc = st.columns(6)
    dc[0].metric("Min", ds.min_text)
    dc[1].metric("Median", ds.median_text)
    dc[2].metric("Average", ds.average_text)
    dc[3].metric("P90", ds.p90_text)
    dc[4].metric("P95", ds.p95_text)
    dc[5].metric("Max", ds.max_text)

    st.divider()
    st.subheader("Order Fill Performance & Distribution")
    oc = st.columns(6)
    oc[0].metric("Total Orders", str(vm.total_orders))
    oc[1].metric("Total Fills", str(vm.total_fills))
    oc[2].metric("Fully Filled", str(vm.fully_filled_orders))
    oc[3].metric("Partially Filled", str(vm.partially_filled_orders))
    oc[4].metric("Unfilled", str(vm.unfilled_orders))
    oc[5].metric(vm.average_fill_ratio_label, vm.average_fill_ratio_text)

    render_count_entries_table(vm.fill_ratio_buckets, key_label="Fill Ratio Bucket", value_label="Orders")

    st.divider()
    st.subheader("Status vs. Outcome Breakdown")
    sc = st.columns(2)
    with sc[0]:
        st.markdown("**By Status**")
        render_count_entries_table(vm.by_status, key_label="Status", value_label="Executions")
    with sc[1]:
        st.markdown("**By Outcome**")
        render_count_entries_table(vm.by_outcome, key_label="Outcome", value_label="Executions")

    st.divider()
    st.subheader("Multi-Leg Execution Quality")
    if not vm.multi_leg_quality:
        st.info("No executions available for multi-leg quality evaluation.")
    else:
        st.dataframe(
            [
                {
                    "Execution ID": m.execution_id,
                    "Opportunity ID": m.opportunity_id,
                    "Status": m.status,
                    "Outcome": m.outcome,
                    "Legs": m.leg_count_text,
                    "Filled": m.filled_leg_count_text,
                    "Partial": m.partially_filled_leg_count_text,
                    "Unfilled": m.unfilled_leg_count_text,
                    "All Filled": m.all_legs_filled_text,
                    "Mixed Fills": m.has_mixed_leg_fills_text,
                    "Least-Filled Leg": m.least_filled_leg_text,
                }
                for m in vm.multi_leg_quality
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.subheader("Exchange-Level Performance (No Cross-Symbol Quantities)")
    if not vm.by_exchange:
        st.info("No exchange execution data available.")
    else:
        st.dataframe(
            [
                {
                    "Exchange": e.exchange_id,
                    "Orders": e.order_count,
                    "Fills": e.fill_count,
                    "Fully Filled": e.fully_filled_orders,
                    "Partially Filled": e.partially_filled_orders,
                    "Unfilled": e.unfilled_orders,
                    vm.average_fill_ratio_label: e.average_fill_ratio_text,
                }
                for e in vm.by_exchange
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Symbol-Level Performance (Single-Symbol Base Quantities)")
    if not vm.by_symbol:
        st.info("No symbol execution data available.")
    else:
        st.dataframe(
            [
                {
                    "Symbol": s.symbol,
                    "Orders": s.order_count,
                    "Fills": s.fill_count,
                    "Fully Filled": s.fully_filled_orders,
                    "Partially Filled": s.partially_filled_orders,
                    "Unfilled": s.unfilled_orders,
                    "Requested Qty": s.requested_quantity_text,
                    "Filled Qty": s.filled_quantity_text,
                    "Unfilled Qty": s.unfilled_quantity_text,
                    vm.average_fill_ratio_label: s.average_fill_ratio_text,
                }
                for s in vm.by_symbol
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Side-Level Performance (No Cross-Symbol Quantities)")
    if not vm.by_side:
        st.info("No side execution data available.")
    else:
        st.dataframe(
            [
                {
                    "Side": sd.side,
                    "Orders": sd.order_count,
                    "Fills": sd.fill_count,
                    "Fully Filled": sd.fully_filled_orders,
                    "Partially Filled": sd.partially_filled_orders,
                    "Unfilled": sd.unfilled_orders,
                    vm.average_fill_ratio_label: sd.average_fill_ratio_text,
                }
                for sd in vm.by_side
            ],
            use_container_width=True,
            hide_index=True,
        )

    if vm.order_metrics:
        with st.expander("Order-Level Metrics", expanded=False):
            st.dataframe(
                [
                    {
                        "Order ID": om.order_id,
                        "Execution ID": om.execution_id,
                        "Exchange": om.exchange_id,
                        "Symbol": om.symbol,
                        "Side": om.side,
                        "Status": om.status,
                        "Requested Qty": om.requested_quantity_text,
                        "Filled Qty": om.filled_quantity_text,
                        "Unfilled Qty": om.unfilled_quantity_text,
                        "Fill Ratio": om.fill_ratio_text,
                    }
                    for om in vm.order_metrics
                ],
                use_container_width=True,
                hide_index=True,
            )
