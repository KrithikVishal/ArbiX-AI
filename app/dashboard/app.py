"""ArbiX AI — Read-Only Streamlit Dashboard Entry Point (Milestones 8.1–8.2).

Run locally (localhost only):
    streamlit run app/dashboard/app.py --server.address 127.0.0.1
"""

from __future__ import annotations

import streamlit as st

from app.dashboard.components.header import render_header
from app.dashboard.components.period_filter import render_period_filter
from app.dashboard.components.status_badges import render_error_banner
from app.dashboard.config import load_dashboard_config
from app.dashboard.data_access import DashboardDataAccess
from app.dashboard.error_presenter import present_error
from app.dashboard.execution_view_models import build_execution_analytics_view_model
from app.dashboard.pages.executions import render_execution_analytics_page
from app.dashboard.pages.overview import render_portfolio_overview
from app.dashboard.pages.profitability import render_profitability_page
from app.dashboard.profitability_view_models import build_profitability_view_model
from app.dashboard.view_models import build_portfolio_overview_view_model
from app.logging_config import configure_logging

_PAGE_OVERVIEW = "Portfolio Overview"
_PAGE_PROFITABILITY = "Profitability Analytics"
_PAGE_EXECUTIONS = "Execution Analytics"
_PAGES = (_PAGE_OVERVIEW, _PAGE_PROFITABILITY, _PAGE_EXECUTIONS)


def main() -> None:
    """Render the read-only ArbiX AI dashboard with sidebar navigation."""
    st.set_page_config(page_title="ArbiX AI — Paper Trading Analytics", layout="wide")
    logger = configure_logging()

    try:
        config = load_dashboard_config()
    except Exception as exc:  # noqa: BLE001 — render sanitized config error cleanly
        render_header(app_name="ArbiX AI", portfolio_ids=())
        render_error_banner(present_error(exc, logger=logger))
        return

    page = st.sidebar.radio("Navigation", options=_PAGES, key="selected_page")

    try:
        with DashboardDataAccess(config.db_path) as data_access:
            portfolio_ids = data_access.list_portfolio_ids()
            selected_id, refresh_clicked = render_header(
                app_name=config.app_name,
                portfolio_ids=portfolio_ids,
            )
            if refresh_clicked:
                st.rerun()

            if not selected_id:
                return

            if page == _PAGE_OVERVIEW:
                retrieved = data_access.get_portfolio_overview(selected_id)
                render_portfolio_overview(build_portfolio_overview_view_model(retrieved))
            elif page == _PAGE_PROFITABILITY:
                since, until = render_period_filter(key_prefix="profitability")
                retrieved_p = data_access.get_profitability_report(
                    selected_id,
                    since=since,
                    until=until,
                )
                render_profitability_page(build_profitability_view_model(retrieved_p))
            elif page == _PAGE_EXECUTIONS:
                since, until = render_period_filter(key_prefix="executions")
                retrieved_e = data_access.get_execution_performance(
                    selected_id,
                    since=since,
                    until=until,
                )
                render_execution_analytics_page(build_execution_analytics_view_model(retrieved_e))
    except Exception as exc:  # noqa: BLE001 — render sanitized error cleanly
        render_error_banner(present_error(exc, logger=logger))


if __name__ == "__main__":
    main()
