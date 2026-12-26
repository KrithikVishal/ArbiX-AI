"""ArbiX AI — Read-Only Streamlit Dashboard Entry Point (Milestone 8.1).

Run locally (localhost only):
    streamlit run app/dashboard/app.py --server.address 127.0.0.1
"""

from __future__ import annotations

import streamlit as st

from app.dashboard.components.header import render_header
from app.dashboard.components.status_badges import render_error_banner
from app.dashboard.config import load_dashboard_config
from app.dashboard.data_access import DashboardDataAccess
from app.dashboard.error_presenter import present_error
from app.dashboard.pages.overview import render_portfolio_overview
from app.dashboard.view_models import build_portfolio_overview_view_model
from app.logging_config import configure_logging


def main() -> None:
    """Render the read-only ArbiX AI Portfolio Overview dashboard."""
    st.set_page_config(page_title="ArbiX AI — Paper Trading Overview", layout="wide")
    logger = configure_logging()

    try:
        config = load_dashboard_config()
    except Exception as exc:  # noqa: BLE001 — render sanitized config error cleanly
        render_header(app_name="ArbiX AI", portfolio_ids=())
        render_error_banner(present_error(exc, logger=logger))
        return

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

            retrieved = data_access.get_portfolio_overview(selected_id)
            vm = build_portfolio_overview_view_model(retrieved)
            render_portfolio_overview(vm)
    except Exception as exc:  # noqa: BLE001 — render sanitized error cleanly
        render_error_banner(present_error(exc, logger=logger))


if __name__ == "__main__":
    main()
