"""Read-only Streamlit dashboard foundation for ArbiX AI (Milestone 8.1)."""

from app.dashboard.config import DashboardConfig, DashboardConfigError, load_dashboard_config
from app.dashboard.data_access import (
    DashboardDataAccess,
    ReadOnlyDatabaseConnection,
    RetrievedReport,
    check_sqlite_wal_ro_support,
)
from app.dashboard.error_presenter import PresentedError, present_error
from app.dashboard.formatting import format_amount, format_decimal
from app.dashboard.view_models import (
    BalanceRowViewModel,
    ExchangeBalancesViewModel,
    PortfolioOverviewViewModel,
    PositionRowViewModel,
    build_portfolio_overview_view_model,
)

__all__ = [
    "BalanceRowViewModel",
    "DashboardConfig",
    "DashboardConfigError",
    "DashboardDataAccess",
    "ExchangeBalancesViewModel",
    "PortfolioOverviewViewModel",
    "PositionRowViewModel",
    "PresentedError",
    "ReadOnlyDatabaseConnection",
    "RetrievedReport",
    "build_portfolio_overview_view_model",
    "check_sqlite_wal_ro_support",
    "format_amount",
    "format_decimal",
    "load_dashboard_config",
    "present_error",
]
