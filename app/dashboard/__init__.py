"""Read-only Streamlit dashboard foundation and analytics pages (Milestones 8.1–8.2)."""

from app.dashboard.config import DashboardConfig, DashboardConfigError, load_dashboard_config
from app.dashboard.data_access import (
    DashboardDataAccess,
    ReadOnlyDatabaseConnection,
    RetrievedReport,
    check_sqlite_wal_ro_support,
)
from app.dashboard.error_presenter import PresentedError, present_error
from app.dashboard.execution_view_models import (
    DurationStatsVM,
    ExchangeExecPerfRowVM,
    ExecutionAnalyticsViewModel,
    ExecutionRatesVM,
    MultiLegQualityRowVM,
    OrderMetricRowVM,
    SideExecPerfRowVM,
    SymbolExecPerfRowVM,
    build_execution_analytics_view_model,
)
from app.dashboard.formatting import (
    format_amount,
    format_currency_map,
    format_decimal,
    format_percent,
    format_seconds,
)
from app.dashboard.periods import parse_utc_period, validate_utc_period
from app.dashboard.profitability_view_models import (
    ExchangeProfitabilityRowVM,
    ProfitabilityPositionRowVM,
    ProfitabilityViewModel,
    SideFeeRowVM,
    SymbolProfitabilityRowVM,
    UntrackedInventoryRowVM,
    build_profitability_view_model,
)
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
    "DurationStatsVM",
    "ExchangeBalancesViewModel",
    "ExchangeExecPerfRowVM",
    "ExchangeProfitabilityRowVM",
    "ExecutionAnalyticsViewModel",
    "ExecutionRatesVM",
    "MultiLegQualityRowVM",
    "OrderMetricRowVM",
    "PortfolioOverviewViewModel",
    "PositionRowViewModel",
    "PresentedError",
    "ProfitabilityPositionRowVM",
    "ProfitabilityViewModel",
    "ReadOnlyDatabaseConnection",
    "RetrievedReport",
    "SideExecPerfRowVM",
    "SideFeeRowVM",
    "SymbolExecPerfRowVM",
    "SymbolProfitabilityRowVM",
    "UntrackedInventoryRowVM",
    "build_execution_analytics_view_model",
    "build_portfolio_overview_view_model",
    "build_profitability_view_model",
    "check_sqlite_wal_ro_support",
    "format_amount",
    "format_currency_map",
    "format_decimal",
    "format_percent",
    "format_seconds",
    "load_dashboard_config",
    "parse_utc_period",
    "present_error",
    "validate_utc_period",
]
