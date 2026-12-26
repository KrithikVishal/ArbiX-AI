"""Deterministic backtesting engine built on ReplayEngine (Milestone 10.3)."""

from app.backtesting.engine import BacktestEngine
from app.backtesting.metrics import compute_backtest_metrics
from app.backtesting.models import (
    DEFAULT_MAX_FEE_CONVERSION_RECORDS,
    BacktestConfig,
    BacktestMetrics,
    BacktestResult,
    EquityPoint,
    FeeConversionRecord,
    StrategyKind,
)

__all__ = [
    "DEFAULT_MAX_FEE_CONVERSION_RECORDS",
    "BacktestConfig",
    "BacktestEngine",
    "BacktestMetrics",
    "BacktestResult",
    "EquityPoint",
    "FeeConversionRecord",
    "StrategyKind",
    "compute_backtest_metrics",
]
