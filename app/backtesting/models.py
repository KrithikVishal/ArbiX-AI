"""Immutable Pydantic v2 models for deterministic backtesting (Milestone 10.3)."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.historical.models import AvailabilityMode, FidelityTier
from app.replay.config import L2GapPolicy, ReplayLimits, SyncConfig
from app.replay.engine import ReplayRunResult
from app.risk.policy import RiskPolicy
from app.trading.config import PaperTradingConfig

StrategyKind = Literal["cross_exchange"]
DEFAULT_MAX_FEE_CONVERSION_RECORDS = 10_000


class FeeConversionRecord(BaseModel):
    """Auditable execution-time fee conversion provenance record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    execution_id: str
    fill_id: str
    exchange_id: str
    fee_currency: str
    fee_amount: Decimal
    conversion_pair: str | None = None
    conversion_price: Decimal
    fee_in_quote: Decimal
    source: Literal["quote_currency", "fill_execution_price", "venue_mark_price"]
    timestamp_utc: datetime


class BacktestConfig(BaseModel):
    """Configuration for a deterministic historical backtest over a verified dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: str
    dataset_manifest_sha256: str
    strategy_kind: StrategyKind = "cross_exchange"
    exchanges: tuple[str, ...]
    symbols: tuple[str, ...]
    start_utc: datetime | None = None
    end_utc: datetime | None = None
    initial_balances: dict[str, dict[str, Decimal]]
    trade_quote_amount: Decimal = Field(..., gt=Decimal("0"))
    min_profit_percent: Decimal = Field(default=Decimal("0.30"), ge=Decimal("0"))
    quote_currency: str = "USDT"
    availability_mode: AvailabilityMode = "arrival_time"
    fidelity_tier: FidelityTier = "orderbook_l2_snapshot"
    l2_gap_policy: L2GapPolicy = "fail_on_gap"
    sync: SyncConfig
    limits: ReplayLimits = Field(default_factory=ReplayLimits)
    risk_policy: RiskPolicy
    paper_config: PaperTradingConfig
    fixed_fee_rate: Decimal | None = Field(default=None, ge=Decimal("0"))
    fixed_adverse_slippage_percent: Decimal | None = Field(default=None, ge=Decimal("0"))
    max_fee_conversion_records: int = Field(default=DEFAULT_MAX_FEE_CONVERSION_RECORDS, ge=0)

    @model_validator(mode="after")
    def validate_window(self) -> "BacktestConfig":
        if (
            self.start_utc is not None
            and self.end_utc is not None
            and self.end_utc <= self.start_utc
        ):
            raise ValueError("end_utc must be strictly after start_utc.")
        if self.strategy_kind == "cross_exchange" and len(self.exchanges) < 2:
            raise ValueError("cross_exchange backtest requires at least two exchanges.")
        if not self.symbols:
            raise ValueError("At least one trading symbol is required.")
        return self


class EquityPoint(BaseModel):
    """Single mark-to-market point on a backtest's equity and drawdown curve."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    timestamp_utc: datetime
    equity: Decimal
    drawdown: Decimal
    drawdown_percent: Decimal
    realized_pnl: Decimal
    unrealized_pnl: Decimal = Decimal("0")
    open_exposure: Decimal = Decimal("0")


class BacktestMetrics(BaseModel):
    """Exact-Decimal backtest performance metrics separating gross vs. net P&L.

    Accounting identity:
        - ``net_pnl == final_equity - initial_equity`` (mark-to-market total)
        - ``gross_pnl == net_pnl + total_fees``
        - ``net_pnl == gross_pnl - total_fees``
        - ``unrealized_pnl == net_pnl - realized_pnl``

    Metrics that lack sufficient data (e.g., ``annualized_return_percent`` on short
    runs, ``win_rate`` with zero trades, ``profit_factor`` with zero losing trades,
    ``sharpe_ratio`` with < 2 returns or zero volatility) are explicitly ``None``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    currency: str
    initial_equity: Decimal
    final_equity: Decimal
    gross_pnl: Decimal
    total_fees: Decimal
    net_pnl: Decimal
    realized_pnl: Decimal = Decimal("0")
    unrealized_pnl: Decimal = Decimal("0")
    net_return_percent: Decimal
    annualized_return_percent: Decimal | None = None
    max_drawdown: Decimal
    max_drawdown_percent: Decimal
    trade_count: int = Field(..., ge=0)
    winning_trades: int = Field(..., ge=0)
    losing_trades: int = Field(..., ge=0)
    win_rate: Decimal | None = None
    profit_factor: Decimal | None = None
    sharpe_ratio: Decimal | None = None
    rejected_opportunities: int = Field(..., ge=0)
    sufficient_sample: bool = False
    sample_note: str = ""


class BacktestResult(BaseModel):
    """Complete immutable output of a deterministic backtest run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    config: BacktestConfig
    replay_result: ReplayRunResult
    metrics: BacktestMetrics
    equity_curve: tuple[EquityPoint, ...]
    executions_count: int = Field(..., ge=0)
    financial_output_digest: str
    fee_conversion_records: tuple[FeeConversionRecord, ...] = ()
    fee_conversion_record_count: int = Field(default=0, ge=0)
    fee_conversion_records_truncated: bool = False


__all__ = [
    "DEFAULT_MAX_FEE_CONVERSION_RECORDS",
    "BacktestConfig",
    "BacktestMetrics",
    "BacktestResult",
    "EquityPoint",
    "FeeConversionRecord",
    "StrategyKind",
]
