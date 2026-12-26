"""Immutable Pydantic v2 models for chronological and walk-forward validation (Milestone 10.3)."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.backtesting.models import BacktestMetrics

WalkForwardMode = Literal["rolling", "anchored"]


class TimeWindow(BaseModel):
    """Half-open UTC time window ``[start_utc, end_utc]``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    start_utc: datetime
    end_utc: datetime

    @model_validator(mode="after")
    def validate_bounds(self) -> "TimeWindow":
        if self.start_utc.tzinfo is None or self.end_utc.tzinfo is None:
            raise ValueError("TimeWindow timestamps must be timezone-aware UTC datetimes.")
        if self.end_utc <= self.start_utc:
            raise ValueError("TimeWindow end_utc must be strictly after start_utc.")
        return self


class SplitConfig(BaseModel):
    """Chronological train / validation / test split fractions with optional purge gap."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    train_fraction: Decimal = Field(..., gt=Decimal("0"), lt=Decimal("1"))
    validation_fraction: Decimal = Field(..., gt=Decimal("0"), lt=Decimal("1"))
    test_fraction: Decimal = Field(..., gt=Decimal("0"), lt=Decimal("1"))
    purge_gap_seconds: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_sum(self) -> "SplitConfig":
        total = self.train_fraction + self.validation_fraction + self.test_fraction
        if total != Decimal("1"):
            raise ValueError(
                f"Split fractions must sum exactly to 1, got {total}."
            )
        return self


class WalkForwardConfig(BaseModel):
    """Configuration for rolling or anchored walk-forward validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: WalkForwardMode = "rolling"
    train_window_seconds: int = Field(..., ge=1)
    test_window_seconds: int = Field(..., ge=1)
    step_seconds: int = Field(..., ge=1)
    purge_gap_seconds: int = Field(default=0, ge=0)


class WalkForwardWindow(BaseModel):
    """One chronologically isolated train/test pair separated by ``purge_gap_seconds``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int = Field(..., ge=0)
    train: TimeWindow
    test: TimeWindow
    purge_gap_seconds: int = Field(..., ge=0)

    @model_validator(mode="after")
    def validate_no_leakage(self) -> "WalkForwardWindow":
        gap = (self.test.start_utc - self.train.end_utc).total_seconds()
        if gap < self.purge_gap_seconds:
            raise ValueError(
                f"DATA_LEAKAGE_DETECTED: test window starts only {gap}s after train end "
                f"(required purge gap: {self.purge_gap_seconds}s)."
            )
        return self


class WindowEvaluation(BaseModel):
    """Per-window in-sample selection and isolated out-of-sample evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    window: WalkForwardWindow
    selected_params: dict[str, Any]
    in_sample_metrics: BacktestMetrics
    out_of_sample_metrics: BacktestMetrics
    return_degradation_percent: Decimal | None = None


class ValidationReport(BaseModel):
    """Aggregate walk-forward validation report with explicit sample-size safeguards."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: WalkForwardMode
    windows: tuple[WindowEvaluation, ...]
    aggregate_oos_net_pnl: Decimal
    aggregate_oos_trades: int = Field(..., ge=0)
    mean_oos_return_percent: Decimal | None = None
    mean_return_degradation_percent: Decimal | None = None
    test_period_isolated: bool = True
    sufficient_sample: bool = False
    limitations: tuple[str, ...] = ()


__all__ = [
    "SplitConfig",
    "TimeWindow",
    "ValidationReport",
    "WalkForwardConfig",
    "WalkForwardMode",
    "WalkForwardWindow",
    "WindowEvaluation",
]
