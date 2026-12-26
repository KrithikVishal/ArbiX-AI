"""Immutable Pydantic v2 models for Milestone 10.5 Research Analytics (10.5a).

Contract: docs/milestone-10.5-research-analytics-architecture.md (commit 4524853).

Guarantees:
- Strict frozen models with ``extra="forbid"``.
- Exact finite ``Decimal`` for all monetary, return, and ratio values (rejects
  ``bool``, binary ``float``, ``NaN``, and ``Infinity``).
- Timezone-aware UTC timestamps only (naive datetimes rejected).
- Explicit ``MetricStatus`` distinguishing ``available``, ``unavailable``, and
  ``insufficient_sample`` (never conflating missing/undefined data with zero).
- Clean separation between ``CanonicalResearchPayload`` (hashed by ``report_sha256``)
  and ``OperationalProvenance`` (excluded from ``report_sha256``).
"""

from __future__ import annotations

import hashlib
import json
import platform as _platform
import re
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Any, Literal

import pydantic
from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator, model_validator

from app.data.models import _normalize_utc_timestamp

MetricStatus = Literal["available", "unavailable", "insufficient_sample"]
SamplingBasis = Literal[
    "per_completed_trade",
    "regular_time_series",
    "irregular_event_series",
]
WalkForwardMode = Literal["rolling", "anchored"]

DEFAULT_MIN_SAMPLE_TRADES = 30
DEFAULT_MIN_RATIO_OBSERVATIONS = 30
DEFAULT_MAX_DETAIL_RECORDS = 10_000

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_KEY_TYPES = (str, int, bool, bytes)


def to_exact_decimal(value: object, field_name: str) -> Decimal:
    """Parse a finite Decimal strictly, rejecting bool, binary float, NaN, and Infinity."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite Decimal, int, or str, not bool.")
    if isinstance(value, float):
        raise ValueError(
            f"{field_name} must not be a binary float; pass Decimal or exact string."
        )
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, str)):
        try:
            dec = Decimal(str(value).strip())
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"{field_name} is not a valid Decimal: {value!r}.") from exc
    else:
        raise ValueError(
            f"{field_name} must be Decimal, int, or str; got {type(value).__name__}."
        )
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite (NaN/Infinity rejected).")
    return dec


def _normalize_required_utc(value: object) -> datetime:
    if isinstance(value, (bool, int, float)):
        raise ValueError("Timestamps must be timezone-aware UTC datetime or ISO-8601 string.")
    return _normalize_utc_timestamp(value)


def _normalize_optional_utc(value: object) -> datetime | None:
    if value is None:
        return None
    return _normalize_required_utc(value)


def _canonical_decimal_str(value: Decimal) -> str:
    """Format a finite Decimal canonically without using Decimal.normalize() or context precision.

    Guarantees:
    - Preserves every significant digit regardless of active Decimal context.
    - Numerically equivalent values (e.g. ``1.0`` and ``1.00``) produce identical strings.
    - Negative zero (e.g. ``-0.00``) canonicalizes to ``"0"``.
    - Never emits scientific/exponent notation.
    - Never converts through binary float.
    """
    if not value.is_finite():
        raise ValueError("Non-finite Decimal cannot be canonicalized.")
    sign, digits, exponent = value.as_tuple()
    if not isinstance(exponent, int):
        raise ValueError("Non-finite Decimal cannot be canonicalized.")
    if not digits or all(d == 0 for d in digits):
        return "0"
    digits_str = "".join(str(d) for d in digits).lstrip("0")
    if exponent >= 0:
        int_part = digits_str + ("0" * exponent)
        frac_part = ""
    else:
        scale = -exponent
        if len(digits_str) <= scale:
            int_part = "0"
            frac_part = ("0" * (scale - len(digits_str))) + digits_str
        else:
            int_part = digits_str[:-scale]
            frac_part = digits_str[-scale:]
        frac_part = frac_part.rstrip("0")
    prefix = "-" if sign else ""
    return f"{prefix}{int_part}.{frac_part}" if frac_part else f"{prefix}{int_part}"


def _freeze_canonical_value(value: object) -> object:
    """Recursively convert nested containers into deeply immutable representations."""
    if value is None or isinstance(value, (str, bytes, int, bool, datetime)):
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Canonical payload Decimal values must be finite.")
        return value
    if isinstance(value, float):
        raise TypeError("Canonical payload must not contain binary float values; use Decimal.")
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, BaseModel):
        if not value.model_config.get("frozen", False):
            raise TypeError(
                f"Embedded BaseModel '{type(value).__name__}' in canonical payload must be frozen."
            )
        return _freeze_canonical_value(value.model_dump(mode="python"))
    if isinstance(value, Mapping):
        frozen_items: dict[object, object] = {}
        for k, v in value.items():
            if not isinstance(k, _ALLOWED_KEY_TYPES):
                raise TypeError(
                    f"Unsupported mapping key type in canonical payload: {type(k).__name__}."
                )
            frozen_items[k] = _freeze_canonical_value(v)
        return MappingProxyType(frozen_items)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_canonical_value(item) for item in value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_canonical_value(item) for item in value)
    if isinstance(value, Sequence):
        return tuple(_freeze_canonical_value(item) for item in value)
    raise TypeError(
        f"Unsupported value type in canonical payload: {type(value).__name__}."
    )


def _unfreeze_for_json(value: object) -> object:
    """Convert frozen payload containers into plain JSON-serializable Python types."""
    if isinstance(value, BaseModel):
        return _unfreeze_for_json(value.model_dump(mode="python"))
    if isinstance(value, Decimal):
        return _canonical_decimal_str(value)
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, Mapping):
        return {
            str(k): _unfreeze_for_json(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (set, frozenset)):
        return sorted((_unfreeze_for_json(item) for item in value), key=str)
    if isinstance(value, (list, tuple)):
        return [_unfreeze_for_json(item) for item in value]
    return value


def _canonicalize_for_digest(value: object) -> object:
    if isinstance(value, BaseModel):
        return _canonicalize_for_digest(value.model_dump(mode="python"))
    if isinstance(value, Decimal):
        return _canonical_decimal_str(value)
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, Mapping):
        return {
            str(k): _canonicalize_for_digest(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (set, frozenset)):
        return sorted((_canonicalize_for_digest(item) for item in value), key=str)
    if isinstance(value, (list, tuple)):
        return [_canonicalize_for_digest(item) for item in value]
    return value


def canonical_payload_sha256(payload: object) -> str:
    """Compute canonical exact-Decimal SHA-256 over a deterministic payload."""
    encoded = json.dumps(
        _canonicalize_for_digest(payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class AnnotatedMetric(BaseModel):
    """Exact-Decimal metric paired with explicit availability status and provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    value: Decimal | None = None
    status: MetricStatus
    unit: str = Field(..., min_length=1, max_length=64)
    formula_id: str = Field(..., min_length=1, max_length=128)
    source_refs: tuple[str, ...] = ()
    warning: str | None = None

    @field_validator("value", mode="before")
    @classmethod
    def val_opt_decimal(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        return to_exact_decimal(value, "value")

    @model_validator(mode="after")
    def validate_status_value_consistency(self) -> "AnnotatedMetric":
        if self.status == "unavailable" and self.value is not None:
            raise ValueError("AnnotatedMetric with status='unavailable' must have value=None.")
        if self.status in ("available", "insufficient_sample") and self.value is None:
            raise ValueError(
                f"AnnotatedMetric with status='{self.status}' must provide a finite Decimal value."
            )
        return self


class SamplingAssumptions(BaseModel):
    """Explicit sampling basis, periodicity, and rate units for risk-adjusted ratios."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    basis: SamplingBasis
    period_seconds: int | None = Field(default=None, ge=1)
    annualization_factor: Decimal | None = None
    risk_free_rate_per_period: Decimal = Decimal("0")
    mar_per_period: Decimal = Decimal("0")
    observation_count: int = Field(..., ge=0)
    missing_interval_count: int = Field(default=0, ge=0)

    @field_validator(
        "annualization_factor",
        "risk_free_rate_per_period",
        "mar_per_period",
        mode="before",
    )
    @classmethod
    def val_decimals(cls, value: object, info: object) -> Decimal | None:
        if value is None:
            return None
        return to_exact_decimal(value, getattr(info, "field_name", "value"))

    @model_validator(mode="after")
    def validate_sampling_contract(self) -> "SamplingAssumptions":
        if self.annualization_factor is not None and self.annualization_factor <= Decimal("0"):
            raise ValueError("annualization_factor must be strictly positive when provided.")
        if self.basis == "regular_time_series" and self.period_seconds is None:
            raise ValueError(
                "regular_time_series SamplingAssumptions requires period_seconds."
            )
        if self.basis != "regular_time_series" and self.annualization_factor is not None:
            raise ValueError(
                f"annualization_factor is forbidden for non-regular basis='{self.basis}'."
            )
        return self


class TradeOutcome(BaseModel):
    """Caller-supplied validated completed round-trip trade outcome.

    Required for completed-trade win rate, loss rate, average win/loss, payoff
    ratio, trade expectancy, and profit factor. Never fabricated from
    per-fill ``realized_pnl_adjustment`` entries.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    trade_id: str = Field(..., min_length=1, max_length=128)
    symbol: str = Field(..., min_length=3, max_length=64)
    quote_currency: str = Field(..., min_length=1, max_length=16)
    net_pnl: Decimal
    capital_base: Decimal | None = None
    opened_at_utc: datetime | None = None
    closed_at_utc: datetime | None = None
    attribution_method: str = Field(..., min_length=1, max_length=128)

    @field_validator("quote_currency", "symbol")
    @classmethod
    def norm_upper(cls, value: str) -> str:
        return value.upper()

    @field_validator("net_pnl", "capital_base", mode="before")
    @classmethod
    def val_dec(cls, value: object, info: object) -> Decimal | None:
        if value is None:
            return None
        return to_exact_decimal(value, getattr(info, "field_name", "value"))

    @field_validator("opened_at_utc", "closed_at_utc", mode="before")
    @classmethod
    def val_ts(cls, value: object) -> datetime | None:
        return _normalize_optional_utc(value)

    @model_validator(mode="after")
    def validate_bounds(self) -> "TradeOutcome":
        if self.capital_base is not None and self.capital_base <= Decimal("0"):
            raise ValueError("capital_base must be strictly positive when provided.")
        if (
            self.opened_at_utc is not None
            and self.closed_at_utc is not None
            and self.closed_at_utc < self.opened_at_utc
        ):
            raise ValueError("closed_at_utc cannot precede opened_at_utc.")
        return self


class DrawdownSummary(BaseModel):
    """Mark-to-market drawdown magnitude and duration summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_drawdown: AnnotatedMetric
    max_drawdown_percent: AnnotatedMetric
    max_drawdown_duration_seconds: AnnotatedMetric
    is_unrecovered: bool = False
    peak_timestamp_utc: datetime | None = None
    trough_timestamp_utc: datetime | None = None
    recovery_timestamp_utc: datetime | None = None

    @field_validator("peak_timestamp_utc", "trough_timestamp_utc", "recovery_timestamp_utc", mode="before")
    @classmethod
    def val_opt_ts(cls, value: object) -> datetime | None:
        return _normalize_optional_utc(value)


class CompletedTradeStatistics(BaseModel):
    """Statistics derived strictly from caller-supplied completed round-trip trades."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trade_count: int = Field(..., ge=0)
    winning_trades: int = Field(..., ge=0)
    losing_trades: int = Field(..., ge=0)
    flat_trades: int = Field(..., ge=0)
    win_rate: AnnotatedMetric
    loss_rate: AnnotatedMetric
    flat_rate: AnnotatedMetric
    average_win: AnnotatedMetric
    average_loss: AnnotatedMetric
    payoff_ratio: AnnotatedMetric
    profit_factor: AnnotatedMetric
    expectancy: AnnotatedMetric
    sufficient_sample: bool = False

    @model_validator(mode="after")
    def validate_counts(self) -> "CompletedTradeStatistics":
        if self.winning_trades + self.losing_trades + self.flat_trades != self.trade_count:
            raise ValueError("winning_trades + losing_trades + flat_trades must equal trade_count.")
        return self


class RiskAdjustedRatioSummary(BaseModel):
    """Volatility, Sharpe, and Sortino ratios with explicit sampling assumptions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sampling_assumptions: SamplingAssumptions
    return_volatility: AnnotatedMetric
    downside_deviation: AnnotatedMetric
    downside_observation_count: int = Field(..., ge=0)
    sharpe_ratio: AnnotatedMetric
    sortino_ratio: AnnotatedMetric
    annualized_sharpe_ratio: AnnotatedMetric
    annualized_sortino_ratio: AnnotatedMetric


class ResearchPerformanceSummary(BaseModel):
    """Top-level performance summary separating realized and mark-to-market P&L."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    currency: str = Field(..., min_length=1, max_length=16)
    net_pnl_mark_to_market: AnnotatedMetric
    realized_pnl: AnnotatedMetric
    gross_pnl: AnnotatedMetric
    net_return_percent: AnnotatedMetric
    drawdown: DrawdownSummary
    completed_trade_stats: CompletedTradeStatistics | None = None
    ratio_summary: RiskAdjustedRatioSummary | None = None

    @field_validator("currency")
    @classmethod
    def norm_currency(cls, value: str) -> str:
        return value.upper()


class ResearchExecutionSummary(BaseModel):
    """Execution-level quality summary preserving accounting-basis caveats."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    success_rate: AnnotatedMetric
    rejection_rate: AnnotatedMetric
    realized_vs_expected_profitability: AnnotatedMetric
    fee_impact_gross_percent: AnnotatedMetric
    fee_impact_notional_percent: AnnotatedMetric
    slippage: AnnotatedMetric
    fee_conversion_records_truncated: bool = False
    rejection_reasons_truncated: bool = False


class ExposureAndCapitalSummary(BaseModel):
    """Capital and exposure metrics distinguishing allocated, notional, and peak deployed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    allocated_initial_equity: AnnotatedMetric
    cumulative_executed_notional: AnnotatedMetric
    turnover: AnnotatedMetric
    peak_capital_requirement: AnnotatedMetric
    capital_utilization: AnnotatedMetric
    quote_equivalent_inventory_exposure: AnnotatedMetric
    holding_duration_seconds: AnnotatedMetric


class WindowDegradationSummary(BaseModel):
    """Per-window walk-forward IS vs. OOS percentage-point degradation summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    window_index: int = Field(..., ge=0)
    in_sample_return_percent: Decimal | None = None
    out_of_sample_return_percent: Decimal | None = None
    degradation_pp: AnnotatedMetric
    train_duration_seconds: int = Field(..., ge=0)
    test_duration_seconds: int = Field(..., ge=0)
    duration_mismatch_warning: bool = False
    sufficient_sample: bool = False
    oos_profitable: bool | None = None

    @field_validator("in_sample_return_percent", "out_of_sample_return_percent", mode="before")
    @classmethod
    def val_opt_ret(cls, value: object, info: object) -> Decimal | None:
        if value is None:
            return None
        return to_exact_decimal(value, getattr(info, "field_name", "return"))


class RobustnessSummary(BaseModel):
    """Aggregate equal-window walk-forward robustness and degradation report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: WalkForwardMode
    weighting: Literal["equal_window"] = "equal_window"
    total_windows: int = Field(..., ge=0)
    valid_window_count: int = Field(..., ge=0)
    excluded_window_count: int = Field(..., ge=0)
    window_summaries: tuple[WindowDegradationSummary, ...] = ()
    mean_oos_return_percent: AnnotatedMetric
    median_oos_return_percent: AnnotatedMetric
    mean_degradation_pp: AnnotatedMetric
    median_degradation_pp: AnnotatedMetric
    iqr_degradation_pp: AnnotatedMetric
    pct_profitable_oos_windows: AnnotatedMetric
    aggregate_oos_trades: int = Field(default=0, ge=0)
    sufficient_sample: bool = False
    warnings: tuple[str, ...] = ()


class CanonicalResearchPayload(BaseModel):
    """Deterministic research inputs & metrics covered by ``ResearchReport.report_sha256``."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    replay_spec_id: str | None = None
    dataset_manifest_sha256: str | None = None
    financial_output_digest: str | None = None
    backtest_input_summary: MappingProxyType = Field(default_factory=lambda: MappingProxyType({}))
    validation_input_summary: MappingProxyType = Field(default_factory=lambda: MappingProxyType({}))
    performance_summary: ResearchPerformanceSummary
    execution_summary: ResearchExecutionSummary
    exposure_and_capital_summary: ExposureAndCapitalSummary
    breakdowns: MappingProxyType = Field(default_factory=lambda: MappingProxyType({}))
    robustness_summary: RobustnessSummary | None = None
    data_availability_matrix: MappingProxyType = Field(
        default_factory=lambda: MappingProxyType({})
    )
    warnings: tuple[str, ...] = ()

    @field_validator(
        "backtest_input_summary",
        "validation_input_summary",
        "breakdowns",
        mode="before",
    )
    @classmethod
    def freeze_nested_mappings(cls, value: object, info: object) -> MappingProxyType:
        field_name = getattr(info, "field_name", "mapping")
        if not isinstance(value, Mapping):
            raise ValueError(f"{field_name} must be a mapping.")
        frozen = _freeze_canonical_value(value)
        assert isinstance(frozen, MappingProxyType)
        return frozen

    @field_validator("data_availability_matrix", mode="before")
    @classmethod
    def freeze_availability_matrix(cls, value: object) -> MappingProxyType:
        if not isinstance(value, Mapping):
            raise ValueError("data_availability_matrix must be a mapping.")
        valid_statuses = ("available", "unavailable", "insufficient_sample")
        frozen_items: dict[str, MetricStatus] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("data_availability_matrix keys must be strings.")
            if v not in valid_statuses:
                raise ValueError(
                    f"data_availability_matrix['{k}'] has invalid status {v!r}."
                )
            frozen_items[k] = v  # type: ignore[assignment]
        return MappingProxyType(frozen_items)

    @field_serializer(
        "backtest_input_summary",
        "validation_input_summary",
        "breakdowns",
        "data_availability_matrix",
        when_used="json",
    )
    def serialize_frozen_mappings(self, value: MappingProxyType) -> dict[str, Any]:
        result = _unfreeze_for_json(value)
        assert isinstance(result, dict)
        return result

    def canonical_sha256(self) -> str:
        """Compute deterministic SHA-256 over this payload (excludes operational provenance)."""
        return canonical_payload_sha256(self)


class OperationalProvenance(BaseModel):
    """Nondeterministic runtime/audit metadata explicitly excluded from ``report_sha256``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    generated_at_utc: datetime
    section_retrieval_timestamps_utc: dict[str, datetime] = Field(default_factory=dict)
    distinct_read_transactions: int = Field(default=0, ge=0)
    source_db_path: str | None = None
    python_version: str = Field(default_factory=lambda: sys.version.split()[0])
    sqlite_version: str = Field(default_factory=lambda: sqlite3.sqlite_version)
    pydantic_version: str = Field(default_factory=lambda: pydantic.__version__)
    platform: str = Field(default_factory=lambda: _platform.platform())
    engine_version: str | None = None

    @field_validator("generated_at_utc", mode="before")
    @classmethod
    def val_gen_ts(cls, value: object) -> datetime:
        return _normalize_required_utc(value)

    @field_validator("section_retrieval_timestamps_utc", mode="before")
    @classmethod
    def val_section_ts(cls, value: object) -> dict[str, datetime]:
        if not isinstance(value, dict):
            raise ValueError("section_retrieval_timestamps_utc must be a dict.")
        return {str(k): _normalize_required_utc(v) for k, v in value.items()}


class ResearchReport(BaseModel):
    """Top-level immutable Milestone 10.5 research report with deterministic payload hash."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    payload: CanonicalResearchPayload
    provenance: OperationalProvenance
    report_sha256: str
    warnings: tuple[str, ...] = ()

    @field_validator("report_sha256")
    @classmethod
    def val_sha_format(cls, value: str) -> str:
        if not isinstance(value, str) or not _SHA256_HEX_RE.match(value):
            raise ValueError("report_sha256 must be a 64-character lowercase hex SHA-256 digest.")
        return value

    @model_validator(mode="after")
    def verify_payload_digest(self) -> "ResearchReport":
        expected = self.payload.canonical_sha256()
        if self.report_sha256 != expected:
            raise ValueError(
                f"REPORT_DIGEST_MISMATCH: expected '{expected}', got '{self.report_sha256}'."
            )
        return self

    @classmethod
    def build(
        cls,
        *,
        payload: CanonicalResearchPayload,
        provenance: OperationalProvenance,
        extra_warnings: tuple[str, ...] = (),
    ) -> "ResearchReport":
        """Construct and seal a ``ResearchReport`` with its canonical payload SHA-256."""
        combined_warnings = tuple(sorted(set(payload.warnings) | set(extra_warnings)))
        return cls(
            payload=payload,
            provenance=provenance,
            report_sha256=payload.canonical_sha256(),
            warnings=combined_warnings,
        )


__all__ = [
    "DEFAULT_MAX_DETAIL_RECORDS",
    "DEFAULT_MIN_RATIO_OBSERVATIONS",
    "DEFAULT_MIN_SAMPLE_TRADES",
    "AnnotatedMetric",
    "CanonicalResearchPayload",
    "CompletedTradeStatistics",
    "DrawdownSummary",
    "ExposureAndCapitalSummary",
    "MetricStatus",
    "OperationalProvenance",
    "ResearchExecutionSummary",
    "ResearchPerformanceSummary",
    "ResearchReport",
    "RiskAdjustedRatioSummary",
    "RobustnessSummary",
    "SamplingAssumptions",
    "SamplingBasis",
    "TradeOutcome",
    "WalkForwardMode",
    "WindowDegradationSummary",
    "canonical_payload_sha256",
    "to_exact_decimal",
]
