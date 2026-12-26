"""Immutable view models for the Execution Analytics page (Milestone 8.2).

Zero Streamlit imports. Reuses ``ExecutionPerformanceReport`` directly:
- Reads ``rates.terminal_executions`` directly without recomputing.
- Displays ``None`` rates, durations, and fill ratios as ``Unavailable``.
- Never aggregates quantities across different symbols.
"""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict

from app.analytics.models import ExecutionPerformanceReport
from app.dashboard.data_access import RetrievedReport
from app.dashboard.formatting import format_amount, format_percent, format_seconds
from app.trading.fees import parse_spot_symbol

_PERIOD_STARTED_AT_DISCLOSURE = (
    "Reporting period filters executions by started_at (UTC). "
    "High completion rate indicates execution reliability, not profitability."
)
_AVG_FILL_RATIO_LABEL = "Mean Per-Order Fill Ratio"


class ExecutionRatesVM(BaseModel):
    """Execution counts and exact percentage rates with explicit denominators."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_executions: int
    terminal_executions: int
    pending_executions: int
    completed_executions: int
    partially_executed_executions: int
    failed_executions: int
    cancelled_executions: int
    executions_with_residual_exposure: int
    completion_rate_text: str
    partial_execution_rate_text: str
    failure_rate_text: str
    cancellation_rate_text: str
    residual_exposure_rate_text: str
    terminal_completion_rate_text: str


class DurationStatsVM(BaseModel):
    """Execution duration summary (``Unavailable`` when missing; never zero)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    observation_count: int
    excluded_count: int
    min_text: str
    median_text: str
    average_text: str
    p90_text: str
    p95_text: str
    max_text: str


class MultiLegQualityRowVM(BaseModel):
    """Per-execution multi-leg quality row (``Unavailable`` when ``legs_available=False``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    execution_id: str
    opportunity_id: str
    status: str
    outcome: str
    legs_available: bool
    leg_count_text: str
    filled_leg_count_text: str
    partially_filled_leg_count_text: str
    unfilled_leg_count_text: str
    all_legs_filled_text: str
    has_mixed_leg_fills_text: str
    least_filled_leg_text: str


class ExchangeExecPerfRowVM(BaseModel):
    """Exchange-level execution summary (no cross-symbol quantity summation)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_id: str
    order_count: int
    fill_count: int
    fully_filled_orders: int
    partially_filled_orders: int
    unfilled_orders: int
    average_fill_ratio_text: str


class SymbolExecPerfRowVM(BaseModel):
    """Symbol-level execution summary (single-symbol base quantities only)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    order_count: int
    fill_count: int
    fully_filled_orders: int
    partially_filled_orders: int
    unfilled_orders: int
    requested_quantity_text: str
    filled_quantity_text: str
    unfilled_quantity_text: str
    average_fill_ratio_text: str


class SideExecPerfRowVM(BaseModel):
    """Side-level execution summary (no cross-symbol quantity summation)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    side: str
    order_count: int
    fill_count: int
    fully_filled_orders: int
    partially_filled_orders: int
    unfilled_orders: int
    average_fill_ratio_text: str


class OrderMetricRowVM(BaseModel):
    """Per-order execution detail row."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    order_id: str
    execution_id: str
    exchange_id: str
    symbol: str
    side: str
    status: str
    requested_quantity_text: str
    filled_quantity_text: str
    unfilled_quantity_text: str
    fill_ratio_text: str


class ExecutionAnalyticsViewModel(BaseModel):
    """Immutable view model backing the Execution Analytics page."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_id: str
    retrieved_at_utc: datetime
    period_start_utc: datetime | None = None
    period_end_utc: datetime | None = None
    period_disclosure_text: str = _PERIOD_STARTED_AT_DISCLOSURE
    average_fill_ratio_label: str = _AVG_FILL_RATIO_LABEL
    rates: ExecutionRatesVM
    durations: DurationStatsVM
    total_orders: int
    total_fills: int
    fully_filled_orders: int
    partially_filled_orders: int
    unfilled_orders: int
    average_fill_ratio_text: str
    fill_ratio_buckets: tuple[tuple[str, int], ...]
    by_status: tuple[tuple[str, int], ...] = ()
    by_outcome: tuple[tuple[str, int], ...] = ()
    multi_leg_quality: tuple[MultiLegQualityRowVM, ...] = ()
    by_exchange: tuple[ExchangeExecPerfRowVM, ...] = ()
    by_symbol: tuple[SymbolExecPerfRowVM, ...] = ()
    by_side: tuple[SideExecPerfRowVM, ...] = ()
    order_metrics: tuple[OrderMetricRowVM, ...] = ()


def _bool_or_unavailable(value: bool | None) -> str:
    if value is None:
        return "Unavailable"
    return "Yes" if value else "No"


def build_execution_analytics_view_model(
    retrieved: RetrievedReport[ExecutionPerformanceReport],
) -> ExecutionAnalyticsViewModel:
    """Build an immutable ``ExecutionAnalyticsViewModel`` from an analytics report."""
    rep = retrieved.report
    retrieved_utc = retrieved.retrieved_at_utc.astimezone(timezone.utc)
    p_start = rep.period_start.astimezone(timezone.utc) if rep.period_start is not None else None
    p_end = rep.period_end.astimezone(timezone.utc) if rep.period_end is not None else None

    r = rep.rates
    rates_vm = ExecutionRatesVM(
        total_executions=r.total_executions,
        terminal_executions=r.terminal_executions,
        pending_executions=r.pending_executions,
        completed_executions=r.completed_executions,
        partially_executed_executions=r.partially_executed_executions,
        failed_executions=r.failed_executions,
        cancelled_executions=r.cancelled_executions,
        executions_with_residual_exposure=r.executions_with_residual_exposure,
        completion_rate_text=format_percent(r.completion_rate),
        partial_execution_rate_text=format_percent(r.partial_execution_rate),
        failure_rate_text=format_percent(r.failure_rate),
        cancellation_rate_text=format_percent(r.cancellation_rate),
        residual_exposure_rate_text=format_percent(r.residual_exposure_rate),
        terminal_completion_rate_text=format_percent(r.terminal_completion_rate),
    )

    ds = rep.duration_statistics
    durations_vm = DurationStatsVM(
        observation_count=ds.observation_count,
        excluded_count=ds.excluded_count,
        min_text=format_seconds(ds.min_seconds),
        median_text=format_seconds(ds.median_seconds),
        average_text=format_seconds(ds.average_seconds),
        p90_text=format_seconds(ds.p90_seconds),
        p95_text=format_seconds(ds.p95_seconds),
        max_text=format_seconds(ds.max_seconds),
    )

    frd = rep.fill_ratio_distribution
    buckets = (
        ("0%", frd.zero),
        (">0% to 25%", frd.gt_0_to_25),
        (">25% to 50%", frd.gt_25_to_50),
        (">50% to 75%", frd.gt_50_to_75),
        (">75% to <100%", frd.gt_75_lt_100),
        ("100%", frd.full_100),
        ("Invalid / Unavailable", frd.invalid_or_unavailable),
    )

    multi_leg_rows: list[MultiLegQualityRowVM] = []
    for ml in rep.multi_leg_quality:
        if not ml.legs_available:
            multi_leg_rows.append(
                MultiLegQualityRowVM(
                    execution_id=ml.execution_id,
                    opportunity_id=ml.opportunity_id,
                    status=ml.status,
                    outcome=ml.outcome,
                    legs_available=False,
                    leg_count_text="Unavailable",
                    filled_leg_count_text="Unavailable",
                    partially_filled_leg_count_text="Unavailable",
                    unfilled_leg_count_text="Unavailable",
                    all_legs_filled_text="Unavailable",
                    has_mixed_leg_fills_text="Unavailable",
                    least_filled_leg_text="Unavailable",
                )
            )
            continue

        if ml.least_filled_leg is not None:
            ll = ml.least_filled_leg
            least_text = (
                f"{ll.order_id} ({ll.exchange_id} {ll.symbol} {ll.side}: "
                f"{format_percent(ll.fill_ratio)})"
            )
        else:
            least_text = "Unavailable"

        multi_leg_rows.append(
            MultiLegQualityRowVM(
                execution_id=ml.execution_id,
                opportunity_id=ml.opportunity_id,
                status=ml.status,
                outcome=ml.outcome,
                legs_available=True,
                leg_count_text=str(ml.leg_count),
                filled_leg_count_text=str(ml.filled_leg_count),
                partially_filled_leg_count_text=str(ml.partially_filled_leg_count),
                unfilled_leg_count_text=str(ml.unfilled_leg_count),
                all_legs_filled_text=_bool_or_unavailable(ml.all_legs_filled),
                has_mixed_leg_fills_text=_bool_or_unavailable(ml.has_mixed_leg_fills),
                least_filled_leg_text=least_text,
            )
        )

    by_exchange = tuple(
        ExchangeExecPerfRowVM(
            exchange_id=e.exchange_id,
            order_count=e.order_count,
            fill_count=e.fill_count,
            fully_filled_orders=e.fully_filled_orders,
            partially_filled_orders=e.partially_filled_orders,
            unfilled_orders=e.unfilled_orders,
            average_fill_ratio_text=format_percent(e.average_fill_ratio),
        )
        for e in rep.by_exchange
    )

    by_symbol = tuple(
        SymbolExecPerfRowVM(
            symbol=s.symbol,
            order_count=s.order_count,
            fill_count=s.fill_count,
            fully_filled_orders=s.fully_filled_orders,
            partially_filled_orders=s.partially_filled_orders,
            unfilled_orders=s.unfilled_orders,
            requested_quantity_text=format_amount(s.requested_quantity, base),
            filled_quantity_text=format_amount(s.filled_quantity, base),
            unfilled_quantity_text=format_amount(s.unfilled_quantity, base),
            average_fill_ratio_text=format_percent(s.average_fill_ratio),
        )
        for s in rep.by_symbol
        for base in (parse_spot_symbol(s.symbol)[0],)
    )

    by_side = tuple(
        SideExecPerfRowVM(
            side=sd.side,
            order_count=sd.order_count,
            fill_count=sd.fill_count,
            fully_filled_orders=sd.fully_filled_orders,
            partially_filled_orders=sd.partially_filled_orders,
            unfilled_orders=sd.unfilled_orders,
            average_fill_ratio_text=format_percent(sd.average_fill_ratio),
        )
        for sd in rep.by_side
    )

    order_metrics = tuple(
        OrderMetricRowVM(
            order_id=om.order_id,
            execution_id=om.execution_id,
            exchange_id=om.exchange_id,
            symbol=om.symbol,
            side=om.side,
            status=om.status,
            requested_quantity_text=format_amount(om.requested_quantity, base),
            filled_quantity_text=format_amount(om.filled_quantity, base),
            unfilled_quantity_text=format_amount(om.unfilled_quantity, base),
            fill_ratio_text=format_percent(om.fill_ratio),
        )
        for om in rep.order_metrics
        for base in (parse_spot_symbol(om.symbol)[0],)
    )

    return ExecutionAnalyticsViewModel(
        portfolio_id=rep.portfolio_id,
        retrieved_at_utc=retrieved_utc,
        period_start_utc=p_start,
        period_end_utc=p_end,
        period_disclosure_text=_PERIOD_STARTED_AT_DISCLOSURE,
        average_fill_ratio_label=_AVG_FILL_RATIO_LABEL,
        rates=rates_vm,
        durations=durations_vm,
        total_orders=rep.total_orders,
        total_fills=rep.total_fills,
        fully_filled_orders=rep.fully_filled_orders,
        partially_filled_orders=rep.partially_filled_orders,
        unfilled_orders=rep.unfilled_orders,
        average_fill_ratio_text=format_percent(rep.average_fill_ratio),
        fill_ratio_buckets=buckets,
        by_status=tuple(sorted(rep.by_status.items())),
        by_outcome=tuple(sorted(rep.by_outcome.items())),
        multi_leg_quality=tuple(multi_leg_rows),
        by_exchange=by_exchange,
        by_symbol=by_symbol,
        by_side=by_side,
        order_metrics=order_metrics,
    )
