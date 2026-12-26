"""Execution Analytics view-model tests (Milestone 8.2)."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from app.analytics.models import (
    DurationStatistics,
    ExchangeOrderPerformance,
    ExecutionLegMetric,
    ExecutionPerformanceReport,
    ExecutionRates,
    FillRatioDistribution,
    MultiLegExecutionQuality,
    OrderPerformanceMetric,
    SideOrderPerformance,
    SymbolOrderPerformance,
)
from app.dashboard.data_access import RetrievedReport
from app.dashboard.execution_view_models import (
    ExecutionAnalyticsViewModel,
    build_execution_analytics_view_model,
)

T0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)


def test_execution_vm_empty_and_none_values_never_zero() -> None:
    report = ExecutionPerformanceReport(
        portfolio_id="pf-empty",
        rates=ExecutionRates(),
        duration_statistics=DurationStatistics(observation_count=0, excluded_count=2),
        fill_ratio_distribution=FillRatioDistribution(),
    )
    vm = build_execution_analytics_view_model(RetrievedReport(report=report, retrieved_at_utc=T0))
    assert isinstance(vm, ExecutionAnalyticsViewModel)
    assert vm.rates.completion_rate_text == "Unavailable"
    assert vm.rates.terminal_completion_rate_text == "Unavailable"
    assert vm.durations.min_text == "Unavailable"
    assert vm.durations.p90_text == "Unavailable"
    assert vm.durations.excluded_count == 2
    assert vm.average_fill_ratio_text == "Unavailable"
    assert vm.average_fill_ratio_label == "Mean Per-Order Fill Ratio"
    assert "started_at" in vm.period_disclosure_text


def test_execution_vm_terminal_count_multileg_and_unavailable_legs() -> None:
    least_leg = ExecutionLegMetric(
        order_id="o2",
        exchange_id="kraken",
        symbol="ETH/USDT",
        side="sell",
        status="partially_filled",
        requested_quantity=Decimal("2"),
        filled_quantity=Decimal("0.5"),
        unfilled_quantity=Decimal("1.5"),
        fill_ratio=Decimal("0.25"),
    )
    report = ExecutionPerformanceReport(
        portfolio_id="pf-e",
        period_start=T0,
        period_end=T0,
        rates=ExecutionRates(
            total_executions=5,
            terminal_executions=3,
            pending_executions=1,
            completed_executions=2,
            partially_executed_executions=1,
            failed_executions=1,
            cancelled_executions=0,
            executions_with_residual_exposure=1,
            completion_rate=Decimal("0.4"),
            partial_execution_rate=Decimal("0.2"),
            failure_rate=Decimal("0.2"),
            cancellation_rate=Decimal("0"),
            residual_exposure_rate=Decimal("0.2"),
            terminal_completion_rate=Decimal("2") / Decimal("3"),
        ),
        duration_statistics=DurationStatistics(
            observation_count=3,
            excluded_count=2,
            min_seconds=Decimal("1"),
            median_seconds=Decimal("2"),
            average_seconds=Decimal("2"),
            p90_seconds=Decimal("3"),
            p95_seconds=Decimal("3"),
            max_seconds=Decimal("3"),
        ),
        total_orders=2,
        total_fills=2,
        fully_filled_orders=1,
        partially_filled_orders=1,
        unfilled_orders=0,
        average_fill_ratio=Decimal("0.625"),
        fill_ratio_distribution=FillRatioDistribution(gt_0_to_25=1, full_100=1),
        order_metrics=(
            OrderPerformanceMetric(
                order_id="o2",
                execution_id="e1",
                exchange_id="kraken",
                symbol="ETH/USDT",
                side="sell",
                status="partially_filled",
                requested_quantity=Decimal("2"),
                filled_quantity=Decimal("0.5"),
                unfilled_quantity=Decimal("1.5"),
                fill_ratio=Decimal("0.25"),
            ),
        ),
        multi_leg_quality=(
            MultiLegExecutionQuality(
                execution_id="e1",
                opportunity_id="opp-1",
                status="partially_executed",
                outcome="partial_with_exposure",
                legs_available=True,
                leg_count=2,
                filled_leg_count=1,
                partially_filled_leg_count=1,
                unfilled_leg_count=0,
                all_legs_filled=False,
                has_mixed_leg_fills=True,
                least_filled_leg=least_leg,
            ),
            MultiLegExecutionQuality(
                execution_id="e2",
                opportunity_id="opp-2",
                status="failed",
                outcome="failed_no_fills",
                legs_available=False,
                leg_count=0,
            ),
        ),
        by_exchange=(
            ExchangeOrderPerformance(
                exchange_id="kraken",
                order_count=1,
                fill_count=1,
                fully_filled_orders=0,
                partially_filled_orders=1,
                unfilled_orders=0,
                average_fill_ratio=Decimal("0.25"),
            ),
        ),
        by_symbol=(
            SymbolOrderPerformance(
                symbol="ETH/USDT",
                order_count=1,
                fill_count=1,
                fully_filled_orders=0,
                partially_filled_orders=1,
                unfilled_orders=0,
                requested_quantity=Decimal("2"),
                filled_quantity=Decimal("0.5"),
                unfilled_quantity=Decimal("1.5"),
                average_fill_ratio=Decimal("0.25"),
            ),
        ),
        by_side=(
            SideOrderPerformance(
                side="sell",
                order_count=1,
                fill_count=1,
                fully_filled_orders=0,
                partially_filled_orders=1,
                unfilled_orders=0,
                average_fill_ratio=Decimal("0.25"),
            ),
        ),
        by_status=MappingProxyType({"completed": 2, "failed": 1}),
        by_outcome=MappingProxyType({"completed": 2, "failed_no_fills": 1}),
    )

    vm = build_execution_analytics_view_model(RetrievedReport(report=report, retrieved_at_utc=T0))
    # Uses rates.terminal_executions directly
    assert vm.rates.terminal_executions == 3
    assert vm.rates.completion_rate_text == "40%"
    assert vm.rates.cancellation_rate_text == "0%"
    assert vm.average_fill_ratio_text == "62.5%"

    ml_with_legs = vm.multi_leg_quality[0]
    assert ml_with_legs.legs_available is True
    assert ml_with_legs.has_mixed_leg_fills_text == "Yes"
    assert "o2" in ml_with_legs.least_filled_leg_text
    assert "25%" in ml_with_legs.least_filled_leg_text

    ml_no_legs = vm.multi_leg_quality[1]
    assert ml_no_legs.legs_available is False
    assert ml_no_legs.leg_count_text == "Unavailable"
    assert ml_no_legs.all_legs_filled_text == "Unavailable"
    assert ml_no_legs.has_mixed_leg_fills_text == "Unavailable"
    assert ml_no_legs.least_filled_leg_text == "Unavailable"

    # Exchange and side rows never expose summed quantities
    assert not hasattr(vm.by_exchange[0], "requested_quantity_text")
    assert not hasattr(vm.by_side[0], "requested_quantity_text")
    assert vm.by_symbol[0].requested_quantity_text == "2 ETH"
    assert vm.by_symbol[0].filled_quantity_text == "0.5 ETH"
    assert vm.by_symbol[0].unfilled_quantity_text == "1.5 ETH"
    assert vm.order_metrics[0].requested_quantity_text == "2 ETH"
    assert vm.order_metrics[0].filled_quantity_text == "0.5 ETH"
    assert vm.order_metrics[0].unfilled_quantity_text == "1.5 ETH"

    with pytest.raises(ValidationError):
        vm.total_orders = 999  # type: ignore[misc]
