"""Walk-forward robustness and leakage-guard tests for ResearchAnalyticsService (Milestone 10.5b)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from app.analytics import AnalyticsDataError, ResearchAnalyticsService
from app.backtesting.models import BacktestMetrics
from app.validation.models import TimeWindow, ValidationReport, WalkForwardWindow, WindowEvaluation

UTC = timezone.utc


def _ts(offset_s: int = 0) -> datetime:
    return datetime(2026, 3, 1, 0, 0, 0, tzinfo=UTC) + timedelta(seconds=offset_s)


def _metrics(
    *,
    currency: str = "USDT",
    initial_equity: str = "10000",
    net_return_percent: str = "1",
    trade_count: int = 12,
) -> BacktestMetrics:
    init_eq = Decimal(initial_equity)
    net_ret = Decimal(net_return_percent)
    net_pnl = (init_eq * net_ret) / Decimal("100") if init_eq > Decimal("0") else Decimal("0")
    return BacktestMetrics(
        currency=currency,
        initial_equity=init_eq,
        final_equity=init_eq + net_pnl,
        gross_pnl=net_pnl,
        total_fees=Decimal("0"),
        net_pnl=net_pnl,
        realized_pnl=net_pnl,
        unrealized_pnl=Decimal("0"),
        net_return_percent=net_ret,
        max_drawdown=Decimal("0"),
        max_drawdown_percent=Decimal("0"),
        trade_count=trade_count,
        winning_trades=0,
        losing_trades=0,
        rejected_opportunities=0,
    )


def _eval(
    *,
    index: int,
    train_span: tuple[int, int],
    test_span: tuple[int, int],
    purge_gap_seconds: int = 0,
    is_ret: str = "2",
    oos_ret: str = "1",
    is_init: str = "10000",
    oos_init: str = "10000",
    oos_trades: int = 12,
    currency: str = "USDT",
) -> WindowEvaluation:
    w = WalkForwardWindow(
        index=index,
        train=TimeWindow(start_utc=_ts(train_span[0]), end_utc=_ts(train_span[1])),
        test=TimeWindow(start_utc=_ts(test_span[0]), end_utc=_ts(test_span[1])),
        purge_gap_seconds=purge_gap_seconds,
    )
    return WindowEvaluation(
        window=w,
        selected_params={"min_profit_percent": Decimal("0.30")},
        in_sample_metrics=_metrics(currency=currency, initial_equity=is_init, net_return_percent=is_ret),
        out_of_sample_metrics=_metrics(currency=currency, initial_equity=oos_init, net_return_percent=oos_ret, trade_count=oos_trades),
        return_degradation_percent=Decimal(is_ret) - Decimal(oos_ret),
    )


def test_anchored_walk_forward_robustness_and_excluded_window() -> None:
    vr = ValidationReport(
        mode="anchored",
        windows=(
            _eval(index=0, train_span=(0, 3600), test_span=(3600, 5400), is_ret="0", oos_ret="-2", oos_trades=10),
            _eval(index=1, train_span=(0, 7200), test_span=(7200, 9000), is_ret="-1", oos_ret="1", oos_trades=12),
            _eval(index=2, train_span=(0, 10800), test_span=(10800, 12600), is_ret="4", oos_ret="2", oos_trades=10),
            # Zero initial equity -> return unavailable, must be excluded (not silently dropped)
            _eval(index=3, train_span=(0, 14400), test_span=(14400, 16200), is_init="0", oos_ret="5", oos_trades=0),
        ),
        aggregate_oos_net_pnl=Decimal("100"),
        aggregate_oos_trades=32,
        test_period_isolated=True,
        sufficient_sample=True,
    )
    report = ResearchAnalyticsService().build_report(validation_report=vr, min_sample_trades=30)
    rob = report.payload.robustness_summary
    assert rob is not None
    assert rob.mode == "anchored"
    assert rob.weighting == "equal_window"
    assert rob.total_windows == 4
    assert rob.valid_window_count == 3
    assert rob.excluded_window_count == 1
    assert rob.aggregate_oos_trades == 32
    assert rob.sufficient_sample is True
    assert "TRAIN_TEST_DURATION_MISMATCH" in rob.warnings
    assert "ANCHORED_DURATION_GROWTH" in rob.warnings
    assert rob.mean_degradation_pp.value == Decimal("2") / Decimal("3")
    assert rob.median_degradation_pp.value == Decimal("2")
    assert rob.window_summaries[3].degradation_pp.status == "unavailable"
    assert report.payload.validation_input_summary["window_count"] == 4


def test_walk_forward_rejects_unisolated_test_period_and_currency_mismatch() -> None:
    svc = ResearchAnalyticsService()
    unisolated = ValidationReport(
        mode="rolling",
        windows=(_eval(index=0, train_span=(0, 1800), test_span=(1800, 3600)),),
        aggregate_oos_net_pnl=Decimal("100"),
        aggregate_oos_trades=12,
        test_period_isolated=False,
    )
    with pytest.raises(AnalyticsDataError, match="DATA_LEAKAGE_DETECTED"):
        svc.build_report(validation_report=unisolated)

    mixed_ccy = ValidationReport(
        mode="rolling",
        windows=(
            _eval(index=0, train_span=(0, 1800), test_span=(1800, 3600), currency="USDT"),
            _eval(index=1, train_span=(1800, 3600), test_span=(3600, 5400), currency="USDC"),
        ),
        aggregate_oos_net_pnl=Decimal("100"),
        aggregate_oos_trades=24,
        test_period_isolated=True,
    )
    with pytest.raises(AnalyticsDataError, match="CURRENCY_MISMATCH"):
        svc.build_report(validation_report=mixed_ccy)


def test_walk_forward_insufficient_sample_preserves_exact_values() -> None:
    vr = ValidationReport(
        mode="rolling",
        windows=(
            _eval(index=0, train_span=(0, 1800), test_span=(1800, 3600), is_ret="3", oos_ret="1", oos_trades=5),
        ),
        aggregate_oos_net_pnl=Decimal("100"),
        aggregate_oos_trades=5,
        test_period_isolated=True,
        sufficient_sample=False,
    )
    report = ResearchAnalyticsService().build_report(validation_report=vr, min_sample_trades=30)
    rob = report.payload.robustness_summary
    assert rob is not None
    assert rob.sufficient_sample is False
    assert rob.mean_degradation_pp.status == "insufficient_sample"
    assert rob.mean_degradation_pp.value == Decimal("2")
    assert report.payload.data_availability_matrix["robustness_summary"] == "insufficient_sample"


def test_source_validation_insufficiency_and_limitations_are_preserved_and_hashed() -> None:
    from app.analytics import OperationalProvenance

    svc = ResearchAnalyticsService()
    windows = (
        _eval(index=0, train_span=(0, 3600), test_span=(3600, 7200), is_ret="3", oos_ret="1", oos_trades=12),
        _eval(index=1, train_span=(3600, 7200), test_span=(7200, 10800), is_ret="2", oos_ret="1", oos_trades=12),
        _eval(index=2, train_span=(7200, 10800), test_span=(10800, 14400), is_ret="4", oos_ret="2", oos_trades=12),
    )
    vr_insuff = ValidationReport(
        mode="rolling",
        windows=windows,
        aggregate_oos_net_pnl=Decimal("400"),
        aggregate_oos_trades=36,
        test_period_isolated=True,
        sufficient_sample=False,
        limitations=("SHORT_CALENDAR_SPAN",),
    )
    vr_suff = vr_insuff.model_copy(update={"sufficient_sample": True, "limitations": ()})
    vr_diff_lim = vr_insuff.model_copy(update={"limitations": ("REGIME_CONCENTRATION",)})

    r_insuff_1 = svc.build_report(
        validation_report=vr_insuff,
        min_sample_trades=30,
        provenance=OperationalProvenance(generated_at_utc=_ts(100), source_db_path="/host-a/db"),
    )
    r_insuff_2 = svc.build_report(
        validation_report=vr_insuff,
        min_sample_trades=30,
        provenance=OperationalProvenance(generated_at_utc=_ts(9999), source_db_path="/host-b/db"),
    )
    r_suff = svc.build_report(validation_report=vr_suff, min_sample_trades=30)
    r_diff_lim = svc.build_report(validation_report=vr_diff_lim, min_sample_trades=30)

    rob = r_insuff_1.payload.robustness_summary
    assert rob is not None
    # Source insufficiency MUST NOT be upgraded despite 3 windows and 36 >= 30 trades
    assert rob.sufficient_sample is False
    assert rob.mean_degradation_pp.status == "insufficient_sample"
    assert rob.mean_degradation_pp.value == Decimal("5") / Decimal("3")
    assert rob.mean_degradation_pp.warning == "SOURCE_VALIDATION_INSUFFICIENT_SAMPLE"
    assert "SOURCE_VALIDATION_INSUFFICIENT_SAMPLE" in rob.warnings
    assert "SHORT_CALENDAR_SPAN" in rob.warnings
    assert "SHORT_CALENDAR_SPAN" in r_insuff_1.warnings
    assert r_insuff_1.payload.data_availability_matrix["robustness_summary"] == "insufficient_sample"

    # Canonical validation_input_summary captures source sufficiency and limitations
    vis = r_insuff_1.payload.validation_input_summary
    assert vis["source_sufficient_sample"] is False
    assert vis["source_limitations"] == ("SHORT_CALENDAR_SPAN",)

    # Digest determinism & sensitivity
    assert r_insuff_1.report_sha256 == r_insuff_2.report_sha256
    assert r_insuff_1.report_sha256 != r_suff.report_sha256
    assert r_insuff_1.report_sha256 != r_diff_lim.report_sha256
