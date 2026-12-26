"""Unit tests for Milestone 10.5a: Research models and pure exact-Decimal metrics."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.analytics.research_metrics import (
    compute_capital_utilization,
    compute_completed_trade_statistics,
    compute_drawdown_summary,
    compute_equity_returns,
    compute_peak_capital_requirement,
    compute_quote_equivalent_exposure,
    compute_risk_adjusted_ratios,
    compute_turnover,
    compute_walk_forward_robustness,
)
from app.analytics.research_models import (
    AnnotatedMetric,
    CanonicalResearchPayload,
    CompletedTradeStatistics,
    ExposureAndCapitalSummary,
    OperationalProvenance,
    ResearchExecutionSummary,
    ResearchPerformanceSummary,
    ResearchReport,
    SamplingAssumptions,
    TradeOutcome,
    to_exact_decimal,
)

UTC = timezone.utc


def _ts(offset_seconds: int = 0) -> datetime:
    return datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC) + timedelta(seconds=offset_seconds)


def _metric_ok(value: str = "1", unit: str = "USDT", fid: str = "test_metric") -> AnnotatedMetric:
    return AnnotatedMetric(value=Decimal(value), status="available", unit=unit, formula_id=fid)


def _metric_unavail(unit: str = "USDT", fid: str = "test_metric") -> AnnotatedMetric:
    return AnnotatedMetric(
        value=None,
        status="unavailable",
        unit=unit,
        formula_id=fid,
        warning="UNAVAILABLE",
    )


def _sample_payload() -> CanonicalResearchPayload:
    dd = compute_drawdown_summary([], currency="USDT")
    return CanonicalResearchPayload(
        replay_spec_id="spec-001",
        dataset_manifest_sha256="a" * 64,
        financial_output_digest="b" * 64,
        performance_summary=ResearchPerformanceSummary(
            currency="USDT",
            net_pnl_mark_to_market=_metric_ok("100"),
            realized_pnl=_metric_ok("80"),
            gross_pnl=_metric_ok("110"),
            net_return_percent=_metric_ok("1.0", "%", "net_return_pct"),
            drawdown=dd,
        ),
        execution_summary=ResearchExecutionSummary(
            success_rate=_metric_ok("1", "fraction", "success_rate"),
            rejection_rate=_metric_ok("0", "fraction", "rejection_rate"),
            realized_vs_expected_profitability=_metric_unavail("USDT", "realized_vs_expected"),
            fee_impact_gross_percent=_metric_ok("10", "%", "fee_impact_gross"),
            fee_impact_notional_percent=_metric_ok("0.1", "%", "fee_impact_notional"),
            slippage=_metric_unavail("bps", "slippage"),
        ),
        exposure_and_capital_summary=ExposureAndCapitalSummary(
            allocated_initial_equity=_metric_ok("10000"),
            cumulative_executed_notional=_metric_ok("50000"),
            turnover=_metric_ok("5", "x", "turnover"),
            peak_capital_requirement=_metric_unavail("USDT", "peak_capital"),
            capital_utilization=_metric_unavail("fraction", "capital_util"),
            quote_equivalent_inventory_exposure=_metric_ok("1000"),
            holding_duration_seconds=_metric_unavail("seconds", "holding_duration"),
        ),
        data_availability_matrix={"turnover": "available", "slippage": "unavailable"},
        warnings=("SAMPLE_WARNING",),
    )


# ---------------------------------------------------------------------------
# Model validation invariants
# ---------------------------------------------------------------------------


def test_to_exact_decimal_accepts_exact_types_and_rejects_invalid() -> None:
    assert to_exact_decimal(Decimal("1.25"), "x") == Decimal("1.25")
    assert to_exact_decimal("  -3.50 ", "x") == Decimal("-3.50")
    assert to_exact_decimal(42, "x") == Decimal("42")

    for bad in (True, False, 1.5, Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity"), "abc", None):
        with pytest.raises(ValueError):
            to_exact_decimal(bad, "x")


def test_annotated_metric_status_value_consistency_and_frozen() -> None:
    m = AnnotatedMetric(value=Decimal("10"), status="available", unit="USDT", formula_id="pnl")
    with pytest.raises(ValidationError):
        m.value = Decimal("20")  # type: ignore[misc]

    with pytest.raises(ValidationError):
        AnnotatedMetric(value=Decimal("0"), status="unavailable", unit="USDT", formula_id="pnl")

    with pytest.raises(ValidationError):
        AnnotatedMetric(value=None, status="available", unit="USDT", formula_id="pnl")

    with pytest.raises(ValidationError):
        AnnotatedMetric(value=None, status="insufficient_sample", unit="USDT", formula_id="pnl")

    small = AnnotatedMetric(
        value=Decimal("0.5"),
        status="insufficient_sample",
        unit="fraction",
        formula_id="win_rate",
    )
    assert small.value == Decimal("0.5")

    with pytest.raises(ValidationError):
        AnnotatedMetric(value=1.25, status="available", unit="USDT", formula_id="pnl")  # type: ignore[arg-type]


def test_sampling_assumptions_rules() -> None:
    regular = SamplingAssumptions(
        basis="regular_time_series",
        period_seconds=3600,
        annualization_factor=Decimal("8760"),
        observation_count=50,
    )
    assert regular.annualization_factor == Decimal("8760")

    with pytest.raises(ValidationError):
        SamplingAssumptions(basis="regular_time_series", observation_count=10)

    with pytest.raises(ValidationError):
        SamplingAssumptions(
            basis="per_completed_trade",
            annualization_factor=Decimal("252"),
            observation_count=10,
        )

    with pytest.raises(ValidationError):
        SamplingAssumptions(
            basis="irregular_event_series",
            annualization_factor=Decimal("365"),
            observation_count=10,
        )

    with pytest.raises(ValidationError):
        SamplingAssumptions(
            basis="regular_time_series",
            period_seconds=60,
            annualization_factor=Decimal("0"),
            observation_count=10,
        )


def test_trade_outcome_validation_and_completed_stats_count_invariant() -> None:
    t = TradeOutcome(
        trade_id="t1",
        symbol="btc/usdt",
        quote_currency="usdt",
        net_pnl=Decimal("12.5"),
        capital_base=Decimal("1000"),
        opened_at_utc=_ts(0),
        closed_at_utc=_ts(60),
        attribution_method="explicit_round_trip",
    )
    assert t.symbol == "BTC/USDT"
    assert t.quote_currency == "USDT"

    with pytest.raises(ValidationError):
        TradeOutcome(
            trade_id="t-bad-cap",
            symbol="BTC/USDT",
            quote_currency="USDT",
            net_pnl=Decimal("1"),
            capital_base=Decimal("0"),
            attribution_method="manual",
        )

    with pytest.raises(ValidationError):
        TradeOutcome(
            trade_id="t-bad-ts",
            symbol="BTC/USDT",
            quote_currency="USDT",
            net_pnl=Decimal("1"),
            opened_at_utc=_ts(100),
            closed_at_utc=_ts(50),
            attribution_method="manual",
        )

    with pytest.raises(ValidationError):
        TradeOutcome(
            trade_id="t-naive-ts",
            symbol="BTC/USDT",
            quote_currency="USDT",
            net_pnl=Decimal("1"),
            opened_at_utc=datetime(2026, 1, 1, 0, 0, 0),
            attribution_method="manual",
        )

    with pytest.raises(ValidationError):
        CompletedTradeStatistics(
            trade_count=5,
            winning_trades=2,
            losing_trades=1,
            flat_trades=1,
            win_rate=_metric_ok("0.4", "fraction"),
            loss_rate=_metric_ok("0.2", "fraction"),
            flat_rate=_metric_ok("0.2", "fraction"),
            average_win=_metric_ok("10"),
            average_loss=_metric_ok("5"),
            payoff_ratio=_metric_ok("2", "ratio"),
            profit_factor=_metric_ok("4", "ratio"),
            expectancy=_metric_ok("3", "USDT/trade"),
        )


def test_research_report_digest_excludes_provenance_and_detects_tampering() -> None:
    payload = _sample_payload()
    prov1 = OperationalProvenance(
        generated_at_utc=_ts(0),
        section_retrieval_timestamps_utc={"perf": _ts(1)},
        distinct_read_transactions=2,
        source_db_path="/tmp/a.db",
    )
    prov2 = OperationalProvenance(
        generated_at_utc=_ts(999),
        section_retrieval_timestamps_utc={"perf": _ts(1000)},
        distinct_read_transactions=5,
        source_db_path="/tmp/other.db",
    )
    report1 = ResearchReport.build(payload=payload, provenance=prov1)
    report2 = ResearchReport.build(payload=payload, provenance=prov2)
    assert report1.report_sha256 == report2.report_sha256

    with pytest.raises(ValidationError, match="REPORT_DIGEST_MISMATCH"):
        ResearchReport(
            payload=payload,
            provenance=prov1,
            report_sha256="0" * 64,
        )

    with pytest.raises(ValidationError):
        OperationalProvenance(generated_at_utc=datetime(2026, 1, 1, 0, 0, 0))


# ---------------------------------------------------------------------------
# Completed-trade statistics
# ---------------------------------------------------------------------------


def _mk_trade(idx: int, pnl: str, ccy: str = "USDT") -> TradeOutcome:
    return TradeOutcome(
        trade_id=f"t{idx}",
        symbol="BTC/USDT",
        quote_currency=ccy,
        net_pnl=Decimal(pnl),
        attribution_method="test_round_trip",
    )


def test_completed_trade_statistics_exact_values() -> None:
    trades = [
        _mk_trade(1, "100"),
        _mk_trade(2, "50"),
        _mk_trade(3, "-30"),
        _mk_trade(4, "0"),
    ]
    stats = compute_completed_trade_statistics(trades, currency="USDT", min_sample_trades=4)
    assert stats.sufficient_sample is True
    assert stats.trade_count == 4
    assert (stats.winning_trades, stats.losing_trades, stats.flat_trades) == (2, 1, 1)
    assert stats.win_rate.value == Decimal("0.5")
    assert stats.loss_rate.value == Decimal("0.25")
    assert stats.flat_rate.value == Decimal("0.25")
    assert stats.average_win.value == Decimal("75")
    assert stats.average_loss.value == Decimal("30")
    assert stats.payoff_ratio.value == Decimal("2.5")
    assert stats.profit_factor.value == Decimal("5")
    assert stats.expectancy.value == Decimal("30")
    assert stats.win_rate.status == "available"


def test_completed_trade_statistics_edge_cases() -> None:
    empty = compute_completed_trade_statistics([], currency="USDT")
    assert empty.trade_count == 0
    assert empty.win_rate.status == "unavailable"
    assert empty.win_rate.value is None
    assert empty.sufficient_sample is False

    all_wins = compute_completed_trade_statistics(
        [_mk_trade(1, "10"), _mk_trade(2, "20")],
        currency="USDT",
        min_sample_trades=30,
    )
    assert all_wins.sufficient_sample is False
    assert all_wins.win_rate.status == "insufficient_sample"
    assert all_wins.win_rate.value == Decimal("1")
    assert all_wins.average_win.status == "insufficient_sample"
    assert all_wins.average_win.value == Decimal("15")
    assert all_wins.average_loss.status == "unavailable"
    assert all_wins.average_loss.value is None
    assert all_wins.profit_factor.status == "unavailable"
    assert all_wins.profit_factor.value is None
    assert all_wins.payoff_ratio.status == "unavailable"

    all_losses = compute_completed_trade_statistics(
        [_mk_trade(1, "-10"), _mk_trade(2, "-20")],
        currency="USDT",
        min_sample_trades=2,
    )
    assert all_losses.average_win.status == "unavailable"
    assert all_losses.average_loss.value == Decimal("15")
    assert all_losses.profit_factor.value == Decimal("0")
    assert all_losses.payoff_ratio.status == "unavailable"

    with pytest.raises(ValueError, match="CURRENCY_MISMATCH"):
        compute_completed_trade_statistics([_mk_trade(1, "10", ccy="USDC")], currency="USDT")


# ---------------------------------------------------------------------------
# Drawdown and equity returns
# ---------------------------------------------------------------------------


def test_drawdown_summary_recovered_unrecovered_and_edges() -> None:
    empty = compute_drawdown_summary([], currency="USDT")
    assert empty.max_drawdown.status == "unavailable"
    assert empty.is_unrecovered is False

    single = compute_drawdown_summary([(_ts(0), Decimal("1000"))], currency="USDT")
    assert single.max_drawdown.value == Decimal("0")
    assert single.max_drawdown_duration_seconds.status == "unavailable"

    monotone_up = compute_drawdown_summary(
        [(_ts(0), Decimal("100")), (_ts(60), Decimal("120")), (_ts(120), Decimal("150"))],
        currency="USDT",
    )
    assert monotone_up.max_drawdown.value == Decimal("0")
    assert monotone_up.max_drawdown_duration_seconds.value == Decimal("0")
    assert monotone_up.is_unrecovered is False

    recovered = compute_drawdown_summary(
        [
            (_ts(0), Decimal("100")),
            (_ts(10), Decimal("80")),
            (_ts(30), Decimal("110")),
        ],
        currency="USDT",
    )
    assert recovered.max_drawdown.value == Decimal("20")
    assert recovered.max_drawdown_percent.value == Decimal("20")
    assert recovered.max_drawdown_duration_seconds.value == Decimal("30")
    assert recovered.is_unrecovered is False
    assert recovered.peak_timestamp_utc == _ts(0)
    assert recovered.trough_timestamp_utc == _ts(10)
    assert recovered.recovery_timestamp_utc == _ts(30)

    unrecovered = compute_drawdown_summary(
        [
            (_ts(0), Decimal("200")),
            (_ts(20), Decimal("150")),
            (_ts(100), Decimal("160")),
        ],
        currency="USDT",
    )
    assert unrecovered.max_drawdown.value == Decimal("50")
    assert unrecovered.max_drawdown_percent.value == Decimal("25")
    assert unrecovered.max_drawdown_duration_seconds.value == Decimal("100")
    assert unrecovered.max_drawdown_duration_seconds.warning == "UNRECOVERED_DRAWDOWN"
    assert unrecovered.is_unrecovered is True
    assert unrecovered.recovery_timestamp_utc is None

    with pytest.raises(ValueError, match="non-decreasing"):
        compute_drawdown_summary([(_ts(10), Decimal("100")), (_ts(5), Decimal("90"))], currency="USDT")


def test_compute_equity_returns_handles_gaps_and_non_positive_prior() -> None:
    points = [
        (_ts(0), Decimal("100")),
        (_ts(60), Decimal("110")),
        (_ts(180), Decimal("121")),  # 120s gap -> 1 missing 60s interval, skipped
        (_ts(240), Decimal("0")),
        (_ts(300), Decimal("50")),  # prior equity is 0 -> skipped & counted
    ]
    rets, missing = compute_equity_returns(points, period_seconds=60)
    assert rets == (Decimal("0.1"), Decimal("-1"))
    assert missing == 2


# ---------------------------------------------------------------------------
# Risk-adjusted ratios
# ---------------------------------------------------------------------------


def test_risk_adjusted_ratios_exact_and_annualization_rules() -> None:
    returns = [Decimal("0.02"), Decimal("-0.01"), Decimal("0.03"), Decimal("0.00")]
    sampling_reg = SamplingAssumptions(
        basis="regular_time_series",
        period_seconds=86400,
        annualization_factor=Decimal("365"),
        risk_free_rate_per_period=Decimal("0"),
        mar_per_period=Decimal("0"),
        observation_count=len(returns),
        missing_interval_count=0,
    )
    res = compute_risk_adjusted_ratios(returns, sampling=sampling_reg, min_ratio_observations=4)
    # mean = 0.01; sample var = ((0.01)^2 + (-0.02)^2 + (0.02)^2 + (-0.01)^2) / 3 = 0.001 / 3
    expected_var = Decimal("0.001") / Decimal("3")
    expected_std = expected_var.sqrt()
    expected_sharpe = Decimal("0.01") / expected_std
    # downside diffs = [0, -0.01, 0, 0] -> dd_var = 0.0001 / 4 = 0.000025 -> dd = 0.005
    expected_dd = Decimal("0.005")
    expected_sortino = Decimal("0.01") / expected_dd

    assert res.return_volatility.status == "available"
    assert res.return_volatility.value == expected_std
    assert res.sharpe_ratio.value == expected_sharpe
    assert res.downside_observation_count == 1
    assert res.downside_deviation.value == expected_dd
    assert res.sortino_ratio.value == expected_sortino
    assert res.annualized_sharpe_ratio.value == expected_sharpe * Decimal("365").sqrt()
    assert res.annualized_sortino_ratio.value == expected_sortino * Decimal("365").sqrt()

    # Small sample preserves exact value with insufficient_sample status
    small_res = compute_risk_adjusted_ratios(returns, sampling=sampling_reg, min_ratio_observations=30)
    assert small_res.sharpe_ratio.status == "insufficient_sample"
    assert small_res.sharpe_ratio.value == expected_sharpe

    # Missing intervals forbid annualization
    sampling_gap = SamplingAssumptions(
        basis="regular_time_series",
        period_seconds=86400,
        annualization_factor=Decimal("365"),
        observation_count=len(returns),
        missing_interval_count=1,
    )
    gap_res = compute_risk_adjusted_ratios(returns, sampling=sampling_gap, min_ratio_observations=4)
    assert gap_res.sharpe_ratio.status == "available"
    assert gap_res.annualized_sharpe_ratio.status == "unavailable"
    assert gap_res.annualized_sharpe_ratio.warning == "MISSING_INTERVALS_ANNUALIZATION_FORBIDDEN"

    # Irregular basis forbids annualization
    sampling_irreg = SamplingAssumptions(
        basis="irregular_event_series",
        observation_count=len(returns),
    )
    irreg_res = compute_risk_adjusted_ratios(returns, sampling=sampling_irreg, min_ratio_observations=4)
    assert irreg_res.annualized_sharpe_ratio.status == "unavailable"
    assert irreg_res.annualized_sharpe_ratio.warning == "IRREGULAR_SAMPLING_ANNUALIZATION_FORBIDDEN"

    # Zero variance & zero downside
    flat_res = compute_risk_adjusted_ratios(
        [Decimal("0.01"), Decimal("0.01"), Decimal("0.01")],
        sampling=sampling_reg,
        min_ratio_observations=3,
    )
    assert flat_res.sharpe_ratio.status == "unavailable"
    assert flat_res.sharpe_ratio.warning == "ZERO_VARIANCE"
    assert flat_res.sortino_ratio.status == "unavailable"
    assert flat_res.sortino_ratio.warning == "ZERO_DOWNSIDE_DEVIATION"

    # Too few observations (< 2)
    one_res = compute_risk_adjusted_ratios([Decimal("0.01")], sampling=sampling_reg)
    assert one_res.return_volatility.status == "unavailable"


# ---------------------------------------------------------------------------
# Capital, turnover, and quote-equivalent inventory exposure
# ---------------------------------------------------------------------------


def test_capital_metrics_and_turnover() -> None:
    assert compute_turnover(total_executed_notional=Decimal("5000"), mean_equity=Decimal("1000"), currency="USDT").value == Decimal("5")
    assert compute_turnover(total_executed_notional=Decimal("5000"), mean_equity=None, currency="USDT").status == "unavailable"
    assert compute_turnover(total_executed_notional=Decimal("5000"), mean_equity=Decimal("0"), currency="USDT").status == "unavailable"

    assert compute_peak_capital_requirement(None, currency="USDT").warning == "TIME_RESOLVED_EXPOSURE_UNAVAILABLE"
    assert compute_peak_capital_requirement([], currency="USDT").status == "unavailable"
    assert compute_peak_capital_requirement([Decimal("100"), Decimal("450"), Decimal("200")], currency="USDT").value == Decimal("450")

    assert compute_capital_utilization(None).warning == "TIME_RESOLVED_EXPOSURE_UNAVAILABLE"
    util = compute_capital_utilization([(Decimal("200"), Decimal("1000")), (Decimal("500"), Decimal("1000"))])
    assert util.value == Decimal("0.35")
    assert compute_capital_utilization([(Decimal("100"), Decimal("0"))]).status == "unavailable"


def test_quote_equivalent_exposure_strict_venue_marks() -> None:
    balances = {
        ("binance", "USDT"): Decimal("1000"),
        ("binance", "BTC"): Decimal("0.1"),
        ("kraken", "ETH"): Decimal("2"),
    }
    marks = {
        ("binance", "BTC/USDT"): (Decimal("60000"), _ts(95)),
        ("kraken", "ETH/USDT"): (Decimal("3000"), _ts(99)),
    }
    ok = compute_quote_equivalent_exposure(
        balances,
        venue_marks=marks,
        quote_currency="USDT",
        at_ts=_ts(100),
        max_age_seconds=Decimal("10"),
    )
    assert ok.status == "available"
    assert ok.value == Decimal("13000")

    # Missing venue mark must NOT fall back across venues
    wrong_venue_marks = {
        ("binance", "BTC/USDT"): (Decimal("60000"), _ts(95)),
        ("binance", "ETH/USDT"): (Decimal("3000"), _ts(99)),
    }
    miss = compute_quote_equivalent_exposure(
        balances,
        venue_marks=wrong_venue_marks,
        quote_currency="USDT",
        at_ts=_ts(100),
        max_age_seconds=Decimal("10"),
    )
    assert miss.status == "unavailable"
    assert miss.warning == "MISSING_VENUE_MARK:kraken:ETH/USDT"

    # Stale mark
    stale = compute_quote_equivalent_exposure(
        balances,
        venue_marks=marks,
        quote_currency="USDT",
        at_ts=_ts(120),
        max_age_seconds=Decimal("10"),
    )
    assert stale.status == "unavailable"
    assert stale.warning == "STALE_VENUE_MARK:binance:BTC/USDT"

    # Future mark
    future_marks = {
        ("binance", "BTC/USDT"): (Decimal("60000"), _ts(101)),
        ("kraken", "ETH/USDT"): (Decimal("3000"), _ts(99)),
    }
    fut = compute_quote_equivalent_exposure(
        balances,
        venue_marks=future_marks,
        quote_currency="USDT",
        at_ts=_ts(100),
        max_age_seconds=Decimal("10"),
    )
    assert fut.status == "unavailable"
    assert fut.warning == "INVALID_OR_FUTURE_VENUE_MARK:binance:BTC/USDT"


# ---------------------------------------------------------------------------
# Walk-forward robustness
# ---------------------------------------------------------------------------


def test_walk_forward_robustness_exact_degradation_and_warnings() -> None:
    windows = [
        {
            "window_index": 0,
            "in_sample_return_percent": Decimal("0"),
            "out_of_sample_return_percent": Decimal("-2"),
            "train_duration_seconds": 3600,
            "test_duration_seconds": 1800,
            "oos_trade_count": 12,
        },
        {
            "window_index": 1,
            "in_sample_return_percent": Decimal("-1"),
            "out_of_sample_return_percent": Decimal("1"),
            "train_duration_seconds": 7200,
            "test_duration_seconds": 1800,
            "oos_trade_count": 10,
        },
        {
            "window_index": 2,
            "in_sample_return_percent": Decimal("4"),
            "out_of_sample_return_percent": Decimal("2"),
            "train_duration_seconds": 10800,
            "test_duration_seconds": 1800,
            "oos_trade_count": 10,
        },
        {
            "window_index": 3,
            "in_sample_return_percent": None,
            "out_of_sample_return_percent": Decimal("5"),
            "train_duration_seconds": 14400,
            "test_duration_seconds": 1800,
            "oos_trade_count": 0,
        },
    ]
    summary = compute_walk_forward_robustness(
        mode="anchored",
        windows=windows,
        min_sample_trades=30,
    )
    assert summary.weighting == "equal_window"
    assert summary.total_windows == 4
    assert summary.valid_window_count == 3
    assert summary.excluded_window_count == 1
    assert summary.aggregate_oos_trades == 32
    assert summary.sufficient_sample is True
    assert "TRAIN_TEST_DURATION_MISMATCH" in summary.warnings
    assert "ANCHORED_DURATION_GROWTH" in summary.warnings

    # degradations: [2, -2, 2] -> sorted [-2, 2, 2]
    assert summary.mean_degradation_pp.value == Decimal("2") / Decimal("3")
    assert summary.median_degradation_pp.value == Decimal("2")
    # linear-interpolated Q1 at pos=0.5 -> 0, Q3 at pos=1.5 -> 2 -> IQR = 2
    assert summary.iqr_degradation_pp.value == Decimal("2")
    # oos returns: [-2, 1, 2] -> mean = 1/3, median = 1, profitable = 2/3
    assert summary.mean_oos_return_percent.value == Decimal("1") / Decimal("3")
    assert summary.median_oos_return_percent.value == Decimal("1")
    assert summary.pct_profitable_oos_windows.value == Decimal("2") / Decimal("3")
    assert summary.window_summaries[3].degradation_pp.status == "unavailable"


def test_walk_forward_robustness_insufficient_sample_and_empty() -> None:
    res = compute_walk_forward_robustness(
        mode="rolling",
        windows=[
            {
                "window_index": 0,
                "in_sample_return_percent": Decimal("2"),
                "out_of_sample_return_percent": Decimal("1"),
                "train_duration_seconds": 1800,
                "test_duration_seconds": 1800,
                "oos_trade_count": 5,
            }
        ],
        min_sample_trades=30,
    )
    assert res.sufficient_sample is False
    assert res.mean_degradation_pp.status == "insufficient_sample"
    assert res.mean_degradation_pp.value == Decimal("1")
    assert "FEW_VALID_WINDOWS" in res.warnings
    assert "INSUFFICIENT_OOS_SAMPLE" in res.warnings

    empty = compute_walk_forward_robustness(mode="rolling", windows=[])
    assert empty.valid_window_count == 0
    assert empty.mean_degradation_pp.status == "unavailable"


# ---------------------------------------------------------------------------
# Milestone 10.5a corrective review regression tests
# ---------------------------------------------------------------------------


def test_canonical_payload_is_deeply_immutable_and_json_serializable() -> None:
    import json
    from decimal import localcontext
    from types import MappingProxyType

    caller_backtest = {"meta": {"tags": ["a", "b"], "nested": {"limit": Decimal("10")}}}
    caller_validation = {"folds": [{"id": 1}]}
    caller_breakdowns = {"by_venue": {"binance": [Decimal("1.5"), Decimal("2.5")]}}
    caller_matrix = {"turnover": "available"}

    base = _sample_payload()
    payload = CanonicalResearchPayload(
        replay_spec_id=base.replay_spec_id,
        dataset_manifest_sha256=base.dataset_manifest_sha256,
        financial_output_digest=base.financial_output_digest,
        backtest_input_summary=caller_backtest,
        validation_input_summary=caller_validation,
        performance_summary=base.performance_summary,
        execution_summary=base.execution_summary,
        exposure_and_capital_summary=base.exposure_and_capital_summary,
        breakdowns=caller_breakdowns,
        data_availability_matrix=caller_matrix,
        warnings=base.warnings,
    )
    digest_before = payload.canonical_sha256()

    # Mutate caller-provided nested dicts/lists after construction
    caller_backtest["meta"]["tags"].append("mutated")  # type: ignore[attr-defined]
    caller_backtest["meta"]["nested"]["limit"] = Decimal("999")  # type: ignore[index]
    caller_validation["folds"].append({"id": 2})
    caller_breakdowns["by_venue"]["binance"].append(Decimal("99"))
    caller_matrix["turnover"] = "unavailable"

    assert payload.canonical_sha256() == digest_before
    assert payload.backtest_input_summary["meta"]["tags"] == ("a", "b")
    assert payload.backtest_input_summary["meta"]["nested"]["limit"] == Decimal("10")
    assert payload.breakdowns["by_venue"]["binance"] == (Decimal("1.5"), Decimal("2.5"))
    assert payload.data_availability_matrix["turnover"] == "available"

    # Stored mappings and nested mappings/sequences are immutable
    assert isinstance(payload.backtest_input_summary, MappingProxyType)
    assert isinstance(payload.backtest_input_summary["meta"], MappingProxyType)
    assert isinstance(payload.validation_input_summary, MappingProxyType)
    assert isinstance(payload.breakdowns, MappingProxyType)
    assert isinstance(payload.data_availability_matrix, MappingProxyType)

    with pytest.raises(TypeError):
        payload.backtest_input_summary["meta"]["nested"]["limit"] = Decimal("0")  # type: ignore[index]
    with pytest.raises(TypeError):
        payload.breakdowns["by_venue"]["kraken"] = ()  # type: ignore[index]
    with pytest.raises(TypeError):
        payload.data_availability_matrix["slippage"] = "available"  # type: ignore[index]
    with pytest.raises(AttributeError):
        payload.backtest_input_summary["meta"]["tags"].append("x")  # type: ignore[attr-defined]

    # Reject binary float inside nested canonical payload summaries
    with pytest.raises((TypeError, ValidationError)):
        CanonicalResearchPayload(
            backtest_input_summary={"bad": 1.25},
            performance_summary=base.performance_summary,
            execution_summary=base.execution_summary,
            exposure_and_capital_summary=base.exposure_and_capital_summary,
        )

    # JSON serialization remains deterministic and preserves exact Decimals
    dumped = payload.model_dump(mode="json")
    parsed_json = json.loads(payload.model_dump_json())
    assert dumped["backtest_input_summary"]["meta"]["nested"]["limit"] == "10"
    assert parsed_json["breakdowns"]["by_venue"]["binance"] == ["1.5", "2.5"]
    with localcontext() as ctx:
        ctx.prec = 4
        assert payload.canonical_sha256() == digest_before


def test_decimal_canonicalization_is_context_independent() -> None:
    from decimal import localcontext
    from app.analytics.research_models import _canonical_decimal_str

    base = _sample_payload()
    high_1 = Decimal("1." + "0" * 32 + "1")
    high_2 = Decimal("1." + "0" * 32 + "2")

    with localcontext() as ctx:
        ctx.prec = 4
        assert _canonical_decimal_str(high_1) == "1." + "0" * 32 + "1"
        assert _canonical_decimal_str(high_2) == "1." + "0" * 32 + "2"
        assert _canonical_decimal_str(high_1) != _canonical_decimal_str(high_2)
        assert _canonical_decimal_str(Decimal("1.0")) == _canonical_decimal_str(Decimal("1.00"))
        assert _canonical_decimal_str(Decimal("-0.000")) == "0"
        assert _canonical_decimal_str(Decimal("1E+3")) == "1000"
        assert _canonical_decimal_str(Decimal("0.000100")) == "0.0001"

    p1 = CanonicalResearchPayload(
        backtest_input_summary={"v": high_1},
        performance_summary=base.performance_summary,
        execution_summary=base.execution_summary,
        exposure_and_capital_summary=base.exposure_and_capital_summary,
    )
    p2 = CanonicalResearchPayload(
        backtest_input_summary={"v": high_2},
        performance_summary=base.performance_summary,
        execution_summary=base.execution_summary,
        exposure_and_capital_summary=base.exposure_and_capital_summary,
    )
    assert p1.canonical_sha256() != p2.canonical_sha256()


def test_drawdown_recovery_attribution_with_separate_longest_duration() -> None:
    # DD1: 100 -> 50 -> 100 (magnitude 50, duration 30s, recovered at t=30)
    # DD2: 100 -> 90 -> 110 (magnitude 10, duration 120s, recovered at t=150)
    recovered_curve = [
        (_ts(0), Decimal("100")),
        (_ts(10), Decimal("50")),
        (_ts(30), Decimal("100")),
        (_ts(40), Decimal("90")),
        (_ts(150), Decimal("110")),
    ]
    dd = compute_drawdown_summary(recovered_curve, currency="USDT")
    assert dd.max_drawdown.value == Decimal("50")
    assert dd.max_drawdown_percent.value == Decimal("50")
    assert dd.peak_timestamp_utc == _ts(0)
    assert dd.trough_timestamp_utc == _ts(10)
    assert dd.recovery_timestamp_utc == _ts(30)
    assert dd.max_drawdown_duration_seconds.value == Decimal("120")
    assert dd.is_unrecovered is False

    # DD2 still unrecovered at end of curve (magnitude 10, tail duration 100s)
    unrecovered_tail = [
        (_ts(0), Decimal("100")),
        (_ts(10), Decimal("50")),
        (_ts(30), Decimal("100")),
        (_ts(40), Decimal("90")),
        (_ts(130), Decimal("95")),
    ]
    dd2 = compute_drawdown_summary(unrecovered_tail, currency="USDT")
    assert dd2.max_drawdown.value == Decimal("50")
    assert dd2.recovery_timestamp_utc == _ts(30)
    assert dd2.max_drawdown_duration_seconds.value == Decimal("100")
    assert dd2.max_drawdown_duration_seconds.warning == "UNRECOVERED_DRAWDOWN"
    assert dd2.is_unrecovered is True


def test_compute_equity_returns_boundary_cases() -> None:
    # Exact one-period step
    rets, missing = compute_equity_returns(
        [(_ts(0), Decimal("100")), (_ts(60), Decimal("110"))],
        period_seconds=60,
    )
    assert rets == (Decimal("0.1"),)
    assert missing == 0

    # Exact multi-period gap (t=0 -> t=180 misses t=60 and t=120 => 2)
    rets, missing = compute_equity_returns(
        [(_ts(0), Decimal("100")), (_ts(180), Decimal("120"))],
        period_seconds=60,
    )
    assert rets == ()
    assert missing == 2

    # Non-integral multiple gap (t=0 -> t=150 misses t=60 and t=120 => 2)
    rets, missing = compute_equity_returns(
        [(_ts(0), Decimal("100")), (_ts(150), Decimal("120"))],
        period_seconds=60,
    )
    assert rets == ()
    assert missing == 2

    # Shorter-than-period gap
    rets, missing = compute_equity_returns(
        [(_ts(0), Decimal("100")), (_ts(30), Decimal("105"))],
        period_seconds=60,
    )
    assert rets == ()
    assert missing == 1

    # Duplicate timestamp
    rets, missing = compute_equity_returns(
        [(_ts(0), Decimal("100")), (_ts(0), Decimal("105"))],
        period_seconds=60,
    )
    assert rets == ()
    assert missing == 1

    # Missing/non-positive prior equity
    rets, missing = compute_equity_returns(
        [(_ts(0), Decimal("0")), (_ts(60), Decimal("105"))],
        period_seconds=60,
    )
    assert rets == ()
    assert missing == 1

    # Invalid period_seconds
    with pytest.raises(ValueError):
        compute_equity_returns([], period_seconds=True)  # type: ignore[arg-type]


def test_exact_timestamp_microsecond_arithmetic() -> None:
    from app.analytics.research_metrics import _timedelta_to_exact_decimal_seconds

    t0 = _ts(0)
    t1 = t0 + timedelta(seconds=10, microseconds=1)
    assert _timedelta_to_exact_decimal_seconds(t1 - t0) == Decimal("10.000001")

    marks = {("binance", "BTC/USDT"): (Decimal("50000"), t0)}
    # Age is 10.000001s > max_age 10s => stale (exact, no float rounding)
    res = compute_quote_equivalent_exposure(
        {("binance", "BTC"): Decimal("1")},
        venue_marks=marks,
        quote_currency="USDT",
        at_ts=t1,
        max_age_seconds=Decimal("10"),
    )
    assert res.status == "unavailable"
    assert res.warning == "STALE_VENUE_MARK:binance:BTC/USDT"


def test_walk_forward_strict_input_validation() -> None:
    valid = {
        "window_index": 0,
        "in_sample_return_percent": Decimal("2"),
        "out_of_sample_return_percent": Decimal("1"),
        "train_duration_seconds": 1800,
        "test_duration_seconds": 1800,
        "oos_trade_count": 5,
    }

    bad_cases = [
        {**valid, "window_index": True},
        {**valid, "window_index": 1.0},
        {**valid, "window_index": -1},
        {**valid, "train_duration_seconds": False},
        {**valid, "train_duration_seconds": 1800.5},
        {**valid, "train_duration_seconds": -10},
        {**valid, "test_duration_seconds": 1800.0},
        {**valid, "oos_trade_count": True},
        {**valid, "oos_trade_count": -1},
        {**valid, "sufficient_sample": 1},
        {**valid, "sufficient_sample": "true"},
        {**valid, "in_sample_return_percent": 1.5},
        {k: v for k, v in valid.items() if k != "oos_trade_count"},
        {k: v for k, v in valid.items() if k != "in_sample_return_percent"},
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            compute_walk_forward_robustness(mode="rolling", windows=[bad])


def test_embedded_frozen_pydantic_model_cannot_retain_mutable_state() -> None:
    import json
    from types import MappingProxyType
    from pydantic import BaseModel, ConfigDict

    class FrozenWithMutables(BaseModel):
        model_config = ConfigDict(frozen=True)
        meta: dict[str, object]
        items: list[Decimal]

    class UnfrozenModel(BaseModel):
        label: str

    class FrozenWithFloat(BaseModel):
        model_config = ConfigDict(frozen=True)
        ratio: float

    base = _sample_payload()
    embedded = FrozenWithMutables(
        meta={"venue": "binance", "tags": ["spot"]},
        items=[Decimal("1.25"), Decimal("2.50")],
    )
    metric_model = _metric_ok("42.5", "USDT", "embedded_metric")

    payload = CanonicalResearchPayload(
        replay_spec_id=base.replay_spec_id,
        dataset_manifest_sha256=base.dataset_manifest_sha256,
        financial_output_digest=base.financial_output_digest,
        backtest_input_summary={
            "embedded": embedded,
            "metric": metric_model,
            "scalar_none": None,
            "scalar_str": "ok",
            "scalar_bytes": b"\x01\x02",
            "scalar_int": 7,
            "scalar_bool": True,
            "scalar_dec": Decimal("3.14"),
            "scalar_ts": _ts(10),
        },
        performance_summary=base.performance_summary,
        execution_summary=base.execution_summary,
        exposure_and_capital_summary=base.exposure_and_capital_summary,
    )
    report = ResearchReport.build(
        payload=payload,
        provenance=OperationalProvenance(generated_at_utc=_ts(0)),
    )
    digest_before = report.report_sha256

    # Mutate nested containers on the caller's original frozen model
    embedded.meta["venue"] = "kraken"
    embedded.meta["tags"].append("mutated")  # type: ignore[union-attr]
    embedded.items.append(Decimal("999"))

    # Payload and report digest remain completely unchanged
    assert payload.canonical_sha256() == digest_before
    stored = payload.backtest_input_summary["embedded"]
    assert isinstance(stored, MappingProxyType)
    assert isinstance(stored["meta"], MappingProxyType)
    assert stored["meta"]["venue"] == "binance"
    assert stored["meta"]["tags"] == ("spot",)
    assert stored["items"] == (Decimal("1.25"), Decimal("2.50"))

    # Mutation through the stored representation is impossible
    with pytest.raises(TypeError):
        stored["meta"]["venue"] = "coinbase"  # type: ignore[index]
    with pytest.raises(AttributeError):
        stored["items"].append(Decimal("0"))  # type: ignore[attr-defined]

    # JSON serialization stays deterministic and matches exact decimals
    parsed = json.loads(payload.model_dump_json())
    assert parsed["backtest_input_summary"]["embedded"]["meta"]["venue"] == "binance"
    assert parsed["backtest_input_summary"]["embedded"]["items"] == ["1.25", "2.5"]
    assert parsed["backtest_input_summary"]["metric"]["value"] == "42.5"

    # Unfrozen model and frozen model containing binary float are rejected
    with pytest.raises((TypeError, ValidationError)):
        CanonicalResearchPayload(
            backtest_input_summary={"bad": UnfrozenModel(label="x")},
            performance_summary=base.performance_summary,
            execution_summary=base.execution_summary,
            exposure_and_capital_summary=base.exposure_and_capital_summary,
        )

    with pytest.raises((TypeError, ValidationError)):
        CanonicalResearchPayload(
            backtest_input_summary={"bad": FrozenWithFloat(ratio=0.5)},
            performance_summary=base.performance_summary,
            execution_summary=base.execution_summary,
            exposure_and_capital_summary=base.exposure_and_capital_summary,
        )
