"""Integration tests for ResearchAnalyticsService (Milestone 10.5b)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType

import pytest

from app.analytics import (
    AnalyticsDataError,
    OperationalProvenance,
    PortfolioProfitabilityReport,
    ResearchAnalyticsService,
    TradeOutcome,
)
from app.backtesting.models import (
    BacktestConfig,
    BacktestMetrics,
    BacktestResult,
    EquityPoint,
    FeeConversionRecord,
)
from app.replay.config import SyncConfig
from app.replay.engine import ReplayRunResult
from app.risk.policy import RiskPolicy
from app.trading.config import PaperTradingConfig

UTC = timezone.utc


def _ts(offset_s: int = 0) -> datetime:
    return datetime(2026, 2, 1, 0, 0, 0, tzinfo=UTC) + timedelta(seconds=offset_s)


def _make_backtest_result(
    *,
    quote_currency: str = "USDT",
    manifest_sha: str = "a" * 64,
    initial_equity: str = "10000",
    final_equity: str = "10200",
    gross_pnl: str = "220",
    total_fees: str = "20",
    net_pnl: str = "200",
    realized_pnl: str = "180",
    executions_attempted: int = 10,
    executions_persisted: int = 8,
    executions_rejected: int = 2,
    fee_truncated: bool = False,
    rej_truncated: bool = False,
    equity_curve: tuple[EquityPoint, ...] | None = None,
    fee_records: tuple[FeeConversionRecord, ...] | None = None,
    db_path: str = "/tmp/run-a/replay.db",
) -> BacktestResult:
    cfg = BacktestConfig(
        dataset_id="ds-001",
        dataset_manifest_sha256=manifest_sha,
        strategy_kind="cross_exchange",
        exchanges=("binance", "kraken"),
        symbols=("BTC/USDT",),
        start_utc=_ts(0),
        end_utc=_ts(300),
        initial_balances={
            "binance": {quote_currency: Decimal("5000")},
            "kraken": {quote_currency: Decimal("5000")},
        },
        trade_quote_amount=Decimal("1000"),
        min_profit_percent=Decimal("0.30"),
        quote_currency=quote_currency,
        sync=SyncConfig(max_book_age_seconds=Decimal("5"), max_venue_skew_ms=2000),
        risk_policy=RiskPolicy(
            max_trade_notional=Decimal("2000"),
            max_open_exposure=Decimal("10000"),
            max_daily_loss=Decimal("500"),
            min_net_profit=Decimal("1"),
            min_net_return_percent=Decimal("0.05"),
            currency=quote_currency,
        ),
        paper_config=PaperTradingConfig(),
    )
    rr = ReplayRunResult(
        status="completed",
        replay_spec_id="spec-001",
        run_id="run-001",
        events_processed=100,
        executions_attempted=executions_attempted,
        executions_persisted=executions_persisted,
        executions_rejected=executions_rejected,
        ambiguity_count=0,
        late_dropped_events=0,
        dropped_unsynced_deltas=0,
        financial_output_digest="b" * 64,
        db_path=Path(db_path),
        rejection_reasons_truncated=rej_truncated,
    )
    init_eq = Decimal(initial_equity)
    net_ret = (Decimal(net_pnl) / init_eq) * Decimal("100") if init_eq > Decimal("0") else Decimal("0")
    metrics = BacktestMetrics(
        currency=quote_currency,
        initial_equity=init_eq,
        final_equity=Decimal(final_equity),
        gross_pnl=Decimal(gross_pnl),
        total_fees=Decimal(total_fees),
        net_pnl=Decimal(net_pnl),
        realized_pnl=Decimal(realized_pnl),
        unrealized_pnl=Decimal(net_pnl) - Decimal(realized_pnl),
        net_return_percent=net_ret,
        max_drawdown=Decimal("50"),
        max_drawdown_percent=Decimal("0.5"),
        trade_count=executions_persisted,
        winning_trades=0,
        losing_trades=0,
        rejected_opportunities=executions_rejected,
    )
    curve = (
        equity_curve
        if equity_curve is not None
        else (
            EquityPoint(timestamp_utc=_ts(0), equity=Decimal("10000"), drawdown=Decimal("0"), drawdown_percent=Decimal("0"), realized_pnl=Decimal("0")),
            EquityPoint(timestamp_utc=_ts(60), equity=Decimal("10100"), drawdown=Decimal("0"), drawdown_percent=Decimal("0"), realized_pnl=Decimal("90")),
            EquityPoint(timestamp_utc=_ts(120), equity=Decimal("10050"), drawdown=Decimal("50"), drawdown_percent=Decimal("0.495"), realized_pnl=Decimal("90")),
            EquityPoint(timestamp_utc=_ts(180), equity=Decimal("10200"), drawdown=Decimal("0"), drawdown_percent=Decimal("0"), realized_pnl=Decimal("180")),
        )
    )
    records = (
        fee_records
        if fee_records is not None
        else (
            FeeConversionRecord(
                execution_id="exec-1",
                fill_id="fill-1",
                exchange_id="binance",
                fee_currency="BTC",
                fee_amount=Decimal("0.0002"),
                conversion_pair="BTC/USDT",
                conversion_price=Decimal("50000"),
                fee_in_quote=Decimal("10"),
                source="fill_execution_price",
                timestamp_utc=_ts(60),
            ),
            FeeConversionRecord(
                execution_id="exec-2",
                fill_id="fill-2",
                exchange_id="kraken",
                fee_currency=quote_currency,
                fee_amount=Decimal("10"),
                conversion_pair=None,
                conversion_price=Decimal("1"),
                fee_in_quote=Decimal("10"),
                source="quote_currency",
                timestamp_utc=_ts(120),
            ),
        )
    )
    return BacktestResult(
        config=cfg,
        replay_result=rr,
        metrics=metrics,
        equity_curve=curve,
        executions_count=executions_persisted,
        financial_output_digest="b" * 64,
        fee_conversion_records=records,
        fee_conversion_record_count=len(records),
        fee_conversion_records_truncated=fee_truncated,
    )


def _make_profitability_report(realized_by_ccy: dict[str, Decimal]) -> PortfolioProfitabilityReport:
    return PortfolioProfitabilityReport(
        portfolio_id="pf-001",
        schema_version=1,
        period_start=None,
        period_end=None,
        realized_pnl_by_currency=MappingProxyType(realized_by_ccy),
        fees_by_currency=MappingProxyType({"USDT": Decimal("20"), "BTC": Decimal("0.0002")}),
        buy_fees_by_currency=MappingProxyType({"BTC": Decimal("0.0002")}),
        sell_fees_by_currency=MappingProxyType({"USDT": Decimal("20")}),
    )


def test_end_to_end_report_without_trade_attribution_keeps_restricted_metrics_unavailable() -> None:
    svc = ResearchAnalyticsService()
    bt = _make_backtest_result(fee_truncated=True, rej_truncated=True)
    pf = _make_profitability_report({"USDT": Decimal("180"), "USDC": Decimal("12")})
    expected = {"exec-1": (Decimal("25"), "USDT"), "exec-2": (Decimal("10"), "USDC")}

    report = svc.build_report(
        backtest_result=bt,
        profitability_report=pf,
        expected_profit_by_execution=expected,
        cumulative_executed_notional=Decimal("20000"),
        provenance=OperationalProvenance(generated_at_utc=_ts(500), source_db_path="/tmp/host/replay.db"),
    )
    p = report.payload
    assert p.performance_summary.net_pnl_mark_to_market.value == Decimal("200")
    assert p.performance_summary.gross_pnl.value == Decimal("220")
    # Never sums USDT + USDC from profitability_report
    assert p.performance_summary.realized_pnl.value == Decimal("180")
    assert p.performance_summary.completed_trade_stats is None
    assert p.data_availability_matrix["completed_trade_stats"] == "unavailable"
    assert "COMPLETED_TRADE_ATTRIBUTION_UNAVAILABLE" in report.warnings

    # Execution quality & incomparable expected vs realized
    assert p.execution_summary.success_rate.value == Decimal("0.8")
    assert p.execution_summary.rejection_rate.value == Decimal("0.2")
    assert p.execution_summary.realized_vs_expected_profitability.status == "unavailable"
    assert p.execution_summary.realized_vs_expected_profitability.value is None
    assert p.execution_summary.realized_vs_expected_profitability.warning == "INCOMPARABLE_ACCOUNTING_BASIS"
    assert p.breakdowns["expected_profit_by_execution"]["exec-1"]["evaluated_net_profit"] == Decimal("25")
    assert p.breakdowns["expected_profit_by_execution"]["exec-2"]["currency"] == "USDC"

    # Slippage, peak capital, capital utilization, and fee-conversion reuse safeguards
    assert p.execution_summary.slippage.status == "unavailable"
    assert p.execution_summary.fee_conversion_records_truncated is True
    assert p.execution_summary.rejection_reasons_truncated is True
    assert "FEE_CONVERSION_RECORDS_TRUNCATED" in report.warnings
    assert "REJECTION_REASONS_TRUNCATED" in report.warnings
    assert p.exposure_and_capital_summary.peak_capital_requirement.status == "unavailable"
    assert p.exposure_and_capital_summary.peak_capital_requirement.warning == "TIME_RESOLVED_EXPOSURE_UNAVAILABLE"
    assert p.exposure_and_capital_summary.capital_utilization.status == "unavailable"
    assert p.exposure_and_capital_summary.turnover.status == "available"
    assert p.breakdowns["fee_conversion_summary"]["reused_for_inventory_valuation"] is False


def test_completed_trade_statistics_and_venue_specific_exposure() -> None:
    svc = ResearchAnalyticsService()
    bt = _make_backtest_result()
    trades = [
        TradeOutcome(trade_id="t1", symbol="BTC/USDT", quote_currency="USDT", net_pnl=Decimal("60"), attribution_method="explicit"),
        TradeOutcome(trade_id="t2", symbol="BTC/USDT", quote_currency="USDT", net_pnl=Decimal("-20"), attribution_method="explicit"),
    ]
    balances = {("binance", "USDT"): Decimal("1000"), ("binance", "BTC"): Decimal("0.1")}
    marks = {("binance", "BTC/USDT"): (Decimal("60000"), _ts(178))}

    report = svc.build_report(
        backtest_result=bt,
        completed_trades=trades,
        balances_by_venue=balances,
        venue_marks=marks,
        valuation_timestamp_utc=_ts(180),
        max_mark_age_seconds=Decimal("5"),
        time_resolved_exposure=[Decimal("1200"), Decimal("2500"), Decimal("800")],
        exposure_and_equity=[(Decimal("2000"), Decimal("10000")), (Decimal("3000"), Decimal("10000"))],
        min_sample_trades=30,
    )
    ct = report.payload.performance_summary.completed_trade_stats
    assert ct is not None
    assert ct.trade_count == 2
    assert ct.win_rate.status == "insufficient_sample"
    assert ct.win_rate.value == Decimal("0.5")
    assert ct.profit_factor.value == Decimal("3")
    assert ct.expectancy.value == Decimal("20")
    assert report.payload.exposure_and_capital_summary.quote_equivalent_inventory_exposure.value == Decimal("7000")
    assert report.payload.exposure_and_capital_summary.peak_capital_requirement.value == Decimal("2500")
    assert report.payload.exposure_and_capital_summary.capital_utilization.value == Decimal("0.25")

    # Fee-conversion marks must NOT be reused when contemporaneous venue mark is missing
    missing_mark = svc.build_report(
        backtest_result=bt,
        balances_by_venue=balances,
        venue_marks=None,
        valuation_timestamp_utc=_ts(180),
        max_mark_age_seconds=Decimal("5"),
    )
    exp = missing_mark.payload.exposure_and_capital_summary.quote_equivalent_inventory_exposure
    assert exp.status == "unavailable"
    assert exp.warning == "MISSING_VENUE_MARK:binance:BTC/USDT"


def test_digest_determinism_and_provenance_isolation() -> None:
    svc = ResearchAnalyticsService()
    bt_a = _make_backtest_result(db_path="/host-a/replay.db")
    bt_b = _make_backtest_result(db_path="/host-b/other/replay.db")
    bt_changed = _make_backtest_result(net_pnl="250", final_equity="10250", gross_pnl="270")

    r1 = svc.build_report(
        backtest_result=bt_a,
        provenance=OperationalProvenance(
            generated_at_utc=_ts(100),
            distinct_read_transactions=1,
            source_db_path="/host-a/replay.db",
        ),
    )
    r2 = svc.build_report(
        backtest_result=bt_b,
        provenance=OperationalProvenance(
            generated_at_utc=_ts(9999),
            distinct_read_transactions=5,
            source_db_path="/host-b/replay.db",
        ),
    )
    r_changed = svc.build_report(
        backtest_result=bt_changed,
        provenance=OperationalProvenance(generated_at_utc=_ts(100)),
    )

    assert r1.report_sha256 == r2.report_sha256
    assert r1.report_sha256 != r_changed.report_sha256


def test_validation_rejects_invalid_and_mismatched_inputs() -> None:
    svc = ResearchAnalyticsService()
    bt = _make_backtest_result()

    with pytest.raises(AnalyticsDataError, match="MISSING_RESEARCH_INPUTS"):
        svc.build_report()

    with pytest.raises(AnalyticsDataError, match="CURRENCY_MISMATCH"):
        svc.build_report(backtest_result=bt, quote_currency="USDC")

    with pytest.raises(AnalyticsDataError, match="INCONSISTENT_PROVENANCE"):
        svc.build_report(backtest_result=bt, dataset_manifest_sha256="f" * 64)

    with pytest.raises(AnalyticsDataError, match="INVALID_SAMPLING_ASSUMPTIONS"):
        svc.build_report(
            backtest_result=bt,
            sampling_basis="irregular_event_series",
            annualization_factor=Decimal("365"),
        )

    with pytest.raises(AnalyticsDataError, match="CURRENCY_MISMATCH"):
        svc.build_report(
            backtest_result=bt,
            completed_trades=[
                TradeOutcome(trade_id="t1", symbol="BTC/USDC", quote_currency="USDC", net_pnl=Decimal("1"), attribution_method="x")
            ],
        )

    with pytest.raises(AnalyticsDataError, match="INVALID_EXPOSURE_INPUT"):
        svc.build_report(backtest_result=bt, cumulative_executed_notional=Decimal("-10"))


def test_source_objects_are_not_mutated() -> None:
    svc = ResearchAnalyticsService()
    bt = _make_backtest_result()
    trades = [
        TradeOutcome(trade_id="t1", symbol="BTC/USDT", quote_currency="USDT", net_pnl=Decimal("10"), attribution_method="x")
    ]
    balances = {("binance", "USDT"): Decimal("1000")}
    expected = {"exec-1": (Decimal("12"), "USDT")}
    before_balances = dict(balances)
    before_expected = dict(expected)

    svc.build_report(
        backtest_result=bt,
        completed_trades=trades,
        balances_by_venue=balances,
        expected_profit_by_execution=expected,
        valuation_timestamp_utc=_ts(180),
    )
    assert balances == before_balances
    assert expected == before_expected


def test_sampling_assumptions_validated_even_with_empty_or_single_point_equity_curve() -> None:
    svc = ResearchAnalyticsService()
    empty_bt = _make_backtest_result(equity_curve=())
    single_bt = _make_backtest_result(
        equity_curve=(
            EquityPoint(
                timestamp_utc=_ts(0),
                equity=Decimal("10000"),
                drawdown=Decimal("0"),
                drawdown_percent=Decimal("0"),
                realized_pnl=Decimal("0"),
            ),
        )
    )
    pf = _make_profitability_report({"USDT": Decimal("0")})

    invalid_kwargs: list[dict[str, object]] = [
        {"sampling_basis": "unknown_basis"},
        {"sampling_basis": "regular_time_series"},  # missing period_seconds
        {"sampling_basis": "regular_time_series", "period_seconds": 0},
        {"sampling_basis": "regular_time_series", "period_seconds": True},
        {"sampling_basis": "irregular_event_series", "annualization_factor": Decimal("365")},
        {"sampling_basis": "per_completed_trade", "annualization_factor": Decimal("252")},
        {"sampling_basis": "regular_time_series", "period_seconds": 60, "annualization_factor": Decimal("0")},
        {"sampling_basis": "regular_time_series", "period_seconds": 60, "annualization_factor": Decimal("-1")},
        {"risk_free_rate_per_period": 0.001},
        {"risk_free_rate_per_period": Decimal("NaN")},
        {"mar_per_period": 0.0},
        {"mar_per_period": Decimal("Infinity")},
        {"min_ratio_observations": 1},
        {"min_ratio_observations": True},
    ]

    for bt in (empty_bt, single_bt):
        for bad in invalid_kwargs:
            with pytest.raises(AnalyticsDataError):
                svc.build_report(backtest_result=bt, **bad)  # type: ignore[arg-type]

    # Also rejected when no backtest_result / equity curve is provided at all
    for bad in invalid_kwargs:
        with pytest.raises(AnalyticsDataError):
            svc.build_report(profitability_report=pf, quote_currency="USDT", **bad)  # type: ignore[arg-type]
