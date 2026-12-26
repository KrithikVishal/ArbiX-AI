"""Read-only, library-only Research Analytics service (Milestone 10.5b).

Contract: docs/milestone-10.5-research-analytics-architecture.md (commit 4524853).

Guarantees:
- Zero hidden database access, zero implicit filesystem reads, zero global mutable state.
- Never mutates caller-supplied objects.
- Reuses Milestone 10.5a pure exact-Decimal metrics and existing validated models verbatim.
- Strictly separates execution-level / fill-level ``realized_pnl_adjustment`` entries from
  completed round-trip trade outcomes.
- Never subtracts ``RiskAssessment.evaluated_net_profit`` from ``realized_pnl_adjustment``
  (keeps them as separate labeled data; combined comparison is ``unavailable`` with
  ``INCOMPARABLE_ACCOUNTING_BASIS``).
- Never derives slippage without decision-time reference prices.
- Never substitutes initial equity or cumulative turnover for peak simultaneous capital.
- Never reuses fee-conversion marks for quote-equivalent inventory valuation.
- Separates deterministic ``CanonicalResearchPayload`` (hashed by ``report_sha256``) from
  nondeterministic ``OperationalProvenance`` (excluded from ``report_sha256``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from decimal import Decimal

from app.analytics.exceptions import AnalyticsDataError
from app.analytics.models import ExecutionPerformanceReport, PortfolioProfitabilityReport
from app.analytics.research_metrics import (
    _timedelta_to_exact_decimal_seconds,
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
    DEFAULT_MIN_RATIO_OBSERVATIONS,
    DEFAULT_MIN_SAMPLE_TRADES,
    AnnotatedMetric,
    CanonicalResearchPayload,
    ExposureAndCapitalSummary,
    MetricStatus,
    OperationalProvenance,
    ResearchExecutionSummary,
    ResearchPerformanceSummary,
    ResearchReport,
    RobustnessSummary,
    SamplingAssumptions,
    SamplingBasis,
    TradeOutcome,
    to_exact_decimal,
)
from app.backtesting.models import BacktestResult
from app.validation.models import ValidationReport


def _unavailable(
    unit: str,
    formula_id: str,
    warning: str,
    source_refs: tuple[str, ...] = (),
) -> AnnotatedMetric:
    return AnnotatedMetric(
        value=None,
        status="unavailable",
        unit=unit,
        formula_id=formula_id,
        source_refs=source_refs,
        warning=warning,
    )


def _available(
    value: Decimal,
    *,
    unit: str,
    formula_id: str,
    source_refs: tuple[str, ...] = (),
    warning: str | None = None,
) -> AnnotatedMetric:
    return AnnotatedMetric(
        value=value,
        status="available",
        unit=unit,
        formula_id=formula_id,
        source_refs=source_refs,
        warning=warning,
    )


def _exact_whole_seconds(start_utc: datetime, end_utc: datetime, label: str) -> int:
    delta = end_utc - start_utc
    total_us = delta.days * 86_400_000_000 + delta.seconds * 1_000_000 + delta.microseconds
    if total_us < 0:
        raise AnalyticsDataError(
            f"INCOMPATIBLE_RESEARCH_INPUTS: negative duration for {label}."
        )
    if total_us % 1_000_000 != 0:
        raise AnalyticsDataError(
            f"INCOMPATIBLE_RESEARCH_INPUTS: {label} duration must be an exact integer number of seconds."
        )
    return total_us // 1_000_000


def _summarize_backtest_inputs(backtest_result: BacktestResult) -> dict[str, object]:
    cfg = backtest_result.config
    return {
        "dataset_id": cfg.dataset_id,
        "dataset_manifest_sha256": cfg.dataset_manifest_sha256,
        "strategy_kind": cfg.strategy_kind,
        "exchanges": tuple(sorted(ex.lower() for ex in cfg.exchanges)),
        "symbols": tuple(sorted(sym.upper() for sym in cfg.symbols)),
        "start_utc": cfg.start_utc,
        "end_utc": cfg.end_utc,
        "initial_balances": {
            ex.lower(): {ccy.upper(): qty for ccy, qty in sorted(ccys.items())}
            for ex, ccys in sorted(cfg.initial_balances.items())
        },
        "trade_quote_amount": cfg.trade_quote_amount,
        "min_profit_percent": cfg.min_profit_percent,
        "quote_currency": cfg.quote_currency.upper(),
        "availability_mode": cfg.availability_mode,
        "fidelity_tier": cfg.fidelity_tier,
        "l2_gap_policy": cfg.l2_gap_policy,
        "fixed_fee_rate": cfg.fixed_fee_rate,
        "fixed_adverse_slippage_percent": cfg.fixed_adverse_slippage_percent,
        "max_fee_conversion_records": cfg.max_fee_conversion_records,
        "executions_count": backtest_result.executions_count,
        "events_processed": backtest_result.replay_result.events_processed,
        "executions_attempted": backtest_result.replay_result.executions_attempted,
        "executions_persisted": backtest_result.replay_result.executions_persisted,
        "executions_rejected": backtest_result.replay_result.executions_rejected,
    }


def _summarize_fee_conversions(backtest_result: BacktestResult) -> dict[str, object]:
    by_source: dict[str, Decimal] = {}
    for rec in backtest_result.fee_conversion_records:
        by_source[rec.source] = by_source.get(rec.source, Decimal("0")) + rec.fee_in_quote
    return {
        "record_count": backtest_result.fee_conversion_record_count,
        "retained_count": len(backtest_result.fee_conversion_records),
        "truncated": backtest_result.fee_conversion_records_truncated,
        "quote_fee_by_source": dict(sorted(by_source.items())),
        "reused_for_inventory_valuation": False,
    }


def _validate_expected_profit_map(
    expected_profit_by_execution: Mapping[str, tuple[Decimal, str]],
) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for exec_id, entry in sorted(expected_profit_by_execution.items()):
        if not isinstance(exec_id, str) or not exec_id.strip():
            raise AnalyticsDataError(
                "INCOMPATIBLE_RESEARCH_INPUTS: expected_profit_by_execution keys must be non-empty strings."
            )
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise AnalyticsDataError(
                f"INCOMPATIBLE_RESEARCH_INPUTS: expected_profit_by_execution['{exec_id}'] "
                "must be a (Decimal, currency) tuple."
            )
        raw_amount, raw_ccy = entry
        try:
            amount = to_exact_decimal(raw_amount, f"expected_profit[{exec_id}]")
        except ValueError as exc:
            raise AnalyticsDataError(f"INVALID_EXPECTED_PROFIT: {exc}") from exc
        if not isinstance(raw_ccy, str) or not raw_ccy.strip():
            raise AnalyticsDataError(
                f"INVALID_EXPECTED_PROFIT: currency for execution '{exec_id}' must be a non-empty string."
            )
        out[exec_id] = {
            "evaluated_net_profit": amount,
            "currency": raw_ccy.strip().upper(),
            "basis": "whole_opportunity_estimated_net_profit",
        }
    return out


class ResearchAnalyticsService:
    """Stateless orchestrator assembling deterministic Milestone 10.5 ``ResearchReport`` objects."""

    def build_report(
        self,
        *,
        backtest_result: BacktestResult | None = None,
        validation_report: ValidationReport | None = None,
        profitability_report: PortfolioProfitabilityReport | None = None,
        execution_report: ExecutionPerformanceReport | None = None,
        completed_trades: Sequence[TradeOutcome] | None = None,
        quote_currency: str | None = None,
        dataset_manifest_sha256: str | None = None,
        cumulative_executed_notional: Decimal | None = None,
        time_resolved_exposure: Sequence[Decimal] | None = None,
        exposure_and_equity: Sequence[tuple[Decimal, Decimal]] | None = None,
        balances_by_venue: Mapping[tuple[str, str], Decimal] | None = None,
        venue_marks: Mapping[tuple[str, str], tuple[Decimal, datetime]] | None = None,
        valuation_timestamp_utc: datetime | None = None,
        max_mark_age_seconds: Decimal = Decimal("0"),
        expected_profit_by_execution: Mapping[str, tuple[Decimal, str]] | None = None,
        min_sample_trades: int = DEFAULT_MIN_SAMPLE_TRADES,
        min_ratio_observations: int = DEFAULT_MIN_RATIO_OBSERVATIONS,
        sampling_basis: SamplingBasis = "irregular_event_series",
        period_seconds: int | None = None,
        annualization_factor: Decimal | None = None,
        risk_free_rate_per_period: Decimal = Decimal("0"),
        mar_per_period: Decimal = Decimal("0"),
        provenance: OperationalProvenance | None = None,
    ) -> ResearchReport:
        """Assemble and seal a deterministic ``ResearchReport`` from explicit validated inputs."""
        if (
            backtest_result is None
            and validation_report is None
            and profitability_report is None
            and execution_report is None
        ):
            raise AnalyticsDataError(
                "MISSING_RESEARCH_INPUTS: at least one of backtest_result, validation_report, "
                "profitability_report, or execution_report must be provided."
            )

        if isinstance(min_sample_trades, bool) or not isinstance(min_sample_trades, int) or min_sample_trades < 1:
            raise AnalyticsDataError("INCOMPATIBLE_RESEARCH_INPUTS: min_sample_trades must be an integer >= 1.")
        if (
            isinstance(min_ratio_observations, bool)
            or not isinstance(min_ratio_observations, int)
            or min_ratio_observations < 2
        ):
            raise AnalyticsDataError(
                "INCOMPATIBLE_RESEARCH_INPUTS: min_ratio_observations must be an integer >= 2."
            )

        currency = self._resolve_and_validate_currency(
            quote_currency=quote_currency,
            backtest_result=backtest_result,
            validation_report=validation_report,
            completed_trades=completed_trades,
        )
        manifest_sha = self._resolve_and_validate_manifest_sha(
            dataset_manifest_sha256=dataset_manifest_sha256,
            backtest_result=backtest_result,
        )

        # Validate sampling assumptions unconditionally, independent of available equity data.
        if sampling_basis not in ("per_completed_trade", "regular_time_series", "irregular_event_series"):
            raise AnalyticsDataError(
                f"INVALID_SAMPLING_ASSUMPTIONS: unsupported sampling_basis={sampling_basis!r}."
            )
        if period_seconds is not None and (
            isinstance(period_seconds, bool) or not isinstance(period_seconds, int) or period_seconds < 1
        ):
            raise AnalyticsDataError(
                "INVALID_SAMPLING_ASSUMPTIONS: period_seconds must be an integer >= 1 when provided."
            )
        try:
            validated_rf = to_exact_decimal(risk_free_rate_per_period, "risk_free_rate_per_period")
            validated_mar = to_exact_decimal(mar_per_period, "mar_per_period")
            validated_ann = (
                to_exact_decimal(annualization_factor, "annualization_factor")
                if annualization_factor is not None
                else None
            )
            SamplingAssumptions(
                basis=sampling_basis,
                period_seconds=period_seconds,
                annualization_factor=validated_ann,
                risk_free_rate_per_period=validated_rf,
                mar_per_period=validated_mar,
                observation_count=0,
                missing_interval_count=0,
            )
        except ValueError as exc:
            raise AnalyticsDataError(f"INVALID_SAMPLING_ASSUMPTIONS: {exc}") from exc

        warnings: list[str] = []
        availability: dict[str, MetricStatus] = {}
        breakdowns: dict[str, object] = {}

        # --- Performance summary ---
        if backtest_result is not None:
            bt_metrics = backtest_result.metrics
            net_pnl_m = _available(
                bt_metrics.net_pnl,
                unit=currency,
                formula_id="net_pnl_mark_to_market",
                source_refs=("backtest_metrics",),
            )
            gross_pnl_m = _available(
                bt_metrics.gross_pnl,
                unit=currency,
                formula_id="gross_pnl",
                source_refs=("backtest_metrics",),
            )
            net_ret_m = (
                _available(
                    bt_metrics.net_return_percent,
                    unit="%",
                    formula_id="net_return_percent",
                    source_refs=("backtest_metrics",),
                )
                if bt_metrics.initial_equity > Decimal("0")
                else _unavailable("%", "net_return_percent", "NON_POSITIVE_INITIAL_EQUITY", ("backtest_metrics",))
            )
            equity_points = [(p.timestamp_utc, p.equity) for p in backtest_result.equity_curve]
            try:
                drawdown_summary = compute_drawdown_summary(equity_points, currency=currency)
            except ValueError as exc:
                raise AnalyticsDataError(f"INVALID_EQUITY_CURVE: {exc}") from exc
        else:
            net_pnl_m = _unavailable(currency, "net_pnl_mark_to_market", "NO_BACKTEST_RESULT")
            gross_pnl_m = _unavailable(currency, "gross_pnl", "NO_BACKTEST_RESULT")
            net_ret_m = _unavailable("%", "net_return_percent", "NO_BACKTEST_RESULT")
            drawdown_summary = compute_drawdown_summary([], currency=currency)
            equity_points = []

        if profitability_report is not None:
            if currency in profitability_report.realized_pnl_by_currency:
                realized_pnl_m = _available(
                    profitability_report.realized_pnl_by_currency[currency],
                    unit=currency,
                    formula_id="realized_pnl_by_currency",
                    source_refs=("profitability_report",),
                )
            else:
                realized_pnl_m = _unavailable(
                    currency,
                    "realized_pnl_by_currency",
                    f"CURRENCY_NOT_PRESENT:{currency}",
                    ("profitability_report",),
                )
            breakdowns["profitability_realized_pnl_by_currency"] = dict(
                sorted(profitability_report.realized_pnl_by_currency.items())
            )
            breakdowns["profitability_fees_by_currency"] = dict(
                sorted(profitability_report.fees_by_currency.items())
            )
        elif backtest_result is not None:
            realized_pnl_m = _available(
                backtest_result.metrics.realized_pnl,
                unit=currency,
                formula_id="realized_pnl_backtest",
                source_refs=("backtest_metrics",),
            )
        else:
            realized_pnl_m = _unavailable(currency, "realized_pnl", "NO_REALIZED_PNL_SOURCE")

        if completed_trades is not None:
            try:
                completed_trade_stats = compute_completed_trade_statistics(
                    completed_trades,
                    currency=currency,
                    min_sample_trades=min_sample_trades,
                )
            except ValueError as exc:
                raise AnalyticsDataError(f"INVALID_TRADE_OUTCOMES: {exc}") from exc
            availability["completed_trade_stats"] = completed_trade_stats.win_rate.status
        else:
            completed_trade_stats = None
            availability["completed_trade_stats"] = "unavailable"
            warnings.append("COMPLETED_TRADE_ATTRIBUTION_UNAVAILABLE")

        ratio_summary = None
        if len(equity_points) >= 2:
            try:
                returns, missing_intervals = compute_equity_returns(
                    equity_points,
                    period_seconds=period_seconds if sampling_basis == "regular_time_series" else None,
                )
                assumptions = SamplingAssumptions(
                    basis=sampling_basis,
                    period_seconds=period_seconds,
                    annualization_factor=(
                        annualization_factor if sampling_basis == "regular_time_series" else None
                    ),
                    risk_free_rate_per_period=risk_free_rate_per_period,
                    mar_per_period=mar_per_period,
                    observation_count=len(returns),
                    missing_interval_count=missing_intervals,
                )
                ratio_summary = compute_risk_adjusted_ratios(
                    returns,
                    sampling=assumptions,
                    min_ratio_observations=min_ratio_observations,
                )
            except ValueError as exc:
                raise AnalyticsDataError(f"INVALID_EQUITY_OR_SAMPLING: {exc}") from exc
            availability["sharpe_ratio"] = ratio_summary.sharpe_ratio.status
            availability["annualized_sharpe_ratio"] = ratio_summary.annualized_sharpe_ratio.status
        else:
            availability["sharpe_ratio"] = "unavailable"
            availability["annualized_sharpe_ratio"] = "unavailable"

        perf_summary = ResearchPerformanceSummary(
            currency=currency,
            net_pnl_mark_to_market=net_pnl_m,
            realized_pnl=realized_pnl_m,
            gross_pnl=gross_pnl_m,
            net_return_percent=net_ret_m,
            drawdown=drawdown_summary,
            completed_trade_stats=completed_trade_stats,
            ratio_summary=ratio_summary,
        )
        availability["net_pnl_mark_to_market"] = net_pnl_m.status
        availability["realized_pnl"] = realized_pnl_m.status
        availability["gross_pnl"] = gross_pnl_m.status
        availability["drawdown"] = drawdown_summary.max_drawdown.status

        # --- Execution summary ---
        fee_truncated = False
        rej_truncated = False
        if backtest_result is not None:
            rr = backtest_result.replay_result
            fee_truncated = backtest_result.fee_conversion_records_truncated
            rej_truncated = rr.rejection_reasons_truncated
            if fee_truncated:
                warnings.append("FEE_CONVERSION_RECORDS_TRUNCATED")
            if rej_truncated:
                warnings.append("REJECTION_REASONS_TRUNCATED")
            if rr.executions_attempted > 0:
                attempted = Decimal(rr.executions_attempted)
                success_rate_m = _available(
                    Decimal(rr.executions_persisted) / attempted,
                    unit="fraction",
                    formula_id="execution_success_rate",
                    source_refs=("replay_result",),
                )
                rejection_rate_m = _available(
                    Decimal(rr.executions_rejected) / attempted,
                    unit="fraction",
                    formula_id="execution_rejection_rate",
                    source_refs=("replay_result",),
                )
            else:
                success_rate_m = _unavailable("fraction", "execution_success_rate", "ZERO_EXECUTIONS_ATTEMPTED", ("replay_result",))
                rejection_rate_m = _unavailable("fraction", "execution_rejection_rate", "ZERO_EXECUTIONS_ATTEMPTED", ("replay_result",))

            if backtest_result.metrics.gross_pnl > Decimal("0"):
                fee_impact_gross_m = _available(
                    (backtest_result.metrics.total_fees / backtest_result.metrics.gross_pnl) * Decimal("100"),
                    unit="%",
                    formula_id="fee_impact_gross_percent",
                    source_refs=("backtest_metrics",),
                    warning="FEE_CONVERSION_RECORDS_TRUNCATED" if fee_truncated else None,
                )
            else:
                fee_impact_gross_m = _unavailable("%", "fee_impact_gross_percent", "NON_POSITIVE_GROSS_PNL", ("backtest_metrics",))
            breakdowns["fee_conversion_summary"] = _summarize_fee_conversions(backtest_result)
        else:
            success_rate_m = _unavailable("fraction", "execution_success_rate", "NO_BACKTEST_RESULT")
            rejection_rate_m = _unavailable("fraction", "execution_rejection_rate", "NO_BACKTEST_RESULT")
            fee_impact_gross_m = _unavailable("%", "fee_impact_gross_percent", "NO_BACKTEST_RESULT")

        if execution_report is not None:
            breakdowns["execution_report_summary"] = {
                "portfolio_id": execution_report.portfolio_id,
                "total_orders": execution_report.total_orders,
                "total_fills": execution_report.total_fills,
                "fully_filled_orders": execution_report.fully_filled_orders,
                "partially_filled_orders": execution_report.partially_filled_orders,
                "unfilled_orders": execution_report.unfilled_orders,
                "average_fill_ratio": execution_report.average_fill_ratio,
                "by_status": dict(sorted(execution_report.by_status.items())),
                "by_outcome": dict(sorted(execution_report.by_outcome.items())),
            }

        # Expected vs realized profitability is NEVER subtracted by default.
        realized_vs_expected_m = _unavailable(
            currency,
            "realized_vs_expected_profitability",
            "INCOMPARABLE_ACCOUNTING_BASIS",
            ("executions.risk_assessment_json", "ledger_entries.realized_pnl_adjustment"),
        )
        warnings.append("INCOMPARABLE_ACCOUNTING_BASIS")
        if expected_profit_by_execution is not None:
            breakdowns["expected_profit_by_execution"] = _validate_expected_profit_map(
                expected_profit_by_execution
            )

        # Slippage is always unavailable without persisted decision-time reference prices.
        slippage_m = _unavailable(
            "bps",
            "execution_slippage",
            "DECISION_PRICE_UNAVAILABLE",
        )
        warnings.append("SLIPPAGE_DECISION_PRICE_UNAVAILABLE")

        # --- Exposure & capital summary ---
        if cumulative_executed_notional is not None:
            try:
                notional_dec = to_exact_decimal(
                    cumulative_executed_notional, "cumulative_executed_notional"
                )
            except ValueError as exc:
                raise AnalyticsDataError(f"INVALID_EXPOSURE_INPUT: {exc}") from exc
            if notional_dec < Decimal("0"):
                raise AnalyticsDataError(
                    "INVALID_EXPOSURE_INPUT: cumulative_executed_notional cannot be negative."
                )
            cum_notional_m = _available(
                notional_dec,
                unit=currency,
                formula_id="cumulative_executed_notional",
                source_refs=("caller:executed_notional",),
            )
            if backtest_result is not None and backtest_result.metrics.gross_pnl is not None and notional_dec > Decimal("0"):
                fee_impact_notional_m = _available(
                    (backtest_result.metrics.total_fees / notional_dec) * Decimal("100"),
                    unit="%",
                    formula_id="fee_impact_notional_percent",
                    source_refs=("backtest_metrics", "caller:executed_notional"),
                )
            else:
                fee_impact_notional_m = _unavailable(
                    "%", "fee_impact_notional_percent", "MISSING_FEE_OR_NOTIONAL_INPUT"
                )
        else:
            notional_dec = None
            cum_notional_m = _unavailable(
                currency, "cumulative_executed_notional", "EXECUTED_NOTIONAL_UNAVAILABLE"
            )
            fee_impact_notional_m = _unavailable(
                "%", "fee_impact_notional_percent", "EXECUTED_NOTIONAL_UNAVAILABLE"
            )

        if backtest_result is not None:
            alloc_initial_m = _available(
                backtest_result.metrics.initial_equity,
                unit=currency,
                formula_id="allocated_initial_equity",
                source_refs=("backtest_metrics",),
            )
            mean_eq = (
                sum((eq for _, eq in equity_points), Decimal("0")) / Decimal(len(equity_points))
                if equity_points
                else None
            )
        else:
            alloc_initial_m = _unavailable(currency, "allocated_initial_equity", "NO_BACKTEST_RESULT")
            mean_eq = None

        turnover_m = (
            compute_turnover(
                total_executed_notional=notional_dec,
                mean_equity=mean_eq,
                currency=currency,
            )
            if notional_dec is not None
            else _unavailable("x", "portfolio_turnover", "EXECUTED_NOTIONAL_UNAVAILABLE")
        )

        try:
            peak_cap_m = compute_peak_capital_requirement(time_resolved_exposure, currency=currency)
            cap_util_m = compute_capital_utilization(exposure_and_equity)
        except ValueError as exc:
            raise AnalyticsDataError(f"INVALID_EXPOSURE_INPUT: {exc}") from exc

        if balances_by_venue is not None:
            breakdowns["native_balances_by_venue"] = {
                f"{ex.strip().lower()}:{ccy.strip().upper()}": to_exact_decimal(qty, "balance_quantity")
                for (ex, ccy), qty in sorted(balances_by_venue.items())
            }
            if valuation_timestamp_utc is not None:
                try:
                    quote_exp_m = compute_quote_equivalent_exposure(
                        balances_by_venue,
                        venue_marks=venue_marks,
                        quote_currency=currency,
                        at_ts=valuation_timestamp_utc,
                        max_age_seconds=max_mark_age_seconds,
                    )
                except ValueError as exc:
                    raise AnalyticsDataError(f"INVALID_VALUATION_INPUT: {exc}") from exc
            else:
                quote_exp_m = _unavailable(
                    currency,
                    "quote_equivalent_inventory_exposure",
                    "VALUATION_TIMESTAMP_UNAVAILABLE",
                )
        else:
            quote_exp_m = _unavailable(
                currency,
                "quote_equivalent_inventory_exposure",
                "BALANCES_UNAVAILABLE",
            )

        exec_summary = ResearchExecutionSummary(
            success_rate=success_rate_m,
            rejection_rate=rejection_rate_m,
            realized_vs_expected_profitability=realized_vs_expected_m,
            fee_impact_gross_percent=fee_impact_gross_m,
            fee_impact_notional_percent=fee_impact_notional_m,
            slippage=slippage_m,
            fee_conversion_records_truncated=fee_truncated,
            rejection_reasons_truncated=rej_truncated,
        )
        exposure_summary = ExposureAndCapitalSummary(
            allocated_initial_equity=alloc_initial_m,
            cumulative_executed_notional=cum_notional_m,
            turnover=turnover_m,
            peak_capital_requirement=peak_cap_m,
            capital_utilization=cap_util_m,
            quote_equivalent_inventory_exposure=quote_exp_m,
            holding_duration_seconds=_unavailable(
                "seconds", "holding_duration_seconds", "HOLDING_DURATION_UNAVAILABLE"
            ),
        )
        availability["execution_success_rate"] = success_rate_m.status
        availability["realized_vs_expected_profitability"] = realized_vs_expected_m.status
        availability["slippage"] = slippage_m.status
        availability["turnover"] = turnover_m.status
        availability["peak_capital_requirement"] = peak_cap_m.status
        availability["capital_utilization"] = cap_util_m.status
        availability["quote_equivalent_inventory_exposure"] = quote_exp_m.status

        # --- Walk-forward robustness ---
        robustness_summary: RobustnessSummary | None = None
        validation_input_summary: dict[str, object] = {}
        if validation_report is not None:
            robustness_summary, validation_input_summary = self._build_robustness(
                validation_report=validation_report,
                min_sample_trades=min_sample_trades,
            )
            warnings.extend(robustness_summary.warnings)
            availability["robustness_summary"] = (
                "available"
                if robustness_summary.sufficient_sample
                else (
                    "insufficient_sample"
                    if robustness_summary.valid_window_count > 0
                    else "unavailable"
                )
            )
        else:
            availability["robustness_summary"] = "unavailable"

        # --- Strategy / provenance summaries ---
        backtest_input_summary: dict[str, object] = {}
        replay_spec_id: str | None = None
        financial_output_digest: str | None = None
        if backtest_result is not None:
            backtest_input_summary = _summarize_backtest_inputs(backtest_result)
            replay_spec_id = backtest_result.replay_result.replay_spec_id
            financial_output_digest = backtest_result.financial_output_digest
            breakdowns["strategy_kind"] = backtest_result.config.strategy_kind

        payload = CanonicalResearchPayload(
            replay_spec_id=replay_spec_id,
            dataset_manifest_sha256=manifest_sha,
            financial_output_digest=financial_output_digest,
            backtest_input_summary=backtest_input_summary,
            validation_input_summary=validation_input_summary,
            performance_summary=perf_summary,
            execution_summary=exec_summary,
            exposure_and_capital_summary=exposure_summary,
            breakdowns=breakdowns,
            robustness_summary=robustness_summary,
            data_availability_matrix=availability,
            warnings=tuple(sorted(set(warnings))),
        )
        effective_provenance = (
            provenance
            if provenance is not None
            else OperationalProvenance(generated_at_utc=datetime.now(timezone.utc))
        )
        return ResearchReport.build(payload=payload, provenance=effective_provenance)

    @staticmethod
    def _resolve_and_validate_currency(
        *,
        quote_currency: str | None,
        backtest_result: BacktestResult | None,
        validation_report: ValidationReport | None,
        completed_trades: Sequence[TradeOutcome] | None,
    ) -> str:
        resolved: str | None = None
        if quote_currency is not None:
            stripped = quote_currency.strip().upper()
            if not stripped:
                raise AnalyticsDataError("CURRENCY_MISMATCH: quote_currency must not be empty.")
            resolved = stripped

        if backtest_result is not None:
            cfg_ccy = backtest_result.config.quote_currency.strip().upper()
            met_ccy = backtest_result.metrics.currency.strip().upper()
            if cfg_ccy != met_ccy:
                raise AnalyticsDataError(
                    f"CURRENCY_MISMATCH: BacktestConfig quote_currency '{cfg_ccy}' != "
                    f"BacktestMetrics currency '{met_ccy}'."
                )
            if resolved is not None and resolved != cfg_ccy:
                raise AnalyticsDataError(
                    f"CURRENCY_MISMATCH: requested currency '{resolved}' != backtest currency '{cfg_ccy}'."
                )
            resolved = cfg_ccy

        if validation_report is not None:
            for ev in validation_report.windows:
                is_ccy = ev.in_sample_metrics.currency.strip().upper()
                oos_ccy = ev.out_of_sample_metrics.currency.strip().upper()
                if is_ccy != oos_ccy:
                    raise AnalyticsDataError(
                        f"CURRENCY_MISMATCH: window {ev.window.index} IS currency '{is_ccy}' != "
                        f"OOS currency '{oos_ccy}'."
                    )
                if resolved is not None and resolved != is_ccy:
                    raise AnalyticsDataError(
                        f"CURRENCY_MISMATCH: window {ev.window.index} currency '{is_ccy}' != '{resolved}'."
                    )
                resolved = is_ccy

        if resolved is None:
            if completed_trades:
                resolved = completed_trades[0].quote_currency.strip().upper()
            else:
                raise AnalyticsDataError(
                    "CURRENCY_MISMATCH: quote_currency must be provided when it cannot be inferred."
                )

        if completed_trades is not None:
            for t in completed_trades:
                if t.quote_currency.strip().upper() != resolved:
                    raise AnalyticsDataError(
                        f"CURRENCY_MISMATCH: trade '{t.trade_id}' uses '{t.quote_currency}', expected '{resolved}'."
                    )

        return resolved

    @staticmethod
    def _resolve_and_validate_manifest_sha(
        *,
        dataset_manifest_sha256: str | None,
        backtest_result: BacktestResult | None,
    ) -> str | None:
        bt_sha = backtest_result.config.dataset_manifest_sha256 if backtest_result is not None else None
        if dataset_manifest_sha256 is not None and bt_sha is not None and dataset_manifest_sha256 != bt_sha:
            raise AnalyticsDataError(
                f"INCONSISTENT_PROVENANCE: dataset_manifest_sha256 '{dataset_manifest_sha256}' "
                f"does not match BacktestConfig.dataset_manifest_sha256 '{bt_sha}'."
            )
        return dataset_manifest_sha256 if dataset_manifest_sha256 is not None else bt_sha

    @staticmethod
    def _build_robustness(
        *,
        validation_report: ValidationReport,
        min_sample_trades: int,
    ) -> tuple[RobustnessSummary, dict[str, object]]:
        if not validation_report.test_period_isolated:
            raise AnalyticsDataError(
                "DATA_LEAKAGE_DETECTED: ValidationReport.test_period_isolated is False."
            )

        wf_windows: list[dict[str, object]] = []
        summary_windows: list[dict[str, object]] = []
        for ev in validation_report.windows:
            w = ev.window
            gap_s = _timedelta_to_exact_decimal_seconds(w.test.start_utc - w.train.end_utc)
            if gap_s < Decimal(w.purge_gap_seconds):
                raise AnalyticsDataError(
                    f"DATA_LEAKAGE_DETECTED: window {w.index} purge gap {gap_s}s < required {w.purge_gap_seconds}s."
                )
            train_dur_s = _exact_whole_seconds(w.train.start_utc, w.train.end_utc, f"window[{w.index}].train")
            test_dur_s = _exact_whole_seconds(w.test.start_utc, w.test.end_utc, f"window[{w.index}].test")

            is_ret = (
                ev.in_sample_metrics.net_return_percent
                if ev.in_sample_metrics.initial_equity > Decimal("0")
                else None
            )
            oos_ret = (
                ev.out_of_sample_metrics.net_return_percent
                if ev.out_of_sample_metrics.initial_equity > Decimal("0")
                else None
            )
            oos_trades = ev.out_of_sample_metrics.trade_count

            wf_windows.append(
                {
                    "window_index": w.index,
                    "in_sample_return_percent": is_ret,
                    "out_of_sample_return_percent": oos_ret,
                    "train_duration_seconds": train_dur_s,
                    "test_duration_seconds": test_dur_s,
                    "oos_trade_count": oos_trades,
                }
            )
            summary_windows.append(
                {
                    "window_index": w.index,
                    "train_start_utc": w.train.start_utc,
                    "train_end_utc": w.train.end_utc,
                    "test_start_utc": w.test.start_utc,
                    "test_end_utc": w.test.end_utc,
                    "purge_gap_seconds": w.purge_gap_seconds,
                    "selected_params": dict(sorted(ev.selected_params.items())),
                }
            )

        try:
            robustness = compute_walk_forward_robustness(
                mode=validation_report.mode,
                windows=wf_windows,
                min_sample_trades=min_sample_trades,
            )
        except ValueError as exc:
            raise AnalyticsDataError(f"INCOMPATIBLE_RESEARCH_INPUTS: {exc}") from exc

        extra_warnings: list[str] = list(validation_report.limitations)
        if not validation_report.sufficient_sample:
            extra_warnings.append("SOURCE_VALIDATION_INSUFFICIENT_SAMPLE")

        merged_warnings = tuple(sorted(set(robustness.warnings) | set(extra_warnings)))
        if not validation_report.sufficient_sample and robustness.sufficient_sample:
            def _downgrade(metric: AnnotatedMetric) -> AnnotatedMetric:
                if metric.status == "available":
                    return metric.model_copy(
                        update={
                            "status": "insufficient_sample",
                            "warning": (
                                f"{metric.warning}; SOURCE_VALIDATION_INSUFFICIENT_SAMPLE"
                                if metric.warning
                                else "SOURCE_VALIDATION_INSUFFICIENT_SAMPLE"
                            ),
                        }
                    )
                return metric

            robustness = robustness.model_copy(
                update={
                    "sufficient_sample": False,
                    "mean_oos_return_percent": _downgrade(robustness.mean_oos_return_percent),
                    "median_oos_return_percent": _downgrade(robustness.median_oos_return_percent),
                    "mean_degradation_pp": _downgrade(robustness.mean_degradation_pp),
                    "median_degradation_pp": _downgrade(robustness.median_degradation_pp),
                    "iqr_degradation_pp": _downgrade(robustness.iqr_degradation_pp),
                    "pct_profitable_oos_windows": _downgrade(robustness.pct_profitable_oos_windows),
                    "warnings": merged_warnings,
                }
            )
        elif merged_warnings != robustness.warnings:
            robustness = robustness.model_copy(update={"warnings": merged_warnings})

        validation_summary: dict[str, object] = {
            "mode": validation_report.mode,
            "test_period_isolated": validation_report.test_period_isolated,
            "source_sufficient_sample": validation_report.sufficient_sample,
            "source_limitations": tuple(validation_report.limitations),
            "window_count": len(validation_report.windows),
            "windows": tuple(summary_windows),
        }
        return robustness, validation_summary


__all__ = [
    "ResearchAnalyticsService",
]
