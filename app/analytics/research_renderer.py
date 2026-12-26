"""Deterministic exact-Decimal JSON and escaped Markdown renderers (Milestone 10.5c).

Contract: docs/milestone-10.5-research-analytics-architecture.md (commit 4524853).

Guarantees:
- Pure presentation layer: zero financial calculations, zero database access, zero
  filesystem I/O, and zero mutation of source ``ResearchReport`` objects.
- Preserves exact finite ``Decimal`` representations in machine-readable JSON output
  (never converts monetary values through binary ``float``).
- Preserves canonical ``report_sha256`` and verifies digest integrity before rendering.
- Clearly distinguishes execution-level, fill-level realized inventory P&L, and
  completed round-trip trade statistics, and never renders unavailable metrics as zero.
- Displays excluded walk-forward windows, source validation limitations, warnings, and
  accounting-basis distinctions explicitly.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from decimal import Decimal

from app.analytics.research_models import (
    AnnotatedMetric,
    ResearchReport,
    _canonical_decimal_str,
    _unfreeze_for_json,
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_BARE_SCHEME_RE = re.compile(r"(https?)(://)", re.IGNORECASE)
_BARE_WWW_RE = re.compile(r"\b(www)(\.)", re.IGNORECASE)


def _escape_md_cell(value: object) -> str:
    """Escape untrusted or free-form text so it remains literal in Markdown tables and lists."""
    text = "Unavailable" if value is None else str(value)
    text = _CONTROL_CHARS_RE.sub("", text)
    text = text.replace("\\", "\\\\")
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    text = text.replace("|", "\\|")
    text = text.replace("`", "\\`")
    text = text.replace("<", "&lt;").replace(">", "&gt;")
    text = text.replace("!", "\\!")
    text = text.replace("[", "\\[").replace("]", "\\]")
    text = text.replace("(", "\\(").replace(")", "\\)")
    text = _BARE_SCHEME_RE.sub(r"\1\\\2", text)
    text = _BARE_WWW_RE.sub(r"\1\\\2", text)
    if text.startswith("#"):
        text = "\\" + text
    return text


def _fmt_decimal(value: Decimal | None) -> str:
    if value is None:
        return "Unavailable"
    return _canonical_decimal_str(value)


def _fmt_ts(value: datetime | None) -> str:
    if value is None:
        return "Unavailable"
    return value.astimezone(timezone.utc).isoformat()


def _validate_report(report: object) -> ResearchReport:
    if not isinstance(report, ResearchReport):
        raise TypeError(
            f"Expected ResearchReport instance, got {type(report).__name__}."
        )
    expected = report.payload.canonical_sha256()
    if report.report_sha256 != expected:
        raise ValueError(
            f"REPORT_DIGEST_MISMATCH: expected '{expected}', got '{report.report_sha256}'."
        )
    return report


def _metric_row(label: str, metric: AnnotatedMetric) -> str:
    val_text = _fmt_decimal(metric.value) if metric.status != "unavailable" else "Unavailable"
    sources = ", ".join(metric.source_refs) if metric.source_refs else "None"
    warning = metric.warning if metric.warning else "None"
    return (
        f"| {_escape_md_cell(label)} "
        f"| {_escape_md_cell(val_text)} "
        f"| {_escape_md_cell(metric.unit)} "
        f"| {_escape_md_cell(metric.status)} "
        f"| {_escape_md_cell(metric.formula_id)} "
        f"| {_escape_md_cell(sources)} "
        f"| {_escape_md_cell(warning)} |"
    )


def _mapping_table(mapping: Mapping[str, object]) -> list[str]:
    if not mapping:
        return ["_None_", ""]
    lines = [
        "| Key | Value |",
        "| --- | --- |",
    ]
    for k, v in sorted(mapping.items(), key=lambda kv: str(kv[0])):
        if isinstance(v, Decimal):
            rendered = _canonical_decimal_str(v)
        elif isinstance(v, datetime):
            rendered = _fmt_ts(v)
        elif isinstance(v, (Mapping, tuple, list, set, frozenset)):
            rendered = json.dumps(_unfreeze_for_json(v), sort_keys=True, separators=(",", ":"))
        elif v is None:
            rendered = "Unavailable"
        else:
            rendered = str(v)
        lines.append(f"| {_escape_md_cell(k)} | {_escape_md_cell(rendered)} |")
    lines.append("")
    return lines


def _collect_flagged_metrics(report: ResearchReport) -> list[tuple[str, AnnotatedMetric]]:
    p = report.payload
    perf = p.performance_summary
    exec_s = p.execution_summary
    exp = p.exposure_and_capital_summary
    items: list[tuple[str, AnnotatedMetric]] = [
        ("Net P&L (mark-to-market)", perf.net_pnl_mark_to_market),
        ("Gross P&L", perf.gross_pnl),
        ("Realized P&L", perf.realized_pnl),
        ("Net Return %", perf.net_return_percent),
        ("Max Drawdown", perf.drawdown.max_drawdown),
        ("Max Drawdown %", perf.drawdown.max_drawdown_percent),
        ("Max Drawdown Duration", perf.drawdown.max_drawdown_duration_seconds),
        ("Execution Success Rate", exec_s.success_rate),
        ("Execution Rejection Rate", exec_s.rejection_rate),
        ("Realized vs. Expected Profitability", exec_s.realized_vs_expected_profitability),
        ("Fee Impact (% of Gross P&L)", exec_s.fee_impact_gross_percent),
        ("Fee Impact (% of Notional)", exec_s.fee_impact_notional_percent),
        ("Slippage", exec_s.slippage),
        ("Allocated Initial Equity", exp.allocated_initial_equity),
        ("Cumulative Executed Notional", exp.cumulative_executed_notional),
        ("Turnover", exp.turnover),
        ("Peak Capital Requirement", exp.peak_capital_requirement),
        ("Capital Utilization", exp.capital_utilization),
        ("Quote-Equivalent Inventory Exposure", exp.quote_equivalent_inventory_exposure),
        ("Holding Duration", exp.holding_duration_seconds),
    ]
    if perf.completed_trade_stats is not None:
        ct = perf.completed_trade_stats
        items.extend(
            [
                ("Completed Trade Win Rate", ct.win_rate),
                ("Completed Trade Loss Rate", ct.loss_rate),
                ("Completed Trade Flat Rate", ct.flat_rate),
                ("Completed Trade Average Win", ct.average_win),
                ("Completed Trade Average Loss", ct.average_loss),
                ("Completed Trade Payoff Ratio", ct.payoff_ratio),
                ("Completed Trade Profit Factor", ct.profit_factor),
                ("Completed Trade Expectancy", ct.expectancy),
            ]
        )
    if perf.ratio_summary is not None:
        rs = perf.ratio_summary
        items.extend(
            [
                ("Return Volatility", rs.return_volatility),
                ("Downside Deviation", rs.downside_deviation),
                ("Sharpe Ratio", rs.sharpe_ratio),
                ("Sortino Ratio", rs.sortino_ratio),
                ("Annualized Sharpe Ratio", rs.annualized_sharpe_ratio),
                ("Annualized Sortino Ratio", rs.annualized_sortino_ratio),
            ]
        )
    if p.robustness_summary is not None:
        rob = p.robustness_summary
        items.extend(
            [
                ("Mean OOS Return %", rob.mean_oos_return_percent),
                ("Median OOS Return %", rob.median_oos_return_percent),
                ("Mean Degradation (pp)", rob.mean_degradation_pp),
                ("Median Degradation (pp)", rob.median_degradation_pp),
                ("IQR Degradation (pp)", rob.iqr_degradation_pp),
                ("% Profitable OOS Windows", rob.pct_profitable_oos_windows),
            ]
        )
    return [(label, m) for label, m in items if m.status in ("unavailable", "insufficient_sample")]


class ResearchRenderer:
    """Stateless renderer producing deterministic exact-Decimal JSON and Markdown outputs."""

    def render_json(self, report: ResearchReport, *, indent: int | None = 2) -> str:
        """Render a validated ``ResearchReport`` as deterministic exact-Decimal JSON."""
        valid = _validate_report(report)
        data = _unfreeze_for_json(valid.model_dump(mode="python"))
        return json.dumps(data, indent=indent, sort_keys=True, allow_nan=False) + "\n"

    def render_markdown(self, report: ResearchReport) -> str:
        """Render a validated ``ResearchReport`` as a structured 12-section Markdown report."""
        valid = _validate_report(report)
        p = valid.payload
        prov = valid.provenance
        perf = p.performance_summary
        dd = perf.drawdown
        exec_s = p.execution_summary
        exp = p.exposure_and_capital_summary

        metric_header = [
            "| Metric | Value | Unit | Status | Formula | Source Refs | Warning |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]

        lines: list[str] = [
            "# ArbiX AI — Research Analytics Report",
            "",
            "## 1. Research Report Identity and Provenance",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Canonical Report SHA-256 | {_escape_md_cell(valid.report_sha256)} |",
            f"| Replay Spec ID | {_escape_md_cell(p.replay_spec_id)} |",
            f"| Dataset Manifest SHA-256 | {_escape_md_cell(p.dataset_manifest_sha256)} |",
            f"| Financial Output Digest | {_escape_md_cell(p.financial_output_digest)} |",
            f"| Reporting Currency | {_escape_md_cell(perf.currency)} |",
            f"| Generated At (UTC) | {_escape_md_cell(_fmt_ts(prov.generated_at_utc))} |",
            f"| Distinct Read Transactions | {prov.distinct_read_transactions} |",
            f"| Source DB Path | {_escape_md_cell(prov.source_db_path)} |",
            f"| Python / SQLite / Pydantic | {_escape_md_cell(f'{prov.python_version} / {prov.sqlite_version} / {prov.pydantic_version}')} |",
            f"| Engine Version | {_escape_md_cell(prov.engine_version)} |",
            "",
            "## 2. Dataset and Backtest Configuration Summary",
            "",
            "### Backtest Input Summary",
            "",
            *_mapping_table(p.backtest_input_summary),
            "### Validation Input Summary",
            "",
            *_mapping_table(p.validation_input_summary),
            "## 3. Overall Performance Metrics",
            "",
            "> Realized P&L reflects fill-level `realized_pnl_adjustment` inventory accounting per quote currency and is **not** equivalent to completed round-trip trade P&L.",
            "",
            *metric_header,
            _metric_row("Net P&L (mark-to-market)", perf.net_pnl_mark_to_market),
            _metric_row("Gross P&L", perf.gross_pnl),
            _metric_row("Realized P&L", perf.realized_pnl),
            _metric_row("Net Return %", perf.net_return_percent),
            "",
            "## 4. Drawdown and Equity Analysis",
            "",
            *metric_header,
            _metric_row("Max Drawdown", dd.max_drawdown),
            _metric_row("Max Drawdown %", dd.max_drawdown_percent),
            _metric_row("Max Drawdown Duration", dd.max_drawdown_duration_seconds),
            "",
            "| Attribute | Value |",
            "| --- | --- |",
            f"| Longest Drawdown Unrecovered | {dd.is_unrecovered} |",
            f"| Max Drawdown Peak (UTC) | {_escape_md_cell(_fmt_ts(dd.peak_timestamp_utc))} |",
            f"| Max Drawdown Trough (UTC) | {_escape_md_cell(_fmt_ts(dd.trough_timestamp_utc))} |",
            f"| Max Drawdown Recovery (UTC) | {_escape_md_cell(_fmt_ts(dd.recovery_timestamp_utc))} |",
            "",
            "## 5. Execution and Profitability Breakdown",
            "",
            "> Expected profitability (`RiskAssessment.evaluated_net_profit`) is a whole-opportunity pre-trade estimate and is **never** subtracted from fill-level `realized_pnl_adjustment`.",
            "",
            *metric_header,
            _metric_row("Execution Success Rate", exec_s.success_rate),
            _metric_row("Execution Rejection Rate", exec_s.rejection_rate),
            _metric_row("Realized vs. Expected Profitability", exec_s.realized_vs_expected_profitability),
            _metric_row("Fee Impact (% of Gross P&L)", exec_s.fee_impact_gross_percent),
            _metric_row("Fee Impact (% of Notional)", exec_s.fee_impact_notional_percent),
            _metric_row("Slippage", exec_s.slippage),
            "",
            f"- Fee Conversion Records Truncated: `{exec_s.fee_conversion_records_truncated}`",
            f"- Rejection Reasons Truncated: `{exec_s.rejection_reasons_truncated}`",
            "",
        ]

        expected_map = p.breakdowns.get("expected_profit_by_execution")
        if isinstance(expected_map, Mapping) and expected_map:
            lines.extend(
                [
                    "### Expected Profitability (Separate Reference, Not Subtracted)",
                    "",
                    "| Execution ID | Evaluated Net Profit | Currency | Accounting Basis |",
                    "| --- | --- | --- | --- |",
                ]
            )
            for exec_id, entry in sorted(expected_map.items(), key=lambda kv: str(kv[0])):
                if isinstance(entry, Mapping):
                    lines.append(
                        f"| {_escape_md_cell(exec_id)} "
                        f"| {_escape_md_cell(_fmt_decimal(entry.get('evaluated_net_profit')) if isinstance(entry.get('evaluated_net_profit'), Decimal) else entry.get('evaluated_net_profit'))} "
                        f"| {_escape_md_cell(entry.get('currency'))} "
                        f"| {_escape_md_cell(entry.get('basis'))} |"
                    )
            lines.append("")

        lines.extend(["## 6. Completed-Trade Statistics", ""])
        if perf.completed_trade_stats is None:
            lines.extend(
                [
                    "Status: `unavailable` (`COMPLETED_TRADE_ATTRIBUTION_UNAVAILABLE`). No validated round-trip `TradeOutcome` sequence was supplied; fill-level `realized_pnl_adjustment` entries are never substituted as completed trades.",
                    "",
                ]
            )
        else:
            ct = perf.completed_trade_stats
            lines.extend(
                [
                    f"- Total Trades: `{ct.trade_count}` (Winning: `{ct.winning_trades}`, Losing: `{ct.losing_trades}`, Flat: `{ct.flat_trades}`)",
                    f"- Sufficient Sample: `{ct.sufficient_sample}`",
                    "",
                    *metric_header,
                    _metric_row("Win Rate", ct.win_rate),
                    _metric_row("Loss Rate", ct.loss_rate),
                    _metric_row("Flat Rate", ct.flat_rate),
                    _metric_row("Average Win", ct.average_win),
                    _metric_row("Average Loss", ct.average_loss),
                    _metric_row("Payoff Ratio", ct.payoff_ratio),
                    _metric_row("Profit Factor", ct.profit_factor),
                    _metric_row("Expectancy", ct.expectancy),
                    "",
                ]
            )

        lines.extend(
            [
                "## 7. Inventory and Capital Exposure",
                "",
                *metric_header,
                _metric_row("Allocated Initial Equity", exp.allocated_initial_equity),
                _metric_row("Cumulative Executed Notional", exp.cumulative_executed_notional),
                _metric_row("Turnover", exp.turnover),
                _metric_row("Peak Capital Requirement", exp.peak_capital_requirement),
                _metric_row("Capital Utilization", exp.capital_utilization),
                _metric_row("Quote-Equivalent Inventory Exposure", exp.quote_equivalent_inventory_exposure),
                _metric_row("Holding Duration", exp.holding_duration_seconds),
                "",
            ]
        )

        native_balances = p.breakdowns.get("native_balances_by_venue")
        if isinstance(native_balances, Mapping) and native_balances:
            lines.extend(["### Native Balances by Venue and Currency", ""])
            lines.extend(_mapping_table(native_balances))

        lines.extend(["## 8. Risk-Adjusted Performance Ratios and Sampling Assumptions", ""])
        if perf.ratio_summary is None:
            lines.extend(
                [
                    "Status: `unavailable` (insufficient equity curve observations to compute return series).",
                    "",
                ]
            )
        else:
            rs = perf.ratio_summary
            sa = rs.sampling_assumptions
            lines.extend(
                [
                    "| Sampling Parameter | Value |",
                    "| --- | --- |",
                    f"| Basis | {_escape_md_cell(sa.basis)} |",
                    f"| Period Seconds | {_escape_md_cell(sa.period_seconds)} |",
                    f"| Annualization Factor | {_escape_md_cell(_fmt_decimal(sa.annualization_factor))} |",
                    f"| Risk-Free Rate / Period | {_escape_md_cell(_canonical_decimal_str(sa.risk_free_rate_per_period))} |",
                    f"| MAR / Period | {_escape_md_cell(_canonical_decimal_str(sa.mar_per_period))} |",
                    f"| Observation Count | {sa.observation_count} |",
                    f"| Missing Interval Count | {sa.missing_interval_count} |",
                    f"| Downside Observation Count | {rs.downside_observation_count} |",
                    "",
                    *metric_header,
                    _metric_row("Return Volatility", rs.return_volatility),
                    _metric_row("Downside Deviation", rs.downside_deviation),
                    _metric_row("Sharpe Ratio", rs.sharpe_ratio),
                    _metric_row("Sortino Ratio", rs.sortino_ratio),
                    _metric_row("Annualized Sharpe Ratio", rs.annualized_sharpe_ratio),
                    _metric_row("Annualized Sortino Ratio", rs.annualized_sortino_ratio),
                    "",
                ]
            )

        lines.extend(["## 9. Walk-Forward Robustness and Excluded Windows", ""])
        if p.robustness_summary is None:
            lines.extend(["Status: `unavailable` (no `ValidationReport` supplied).", ""])
        else:
            rob = p.robustness_summary
            lines.extend(
                [
                    "| Field | Value |",
                    "| --- | --- |",
                    f"| Mode | {_escape_md_cell(rob.mode)} |",
                    f"| Weighting | {_escape_md_cell(rob.weighting)} |",
                    f"| Total Windows | {rob.total_windows} |",
                    f"| Valid Windows | {rob.valid_window_count} |",
                    f"| Excluded Windows | {rob.excluded_window_count} |",
                    f"| Aggregate OOS Trades | {rob.aggregate_oos_trades} |",
                    f"| Sufficient Sample | {rob.sufficient_sample} |",
                    "",
                    *metric_header,
                    _metric_row("Mean OOS Return %", rob.mean_oos_return_percent),
                    _metric_row("Median OOS Return %", rob.median_oos_return_percent),
                    _metric_row("Mean Degradation (pp)", rob.mean_degradation_pp),
                    _metric_row("Median Degradation (pp)", rob.median_degradation_pp),
                    _metric_row("IQR Degradation (pp)", rob.iqr_degradation_pp),
                    _metric_row("% Profitable OOS Windows", rob.pct_profitable_oos_windows),
                    "",
                    "### Per-Window Breakdown (Including Excluded Windows)",
                    "",
                    "| Window | IS Return % | OOS Return % | Degradation (pp) | Status | Train (s) | Test (s) | Duration Mismatch | Sufficient | Warning |",
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for w in rob.window_summaries:
                deg_text = _fmt_decimal(w.degradation_pp.value) if w.degradation_pp.status != "unavailable" else "Unavailable"
                lines.append(
                    f"| {w.window_index} "
                    f"| {_escape_md_cell(_fmt_decimal(w.in_sample_return_percent))} "
                    f"| {_escape_md_cell(_fmt_decimal(w.out_of_sample_return_percent))} "
                    f"| {_escape_md_cell(deg_text)} "
                    f"| {_escape_md_cell(w.degradation_pp.status)} "
                    f"| {w.train_duration_seconds} "
                    f"| {w.test_duration_seconds} "
                    f"| {w.duration_mismatch_warning} "
                    f"| {w.sufficient_sample} "
                    f"| {_escape_md_cell(w.degradation_pp.warning or 'None')} |"
                )
            lines.append("")

        lines.extend(["## 10. Unavailable Metrics and Explicit Limitations", ""])
        flagged = _collect_flagged_metrics(valid)
        if flagged:
            lines.extend(
                [
                    "| Metric | Status | Formula | Reason / Warning |",
                    "| --- | --- | --- | --- |",
                ]
            )
            for label, m in flagged:
                lines.append(
                    f"| {_escape_md_cell(label)} "
                    f"| {_escape_md_cell(m.status)} "
                    f"| {_escape_md_cell(m.formula_id)} "
                    f"| {_escape_md_cell(m.warning or 'None')} |"
                )
            lines.append("")
        else:
            lines.extend(["_No unavailable or insufficient-sample metrics._", ""])

        if valid.warnings:
            lines.append("### Report Warnings and Source Limitations")
            lines.append("")
            for warning in valid.warnings:
                lines.append(f"- {_escape_md_cell(warning)}")
            lines.append("")

        lines.extend(["## 11. Data Availability Matrix", ""])
        if p.data_availability_matrix:
            lines.extend(["| Metric / Section | Status |", "| --- | --- |"])
            for k, v in sorted(p.data_availability_matrix.items()):
                lines.append(f"| {_escape_md_cell(k)} | {_escape_md_cell(v)} |")
            lines.append("")
        else:
            lines.extend(["_None_", ""])

        lines.extend(
            [
                "## 12. Canonical Report Digest",
                "",
                f"- `report_sha256`: `{valid.report_sha256}`",
                "- Scope: Covers `CanonicalResearchPayload` only. `OperationalProvenance` (wall-clock timestamps, host paths, SQLite read counts, runtime versions) is excluded from this digest.",
                "",
            ]
        )
        return "\n".join(lines)


def render_research_json(report: ResearchReport, *, indent: int | None = 2) -> str:
    """Convenience wrapper around ``ResearchRenderer().render_json()``."""
    return ResearchRenderer().render_json(report, indent=indent)


def render_research_markdown(report: ResearchReport) -> str:
    """Convenience wrapper around ``ResearchRenderer().render_markdown()``."""
    return ResearchRenderer().render_markdown(report)


__all__ = [
    "ResearchRenderer",
    "render_research_json",
    "render_research_markdown",
]
