"""Exact-Decimal JSON and safe escaped Markdown report renderers (Milestone 9.2).

Zero financial calculations are performed here; renderers format existing
``AnalystReportBundle`` fields verbatim while preserving currency/symbol units,
data-availability warnings, provenance, and Markdown table-escape safety.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal

from app.analyst.instructions import UNTRUSTED_DATA_PREAMBLE
from app.analyst.models import AnalystReportBundle

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def escape_md_cell(value: object) -> str:
    """Escape untrusted text so it cannot break Markdown tables or forge headings."""
    text = "Unavailable" if value is None else str(value)
    text = _CONTROL_CHARS_RE.sub("", text)
    text = text.replace("\\", "\\\\")
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    text = text.replace("|", "\\|")
    text = text.replace("`", "\\`")
    text = text.replace("<", "&lt;").replace(">", "&gt;")
    if text.startswith("#"):
        text = "\\" + text
    return text


def _fmt_opt_decimal(value: Decimal | None, unit: str = "") -> str:
    if value is None:
        return "Unavailable"
    return f"{value} {unit}".strip() if unit else str(value)


def _fmt_currency_map(mapping: object) -> str:
    if not mapping:
        return "None"
    items = mapping.items()  # type: ignore[attr-defined]
    return ", ".join(f"{escape_md_cell(cur)}: {val}" for cur, val in sorted(items))


def render_json_report(bundle: AnalystReportBundle) -> str:
    """Render an ``AnalystReportBundle`` as deterministic exact-Decimal JSON."""
    payload = bundle.model_dump(mode="json")
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_markdown_report(bundle: AnalystReportBundle) -> str:
    """Render an ``AnalystReportBundle`` as safe, human-readable Markdown."""
    meta = bundle.metadata
    lines: list[str] = [
        "# ArbiX AI — External AI Analyst Report",
        "",
        UNTRUSTED_DATA_PREAMBLE,
        "",
        "## Report Metadata",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Schema Version | {escape_md_cell(meta.report_schema_version)} |",
        f"| Portfolio ID | {escape_md_cell(meta.portfolio_id)} |",
        f"| Trading Mode | {escape_md_cell(meta.trading_mode)} |",
        f"| Generated At (UTC) | {escape_md_cell(meta.generated_at_utc.isoformat())} |",
        f"| Trust Boundary | {escape_md_cell(meta.trust_boundary)} |",
        f"| Snapshot Mode | {escape_md_cell(meta.snapshot_consistency.mode)} |",
        f"| Atomic Snapshot | {escape_md_cell(meta.snapshot_consistency.is_atomic_snapshot)} |",
        f"| Distinct Read Transactions | {meta.snapshot_consistency.distinct_read_transactions} |",
        "",
    ]

    if not meta.snapshot_consistency.is_atomic_snapshot and meta.snapshot_consistency.warning:
        lines.extend(
            [
                f"> **SNAPSHOT CONSISTENCY WARNING:** {escape_md_cell(meta.snapshot_consistency.warning)}",
                "",
            ]
        )

    lines.extend(
        [
            "## Section Provenance",
            "",
            "| Section | Source | Read Sequence | Retrieved At (UTC) | Available | Note |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for sec in meta.sections:
        seq = str(sec.section_read_sequence) if sec.section_read_sequence is not None else "Unavailable"
        ts = sec.retrieved_at_utc.isoformat() if sec.retrieved_at_utc is not None else "Unavailable"
        note = sec.unavailable_reason or ""
        lines.append(
            f"| {escape_md_cell(sec.section_name)} | {escape_md_cell(sec.source)} | "
            f"{seq} | {escape_md_cell(ts)} | {sec.available} | {escape_md_cell(note)} |"
        )
    lines.append("")

    if bundle.summary is not None:
        snap = bundle.summary.snapshot
        lines.extend(
            [
                "## Portfolio Summary",
                "",
                f"- **Data Status:** `{bundle.summary.data_status}`",
                f"- **Unrealized P&L:** Unavailable ({escape_md_cell(bundle.summary.unrealized_pnl_note)})",
                f"- **Total Executions:** {snap.execution_counts.total_executions}",
                f"- **Total Orders / Fills:** {snap.total_orders} / {snap.total_fills}",
                f"- **Realized P&L by Currency:** {_fmt_currency_map(snap.realized_pnl_by_currency)}",
                f"- **Fees by Currency:** {_fmt_currency_map(snap.fees_by_currency)}",
                "",
            ]
        )

    if bundle.profitability is not None:
        rep = bundle.profitability.report
        lines.extend(
            [
                "## Profitability",
                "",
                f"- **Data Status:** `{bundle.profitability.data_status}`",
                f"- **Period Filter Semantics:** {escape_md_cell(bundle.profitability.period_filter_semantics)}",
                f"- **Unrealized P&L:** Unavailable",
                f"- **Realized P&L by Currency:** {_fmt_currency_map(rep.realized_pnl_by_currency)}",
                f"- **Buy Fees by Currency:** {_fmt_currency_map(rep.buy_fees_by_currency)}",
                f"- **Sell Fees by Currency:** {_fmt_currency_map(rep.sell_fees_by_currency)}",
                "",
            ]
        )

    if bundle.fees is not None:
        fees = bundle.fees
        lines.extend(
            [
                "## Fees",
                "",
                f"- **Data Status:** `{fees.data_status}`",
                f"- **Period Filter Semantics:** {escape_md_cell(fees.period_filter_semantics)}",
                f"- **Total Fees by Currency:** {_fmt_currency_map(fees.fees_by_currency)}",
                f"- **Buy Fees by Currency:** {_fmt_currency_map(fees.buy_fees_by_currency)}",
                f"- **Sell Fees by Currency:** {_fmt_currency_map(fees.sell_fees_by_currency)}",
                "",
            ]
        )

    if bundle.positions is not None:
        pos_sec = bundle.positions
        lines.extend(
            [
                "## Positions",
                "",
                f"- **Data Status:** `{pos_sec.data_status}`",
                f"- **Unrealized P&L:** Unavailable ({escape_md_cell(pos_sec.unrealized_pnl_note)})",
                "",
                "| Exchange | Symbol | Net Qty | Avg Entry | Cost Basis | Realized P&L | Untracked Sold |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for p in pos_sec.positions:
            lines.append(
                f"| {escape_md_cell(p.exchange_id)} | {escape_md_cell(p.symbol)} | "
                f"{escape_md_cell(_fmt_opt_decimal(p.quantity, p.base_currency))} | "
                f"{escape_md_cell(_fmt_opt_decimal(p.average_entry_price, p.quote_currency))} | "
                f"{escape_md_cell(_fmt_opt_decimal(p.cost_basis, p.quote_currency))} | "
                f"{escape_md_cell(_fmt_opt_decimal(p.realized_pnl, p.quote_currency))} | "
                f"{escape_md_cell(_fmt_opt_decimal(p.untracked_sold_quantity, p.base_currency))} |"
            )
        lines.append("")

    if bundle.execution is not None:
        er = bundle.execution.report
        lines.extend(
            [
                "## Execution Performance",
                "",
                f"- **Data Status:** `{bundle.execution.data_status}`",
                f"- **Period Filter Semantics:** {escape_md_cell(bundle.execution.period_filter_semantics)}",
                f"- **Total / Terminal Executions:** {er.rates.total_executions} / {er.rates.terminal_executions}",
                f"- **Completion Rate:** {escape_md_cell(_fmt_opt_decimal(er.rates.completion_rate))}",
                f"- **Mean Per-Order Fill Ratio:** {escape_md_cell(_fmt_opt_decimal(er.average_fill_ratio))}",
                f"- **Average Duration (s):** {escape_md_cell(_fmt_opt_decimal(er.duration_statistics.average_seconds))}",
                "",
            ]
        )

    if bundle.history is not None:
        hr = bundle.history.report
        lines.extend(
            [
                "## Historical Balances and Movements",
                "",
                f"- **Data Status:** `{bundle.history.data_status}`",
                f"- **Period Filter Semantics:** {escape_md_cell(bundle.history.period_filter_semantics)}",
                f"- **Reconciled:** {hr.reconciliation.reconciled}",
                f"- **Timestamps Monotonic:** {hr.timestamps_monotonic}",
                f"- **Ledger Entries (Period / Total Replayed):** {hr.period_ledger_entries} / {hr.total_ledger_entries_replayed}",
                "",
            ]
        )

    if bundle.risk is not None:
        rk = bundle.risk
        lines.extend(
            [
                "## Risk Assessment (Strictly Separated Categories)",
                "",
                f"- **Data Status:** `{rk.data_status}`",
                f"- **Period Filter Semantics:** {escape_md_cell(rk.period_filter_semantics)}",
                "",
                "### 1. Executed Candidate Risk Assessments (Theoretical Estimates, Not Realized P&L)",
                "",
                f"> {escape_md_cell(rk.executed_risk_scope_note)}",
                "",
                "| Execution ID | Opportunity ID | Approved | Status | Theoretical Net Profit | Currency | Evaluated At (UTC) |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for rec in rk.executed_risk_assessments:
            lines.append(
                f"| {escape_md_cell(rec.execution_id)} | {escape_md_cell(rec.opportunity_id)} | "
                f"{rec.approved} | {escape_md_cell(rec.risk_status)} | "
                f"{escape_md_cell(_fmt_opt_decimal(rec.evaluated_net_profit, rec.currency))} | "
                f"{escape_md_cell(rec.currency)} | {escape_md_cell(rec.evaluation_timestamp.isoformat())} |"
            )
        lines.extend(
            [
                "",
                "### 2. Rejected Opportunity Records (External Scan JSON)",
                "",
                f"- **Scan History Availability:** `{rk.scan_history_availability.status}` "
                f"(reason: {escape_md_cell(rk.scan_history_availability.reason or 'None')}, "
                f"records: {rk.scan_history_availability.record_count})",
                "",
            ]
        )
        if rk.rejected_scan_opportunities:
            lines.extend(
                [
                    "| Opportunity ID | Strategy | Exchanges | Reason Codes | Theoretical Net Profit | Evaluated At (UTC) |",
                    "| --- | --- | --- | --- | --- | --- |",
                ]
            )
            for rej in rk.rejected_scan_opportunities:
                profit_str = _fmt_opt_decimal(rej.theoretical_net_profit, rej.currency or "")
                lines.append(
                    f"| {escape_md_cell(rej.opportunity_id)} | {escape_md_cell(rej.strategy)} | "
                    f"{escape_md_cell(', '.join(rej.exchange_ids))} | "
                    f"{escape_md_cell(', '.join(rej.reason_codes))} | "
                    f"{escape_md_cell(profit_str)} | "
                    f"{escape_md_cell(rej.evaluated_at_utc.isoformat())} |"
                )
            lines.append("")

    if meta.known_limitations:
        lines.extend(["## Known Limitations", ""])
        for lim in meta.known_limitations:
            lines.append(f"- {escape_md_cell(lim)}")
        lines.append("")

    return "\n".join(lines)
