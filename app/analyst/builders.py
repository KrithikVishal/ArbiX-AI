"""Pure analyst report-bundle builders (Milestones 9.1–9.2).

Assembles selected or full report sections directly from ``AnalyticsService``
results and persisted executed risk records without duplicating any financial
accounting, fee, profitability, or balance-movement calculations.
"""

from __future__ import annotations

from collections.abc import Collection
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType

from app.analyst.data_access import AnalystDataAccess, validate_utc_period
from app.analyst.models import (
    ANALYST_REPORT_SCHEMA_VERSION,
    EXECUTED_RISK_SCOPE_NOTE,
    INDEPENDENT_TX_WARNING,
    NO_DATABASE_READS_WARNING,
    AnalystExecutionSection,
    AnalystFeesSection,
    AnalystHistorySection,
    AnalystPositionsSection,
    AnalystProfitabilitySection,
    AnalystReportBundle,
    AnalystReportMetadata,
    AnalystRiskSection,
    AnalystSummarySection,
    ExecutedRiskAssessmentRecord,
    RejectedScanOpportunityRecord,
    ScanHistoryAvailability,
    SectionName,
    SectionProvenance,
    SnapshotConsistencyMetadata,
)
from app.analyst.scan_loader import load_scan_file
from app.analytics.models import PortfolioProfitabilityReport

ALL_SECTIONS: tuple[SectionName, ...] = (
    "summary",
    "profitability",
    "fees",
    "positions",
    "execution",
    "history",
    "risk_executed",
    "risk_scan_rejected",
)

CORE_M91_SECTIONS: tuple[SectionName, ...] = (
    "summary",
    "profitability",
    "fees",
    "positions",
    "execution",
    "history",
)

_UNREALIZED_PNL_NOTE = (
    "Unrealized P&L is unavailable in Schema v1 because current mark-to-market prices "
    "with verified freshness are not persisted in SQLite."
)

_PROFITABILITY_PERIOD_SEMANTICS = (
    "Optional since/until UTC bounds filter fill-level trading fees only. "
    "Realized P&L and positions reflect the current persisted portfolio snapshot."
)

_EXECUTION_PERIOD_SEMANTICS = (
    "Optional since/until UTC bounds filter executions by executions.started_at."
)

_HISTORY_PERIOD_SEMANTICS = (
    "Optional since/until UTC bounds filter ledger balance movements in authoritative "
    "seq_index order (non-monotonic timestamps reject time-windowed reconstruction). "
    "Reconciliation always validates full ledger history."
)

_RISK_PERIOD_SEMANTICS = (
    "Optional since/until UTC bounds filter persisted executed risk assessments by "
    "executions.started_at. External scan files are not filtered by execution window."
)


def _freeze_nested_currency_map(
    items: dict[str, MappingProxyType[str, Decimal]],
) -> MappingProxyType[str, MappingProxyType[str, Decimal]]:
    return MappingProxyType({k: MappingProxyType(dict(v)) for k, v in sorted(items.items())})


def _build_fees_section(report: PortfolioProfitabilityReport) -> AnalystFeesSection:
    exchange_fees = _freeze_nested_currency_map(
        {ex.exchange_id: ex.fees_by_currency for ex in report.by_exchange if ex.fees_by_currency}
    )
    symbol_fees = _freeze_nested_currency_map(
        {sym.symbol: sym.fees_by_currency for sym in report.by_symbol if sym.fees_by_currency}
    )
    return AnalystFeesSection(
        data_status="available",
        period_start=report.period_start,
        period_end=report.period_end,
        period_filter_semantics=_PROFITABILITY_PERIOD_SEMANTICS,
        fees_by_currency=report.fees_by_currency,
        buy_fees_by_currency=report.buy_fees_by_currency,
        sell_fees_by_currency=report.sell_fees_by_currency,
        by_side_fees=report.by_side_fees,
        exchange_fees=exchange_fees,
        symbol_fees=symbol_fees,
    )


def _build_positions_section(report: PortfolioProfitabilityReport) -> AnalystPositionsSection:
    has_untracked = bool(report.untracked_inventory)
    note = _UNREALIZED_PNL_NOTE
    if has_untracked:
        note = (
            f"{_UNREALIZED_PNL_NOTE} Untracked sales are also present and excluded from "
            "realized P&L."
        )
    return AnalystPositionsSection(
        data_status="partial",
        positions=report.positions,
        untracked_inventory=report.untracked_inventory,
        tracked_inventory_position_count=report.tracked_inventory_position_count,
        untracked_only_position_count=report.untracked_only_position_count,
        unrealized_pnl_available=False,
        unrealized_pnl_status="unavailable",
        unrealized_pnl_note=note,
    )


def build_analyst_report_bundle(
    data_access: AnalystDataAccess,
    portfolio_id: str,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
    include_snapshots: bool = False,
    sections: Collection[SectionName] | None = None,
    scan_file: str | Path | None = None,
    now: datetime | None = None,
) -> AnalystReportBundle:
    """Build an immutable analyst report bundle for selected or default sections.

    When ``sections`` is ``None``, builds the 6 Milestone 9.1 core sections for
    backward compatibility (and includes ``risk`` when ``risk_executed`` /
    ``risk_scan_rejected`` are requested or when ``scan_file`` is provided).
    Callers wanting the complete Milestone 9.2 report pass ``sections=ALL_SECTIONS``.
    """
    period_start, period_end = validate_utc_period(since, until)

    if sections is None:
        selected: set[SectionName] = set(CORE_M91_SECTIONS)
        if scan_file is not None:
            selected.update({"risk_executed", "risk_scan_rejected"})
    else:
        selected = set(sections)

    provenance: list[SectionProvenance] = []
    section_read_seq = 0
    db_read_tx_count = 0

    def _next_section_seq() -> int:
        nonlocal section_read_seq
        section_read_seq += 1
        return section_read_seq

    def _next_db_read_seq() -> int:
        nonlocal db_read_tx_count
        db_read_tx_count += 1
        return _next_section_seq()

    summary_section: AnalystSummarySection | None = None
    if "summary" in selected:
        summary_res = data_access.get_portfolio_summary(
            portfolio_id,
            section_read_sequence=_next_db_read_seq(),
        )
        summary_section = AnalystSummarySection(
            data_status="partial",
            snapshot=summary_res.report,
            unrealized_pnl_available=False,
            unrealized_pnl_status="unavailable",
            unrealized_pnl_note=_UNREALIZED_PNL_NOTE,
        )
        provenance.append(
            SectionProvenance(
                section_name="summary",
                source="sqlite_analytics_service",
                retrieved_at_utc=summary_res.retrieved_at_utc,
                section_read_sequence=summary_res.section_read_sequence,
                available=True,
            )
        )

    prof_section: AnalystProfitabilitySection | None = None
    fees_section: AnalystFeesSection | None = None
    positions_section: AnalystPositionsSection | None = None
    need_prof = bool({"profitability", "fees", "positions"} & selected)
    if need_prof:
        prof_res = data_access.get_profitability_report(
            portfolio_id,
            since=period_start,
            until=period_end,
            section_read_sequence=_next_db_read_seq(),
        )
        if "profitability" in selected:
            prof_section = AnalystProfitabilitySection(
                data_status="partial",
                report=prof_res.report,
                period_filter_semantics=_PROFITABILITY_PERIOD_SEMANTICS,
                unrealized_pnl_available=False,
                unrealized_pnl_status="unavailable",
            )
            provenance.append(
                SectionProvenance(
                    section_name="profitability",
                    source="sqlite_analytics_service",
                    retrieved_at_utc=prof_res.retrieved_at_utc,
                    section_read_sequence=prof_res.section_read_sequence,
                    available=True,
                    period_since_utc=period_start,
                    period_until_utc=period_end,
                )
            )
        if "fees" in selected:
            fees_section = _build_fees_section(prof_res.report)
            provenance.append(
                SectionProvenance(
                    section_name="fees",
                    source="sqlite_analytics_service",
                    retrieved_at_utc=prof_res.retrieved_at_utc,
                    section_read_sequence=prof_res.section_read_sequence,
                    available=True,
                    period_since_utc=period_start,
                    period_until_utc=period_end,
                )
            )
        if "positions" in selected:
            positions_section = _build_positions_section(prof_res.report)
            provenance.append(
                SectionProvenance(
                    section_name="positions",
                    source="sqlite_analytics_service",
                    retrieved_at_utc=prof_res.retrieved_at_utc,
                    section_read_sequence=prof_res.section_read_sequence,
                    available=True,
                )
            )

    exec_section: AnalystExecutionSection | None = None
    if "execution" in selected:
        exec_res = data_access.get_execution_performance(
            portfolio_id,
            since=period_start,
            until=period_end,
            section_read_sequence=_next_db_read_seq(),
        )
        exec_section = AnalystExecutionSection(
            data_status="available",
            report=exec_res.report,
            period_filter_semantics=_EXECUTION_PERIOD_SEMANTICS,
        )
        provenance.append(
            SectionProvenance(
                section_name="execution",
                source="sqlite_analytics_service",
                retrieved_at_utc=exec_res.retrieved_at_utc,
                section_read_sequence=exec_res.section_read_sequence,
                available=True,
                period_since_utc=period_start,
                period_until_utc=period_end,
            )
        )

    history_section: AnalystHistorySection | None = None
    if "history" in selected:
        hist_res = data_access.get_historical_balance_report(
            portfolio_id,
            since=period_start,
            until=period_end,
            include_snapshots=include_snapshots,
            section_read_sequence=_next_db_read_seq(),
        )
        history_section = AnalystHistorySection(
            data_status="available",
            report=hist_res.report,
            period_filter_semantics=_HISTORY_PERIOD_SEMANTICS,
        )
        provenance.append(
            SectionProvenance(
                section_name="history",
                source="sqlite_analytics_service",
                retrieved_at_utc=hist_res.retrieved_at_utc,
                section_read_sequence=hist_res.section_read_sequence,
                available=True,
                period_since_utc=period_start,
                period_until_utc=period_end,
            )
        )

    risk_section: AnalystRiskSection | None = None
    if {"risk_executed", "risk_scan_rejected"} & selected:
        executed_records: tuple[ExecutedRiskAssessmentRecord, ...] = ()
        if "risk_executed" in selected:
            risk_res = data_access.get_executed_risk_assessments(
                portfolio_id,
                since=period_start,
                until=period_end,
                section_read_sequence=_next_db_read_seq(),
            )
            executed_records = risk_res.report
            provenance.append(
                SectionProvenance(
                    section_name="risk_executed",
                    source="sqlite_executions_table",
                    retrieved_at_utc=risk_res.retrieved_at_utc,
                    section_read_sequence=risk_res.section_read_sequence,
                    available=True,
                    period_since_utc=period_start,
                    period_until_utc=period_end,
                )
            )

        rejected_records: tuple[RejectedScanOpportunityRecord, ...] = ()
        scan_avail = ScanHistoryAvailability(
            status="unavailable",
            reason="NO_SCAN_FILE_PROVIDED",
            record_count=0,
        )
        if "risk_scan_rejected" in selected:
            if scan_file is not None:
                resolved_scan, envelope = load_scan_file(
                    scan_file,
                    protected_paths=data_access.protected_paths,
                )
                rejected_records = envelope.rejected_opportunities
                scan_avail = ScanHistoryAvailability(
                    status="available",
                    scan_file_path=str(resolved_scan),
                    scanned_at_utc=envelope.scanned_at_utc,
                    record_count=len(rejected_records),
                )
                provenance.append(
                    SectionProvenance(
                        section_name="risk_scan_rejected",
                        source="scan_json_file",
                        retrieved_at_utc=datetime.now(timezone.utc),
                        # External scan JSON retrieval must NEVER increment db_read_tx_count.
                        section_read_sequence=_next_section_seq(),
                        available=True,
                    )
                )
            else:
                provenance.append(
                    SectionProvenance(
                        section_name="risk_scan_rejected",
                        source="unavailable",
                        available=False,
                        unavailable_reason="NO_SCAN_FILE_PROVIDED",
                    )
                )

        risk_status = "available" if scan_avail.status == "available" and "risk_executed" in selected else "partial"
        risk_section = AnalystRiskSection(
            data_status=risk_status,
            executed_risk_scope_note=EXECUTED_RISK_SCOPE_NOTE,
            executed_risk_assessments=executed_records,
            rejected_scan_opportunities=rejected_records,
            scan_history_availability=scan_avail,
            period_filter_semantics=_RISK_PERIOD_SEMANTICS,
        )

    if db_read_tx_count == 0:
        consistency = SnapshotConsistencyMetadata(
            mode="no_database_reads",
            is_atomic_snapshot=False,
            distinct_read_transactions=0,
            warning=NO_DATABASE_READS_WARNING,
        )
    elif db_read_tx_count == 1:
        consistency = SnapshotConsistencyMetadata(
            mode="single_transaction",
            is_atomic_snapshot=True,
            distinct_read_transactions=1,
            warning=None,
        )
    else:
        consistency = SnapshotConsistencyMetadata(
            mode="independent_read_transactions",
            is_atomic_snapshot=False,
            distinct_read_transactions=db_read_tx_count,
            warning=INDEPENDENT_TX_WARNING,
        )

    known_limitations: list[str] = []
    if db_read_tx_count == 0:
        known_limitations.append(NO_DATABASE_READS_WARNING)
    elif db_read_tx_count >= 2:
        known_limitations.append(INDEPENDENT_TX_WARNING)
    known_limitations.extend(
        [
            _UNREALIZED_PNL_NOTE,
            _PROFITABILITY_PERIOD_SEMANTICS,
            _EXECUTION_PERIOD_SEMANTICS,
            (
                "Historical balance movements reflect per-currency ledger movements "
                "(including base-asset inventory such as BTC/ETH), not fiat cash flow, "
                "profit, or portfolio equity."
            ),
            EXECUTED_RISK_SCOPE_NOTE,
            (
                "Realized P&L reflects settled paper-trade accounting; theoretical "
                "opportunity profit from risk assessments or scan files is not realized P&L."
            ),
        ]
    )

    generated_at = now if now is not None else datetime.now(timezone.utc)
    metadata = AnalystReportMetadata(
        report_schema_version=ANALYST_REPORT_SCHEMA_VERSION,
        generated_at_utc=generated_at,
        portfolio_id=portfolio_id,
        trading_mode="paper",
        database_path=data_access.database_path,
        snapshot_consistency=consistency,
        sections=tuple(provenance),
        known_limitations=tuple(known_limitations),
        trust_boundary="untrusted_external_data",
    )

    return AnalystReportBundle(
        metadata=metadata,
        summary=summary_section,
        profitability=prof_section,
        fees=fees_section,
        execution=exec_section,
        positions=positions_section,
        history=history_section,
        risk=risk_section,
    )
