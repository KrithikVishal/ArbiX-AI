"""Pure analyst report-bundle builders (Milestone 9.1).

Assembles the six Milestone 9.1 report sections directly from ``AnalyticsService``
results returned by ``AnalystDataAccess`` without duplicating any financial
accounting, fee, profitability, or balance-movement calculations.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from types import MappingProxyType

from app.analyst.data_access import AnalystDataAccess, validate_utc_period
from app.analyst.models import (
    ANALYST_REPORT_SCHEMA_VERSION,
    INDEPENDENT_TX_WARNING,
    AnalystExecutionSection,
    AnalystFeesSection,
    AnalystHistorySection,
    AnalystPositionsSection,
    AnalystProfitabilitySection,
    AnalystReportBundle,
    AnalystReportMetadata,
    AnalystSummarySection,
    SectionProvenance,
    SnapshotConsistencyMetadata,
)
from app.analytics.models import PortfolioProfitabilityReport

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


def _freeze_nested_currency_map(
    items: dict[str, MappingProxyType[str, Decimal]],
) -> MappingProxyType[str, MappingProxyType[str, Decimal]]:
    return MappingProxyType({k: MappingProxyType(dict(v)) for k, v in sorted(items.items())})


def _build_fees_section(report: PortfolioProfitabilityReport) -> AnalystFeesSection:
    """Project fee fields directly from ``PortfolioProfitabilityReport`` without recomputing."""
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
    """Project position and untracked-inventory records without cross-symbol aggregation."""
    has_untracked = bool(report.untracked_inventory)
    data_status = "partial" if has_untracked else "partial"
    # Even without untracked inventory, unrealized P&L is unavailable in Schema v1.
    note = _UNREALIZED_PNL_NOTE
    if has_untracked:
        note = (
            f"{_UNREALIZED_PNL_NOTE} Untracked sales are also present and excluded from "
            "realized P&L."
        )
    return AnalystPositionsSection(
        data_status=data_status,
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
    now: datetime | None = None,
) -> AnalystReportBundle:
    """Build an immutable 6-section Milestone 9.1 analyst report bundle.

    Executes 4 independent read-only ``AnalyticsService`` calls:
      1. ``summary`` (``section_read_sequence = 1``)
      2. ``profitability`` (``section_read_sequence = 2``; ``fees`` and ``positions``
         are projected directly from this same retrieved report and share ordinal ``2``)
      3. ``execution`` (``section_read_sequence = 3``)
      4. ``history`` (``section_read_sequence = 4``)

    Because each call uses its own deferred SQLite read transaction, the returned
    bundle explicitly sets ``is_atomic_snapshot = False`` with a mandatory warning.
    """
    period_start, period_end = validate_utc_period(since, until)

    summary_res = data_access.get_portfolio_summary(
        portfolio_id,
        section_read_sequence=1,
    )
    prof_res = data_access.get_profitability_report(
        portfolio_id,
        since=period_start,
        until=period_end,
        section_read_sequence=2,
    )
    exec_res = data_access.get_execution_performance(
        portfolio_id,
        since=period_start,
        until=period_end,
        section_read_sequence=3,
    )
    hist_res = data_access.get_historical_balance_report(
        portfolio_id,
        since=period_start,
        until=period_end,
        include_snapshots=include_snapshots,
        section_read_sequence=4,
    )

    summary_section = AnalystSummarySection(
        data_status="partial",
        snapshot=summary_res.report,
        unrealized_pnl_available=False,
        unrealized_pnl_status="unavailable",
        unrealized_pnl_note=_UNREALIZED_PNL_NOTE,
    )
    prof_section = AnalystProfitabilitySection(
        data_status="partial",
        report=prof_res.report,
        period_filter_semantics=_PROFITABILITY_PERIOD_SEMANTICS,
        unrealized_pnl_available=False,
        unrealized_pnl_status="unavailable",
    )
    fees_section = _build_fees_section(prof_res.report)
    positions_section = _build_positions_section(prof_res.report)
    exec_section = AnalystExecutionSection(
        data_status="available",
        report=exec_res.report,
        period_filter_semantics=_EXECUTION_PERIOD_SEMANTICS,
    )
    history_section = AnalystHistorySection(
        data_status="available",
        report=hist_res.report,
        period_filter_semantics=_HISTORY_PERIOD_SEMANTICS,
    )

    provenance = (
        SectionProvenance(
            section_name="summary",
            source="sqlite_analytics_service",
            retrieved_at_utc=summary_res.retrieved_at_utc,
            section_read_sequence=summary_res.section_read_sequence,
            available=True,
        ),
        SectionProvenance(
            section_name="profitability",
            source="sqlite_analytics_service",
            retrieved_at_utc=prof_res.retrieved_at_utc,
            section_read_sequence=prof_res.section_read_sequence,
            available=True,
            period_since_utc=period_start,
            period_until_utc=period_end,
        ),
        SectionProvenance(
            section_name="fees",
            source="sqlite_analytics_service",
            retrieved_at_utc=prof_res.retrieved_at_utc,
            section_read_sequence=prof_res.section_read_sequence,
            available=True,
            period_since_utc=period_start,
            period_until_utc=period_end,
        ),
        SectionProvenance(
            section_name="positions",
            source="sqlite_analytics_service",
            retrieved_at_utc=prof_res.retrieved_at_utc,
            section_read_sequence=prof_res.section_read_sequence,
            available=True,
        ),
        SectionProvenance(
            section_name="execution",
            source="sqlite_analytics_service",
            retrieved_at_utc=exec_res.retrieved_at_utc,
            section_read_sequence=exec_res.section_read_sequence,
            available=True,
            period_since_utc=period_start,
            period_until_utc=period_end,
        ),
        SectionProvenance(
            section_name="history",
            source="sqlite_analytics_service",
            retrieved_at_utc=hist_res.retrieved_at_utc,
            section_read_sequence=hist_res.section_read_sequence,
            available=True,
            period_since_utc=period_start,
            period_until_utc=period_end,
        ),
    )

    known_limitations = (
        INDEPENDENT_TX_WARNING,
        _UNREALIZED_PNL_NOTE,
        _PROFITABILITY_PERIOD_SEMANTICS,
        _EXECUTION_PERIOD_SEMANTICS,
        (
            "Historical balance movements reflect per-currency ledger movements "
            "(including base-asset inventory such as BTC/ETH), not fiat cash flow, "
            "profit, or portfolio equity."
        ),
        "Risk assessment and external scan-file ingestion are deferred to Milestone 9.2.",
    )

    generated_at = now if now is not None else datetime.now(timezone.utc)
    metadata = AnalystReportMetadata(
        report_schema_version=ANALYST_REPORT_SCHEMA_VERSION,
        generated_at_utc=generated_at,
        portfolio_id=portfolio_id,
        trading_mode="paper",
        database_path=data_access.database_path,
        snapshot_consistency=SnapshotConsistencyMetadata(
            mode="independent_read_transactions",
            is_atomic_snapshot=False,
            distinct_read_transactions=4,
            warning=INDEPENDENT_TX_WARNING,
        ),
        sections=provenance,
        known_limitations=known_limitations,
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
    )
