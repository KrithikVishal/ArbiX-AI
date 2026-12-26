"""Immutable view models for the Profitability Analytics page (Milestone 8.2).

Zero Streamlit imports. Reuses ``PortfolioProfitabilityReport`` directly without
recomputing P&L, double-counting fees, or combining unrelated currencies.
"""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict

from app.analytics.models import PortfolioProfitabilityReport
from app.dashboard.data_access import RetrievedReport
from app.dashboard.formatting import format_amount, format_currency_map, format_decimal

_UNREALIZED_UNAVAILABLE_TEXT = (
    "Unavailable — Schema v1 does not persist valuation timestamp or freshness metadata."
)
_PERIOD_FEE_DISCLOSURE = (
    "Reporting period filters apply to fill fees via fills.filled_at. "
    "Realized P&L always reflects current persisted position snapshots."
)


class ProfitabilityPositionRowVM(BaseModel):
    """Per-position profitability display row with explicit base/quote units."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_id: str
    symbol: str
    base_currency: str
    quote_currency: str
    quantity_text: str
    gross_quantity_acquired_text: str
    average_entry_price_text: str
    cost_basis_text: str
    realized_pnl_text: str
    unrealized_pnl_text: str = _UNREALIZED_UNAVAILABLE_TEXT
    unrealized_pnl_available: bool = False
    total_buy_fees_base_text: str
    total_buy_fees_quote_equiv_text: str
    untracked_sold_quantity_text: str
    has_tracked_inventory: bool
    has_untracked_sales: bool
    updated_at_utc: datetime


class UntrackedInventoryRowVM(BaseModel):
    """Display row for sold quantity exceeding tracked spot inventory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_id: str
    symbol: str
    base_currency: str
    quote_currency: str
    untracked_sold_quantity_text: str
    remaining_tracked_quantity_text: str
    has_tracked_inventory: bool
    updated_at_utc: datetime


class ExchangeProfitabilityRowVM(BaseModel):
    """Exchange-level profitability summary with currency-isolated mappings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_id: str
    position_count: int
    fill_count: int
    realized_pnl_entries: tuple[tuple[str, str], ...] = ()
    fees_entries: tuple[tuple[str, str], ...] = ()
    buy_fees_entries: tuple[tuple[str, str], ...] = ()
    sell_fees_entries: tuple[tuple[str, str], ...] = ()


class SymbolProfitabilityRowVM(BaseModel):
    """Symbol-level profitability summary with currency-isolated mappings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    base_currency: str
    quote_currency: str
    exchanges: tuple[str, ...] = ()
    position_count: int
    fill_count: int
    realized_pnl_entries: tuple[tuple[str, str], ...] = ()
    fees_entries: tuple[tuple[str, str], ...] = ()
    buy_fees_entries: tuple[tuple[str, str], ...] = ()
    sell_fees_entries: tuple[tuple[str, str], ...] = ()


class SideFeeRowVM(BaseModel):
    """Per-side (buy/sell) fee breakdown with currency-isolated amounts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    side: str
    fill_count: int
    fees_entries: tuple[tuple[str, str], ...] = ()


class ProfitabilityViewModel(BaseModel):
    """Immutable view model backing the Profitability Analytics page."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_id: str
    schema_version: int
    retrieved_at_utc: datetime
    period_start_utc: datetime | None = None
    period_end_utc: datetime | None = None
    period_disclosure_text: str = _PERIOD_FEE_DISCLOSURE
    realized_pnl_entries: tuple[tuple[str, str], ...] = ()
    fees_entries: tuple[tuple[str, str], ...] = ()
    buy_fees_entries: tuple[tuple[str, str], ...] = ()
    sell_fees_entries: tuple[tuple[str, str], ...] = ()
    positive_pnl_position_count: int = 0
    negative_pnl_position_count: int = 0
    zero_pnl_position_count: int = 0
    tracked_inventory_position_count: int = 0
    untracked_only_position_count: int = 0
    unrealized_pnl_available: bool = False
    unrealized_pnl_note: str = _UNREALIZED_UNAVAILABLE_TEXT
    positions: tuple[ProfitabilityPositionRowVM, ...] = ()
    untracked_inventory: tuple[UntrackedInventoryRowVM, ...] = ()
    by_exchange: tuple[ExchangeProfitabilityRowVM, ...] = ()
    by_symbol: tuple[SymbolProfitabilityRowVM, ...] = ()
    by_side_fees: tuple[SideFeeRowVM, ...] = ()
    accounting_conventions: tuple[str, ...] = ()
    data_limitations: tuple[str, ...] = ()


def build_profitability_view_model(
    retrieved: RetrievedReport[PortfolioProfitabilityReport],
) -> ProfitabilityViewModel:
    """Build an immutable ``ProfitabilityViewModel`` from an analytics report."""
    rep = retrieved.report
    retrieved_utc = retrieved.retrieved_at_utc.astimezone(timezone.utc)
    p_start = rep.period_start.astimezone(timezone.utc) if rep.period_start is not None else None
    p_end = rep.period_end.astimezone(timezone.utc) if rep.period_end is not None else None

    positions = tuple(
        ProfitabilityPositionRowVM(
            exchange_id=p.exchange_id,
            symbol=p.symbol,
            base_currency=p.base_currency,
            quote_currency=p.quote_currency,
            quantity_text=format_amount(p.quantity, p.base_currency),
            gross_quantity_acquired_text=format_amount(p.gross_quantity_acquired, p.base_currency),
            average_entry_price_text=format_amount(p.average_entry_price, p.quote_currency),
            cost_basis_text=format_amount(p.cost_basis, p.quote_currency),
            realized_pnl_text=format_amount(p.realized_pnl, p.quote_currency),
            unrealized_pnl_text=_UNREALIZED_UNAVAILABLE_TEXT,
            unrealized_pnl_available=False,
            total_buy_fees_base_text=format_amount(p.total_buy_fees_base, p.base_currency),
            total_buy_fees_quote_equiv_text=format_amount(
                p.total_buy_fees_quote_equivalent, p.quote_currency
            ),
            untracked_sold_quantity_text=format_decimal(p.untracked_sold_quantity),
            has_tracked_inventory=p.has_tracked_inventory,
            has_untracked_sales=p.has_untracked_sales,
            updated_at_utc=p.updated_at.astimezone(timezone.utc),
        )
        for p in rep.positions
    )

    untracked = tuple(
        UntrackedInventoryRowVM(
            exchange_id=u.exchange_id,
            symbol=u.symbol,
            base_currency=u.base_currency,
            quote_currency=u.quote_currency,
            untracked_sold_quantity_text=format_amount(u.untracked_sold_quantity, u.base_currency),
            remaining_tracked_quantity_text=format_amount(
                u.remaining_tracked_quantity, u.base_currency
            ),
            has_tracked_inventory=u.has_tracked_inventory,
            updated_at_utc=u.updated_at.astimezone(timezone.utc),
        )
        for u in rep.untracked_inventory
    )

    by_exchange = tuple(
        ExchangeProfitabilityRowVM(
            exchange_id=e.exchange_id,
            position_count=e.position_count,
            fill_count=e.fill_count,
            realized_pnl_entries=format_currency_map(e.realized_pnl_by_currency),
            fees_entries=format_currency_map(e.fees_by_currency),
            buy_fees_entries=format_currency_map(e.buy_fees_by_currency),
            sell_fees_entries=format_currency_map(e.sell_fees_by_currency),
        )
        for e in rep.by_exchange
    )

    by_symbol = tuple(
        SymbolProfitabilityRowVM(
            symbol=s.symbol,
            base_currency=s.base_currency,
            quote_currency=s.quote_currency,
            exchanges=s.exchanges,
            position_count=s.position_count,
            fill_count=s.fill_count,
            realized_pnl_entries=format_currency_map(s.realized_pnl_by_currency),
            fees_entries=format_currency_map(s.fees_by_currency),
            buy_fees_entries=format_currency_map(s.buy_fees_by_currency),
            sell_fees_entries=format_currency_map(s.sell_fees_by_currency),
        )
        for s in rep.by_symbol
    )

    by_side_fees = tuple(
        SideFeeRowVM(
            side=sf.side,
            fill_count=sf.fill_count,
            fees_entries=format_currency_map(sf.fees_by_currency),
        )
        for sf in rep.by_side_fees
    )

    return ProfitabilityViewModel(
        portfolio_id=rep.portfolio_id,
        schema_version=rep.schema_version,
        retrieved_at_utc=retrieved_utc,
        period_start_utc=p_start,
        period_end_utc=p_end,
        period_disclosure_text=_PERIOD_FEE_DISCLOSURE,
        realized_pnl_entries=format_currency_map(rep.realized_pnl_by_currency),
        fees_entries=format_currency_map(rep.fees_by_currency),
        buy_fees_entries=format_currency_map(rep.buy_fees_by_currency),
        sell_fees_entries=format_currency_map(rep.sell_fees_by_currency),
        positive_pnl_position_count=rep.positive_pnl_position_count,
        negative_pnl_position_count=rep.negative_pnl_position_count,
        zero_pnl_position_count=rep.zero_pnl_position_count,
        tracked_inventory_position_count=rep.tracked_inventory_position_count,
        untracked_only_position_count=rep.untracked_only_position_count,
        unrealized_pnl_available=False,
        unrealized_pnl_note=rep.unrealized_pnl_note or _UNREALIZED_UNAVAILABLE_TEXT,
        positions=positions,
        untracked_inventory=untracked,
        by_exchange=by_exchange,
        by_symbol=by_symbol,
        by_side_fees=by_side_fees,
        accounting_conventions=rep.accounting_conventions,
        data_limitations=rep.data_limitations,
    )
