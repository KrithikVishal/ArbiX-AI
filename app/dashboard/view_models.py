"""Immutable view models for the Portfolio Overview dashboard page (Milestone 8.1).

Transforms ``RetrievedReport[PortfolioAnalyticsSnapshot]`` into display-ready
structures without duplicating analytics calculations or combining currencies.
"""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict

from app.analytics.models import PortfolioAnalyticsSnapshot
from app.dashboard.data_access import RetrievedReport
from app.dashboard.formatting import format_amount, format_decimal

_UNREALIZED_UNAVAILABLE_TEXT = (
    "Unavailable — Schema v1 does not persist valuation timestamp or freshness metadata."
)


class BalanceRowViewModel(BaseModel):
    """Display row for a single ``(exchange_id, currency)`` balance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_id: str
    currency: str
    total_text: str
    available_text: str
    reserved_text: str
    updated_at_utc: datetime


class ExchangeBalancesViewModel(BaseModel):
    """Isolated balances grouped under one exchange (never mixes currencies)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_id: str
    balances: tuple[BalanceRowViewModel, ...] = ()


class PositionRowViewModel(BaseModel):
    """Display row for a single persisted spot position."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exchange_id: str
    symbol: str
    base_currency: str
    quote_currency: str
    quantity_text: str
    average_entry_price_text: str
    cost_basis_text: str
    realized_pnl_text: str
    unrealized_pnl_text: str
    unrealized_pnl_available: bool = False
    untracked_sold_quantity_text: str
    updated_at_utc: datetime


class PortfolioOverviewViewModel(BaseModel):
    """Immutable view model backing the Portfolio Overview page."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portfolio_id: str
    schema_version: int
    retrieved_at_utc: datetime
    total_executions: int
    total_orders: int
    total_fills: int
    ledger_entry_count: int
    exchanges: tuple[ExchangeBalancesViewModel, ...] = ()
    positions: tuple[PositionRowViewModel, ...] = ()
    unrealized_pnl_available: bool = False
    unrealized_pnl_status_text: str = _UNREALIZED_UNAVAILABLE_TEXT
    data_limitations: tuple[str, ...] = ()


def build_portfolio_overview_view_model(
    retrieved: RetrievedReport[PortfolioAnalyticsSnapshot],
) -> PortfolioOverviewViewModel:
    """Build an immutable ``PortfolioOverviewViewModel`` from an analytics snapshot."""
    snap = retrieved.report
    retrieved_utc = retrieved.retrieved_at_utc.astimezone(timezone.utc)

    by_ex: dict[str, list[BalanceRowViewModel]] = {}
    for bal in snap.current_balances:
        ex = bal.exchange_id.strip().lower()
        ccy = bal.currency.strip().upper()
        by_ex.setdefault(ex, []).append(
            BalanceRowViewModel(
                exchange_id=ex,
                currency=ccy,
                total_text=format_amount(bal.total, ccy),
                available_text=format_amount(bal.available, ccy),
                reserved_text=format_amount(bal.reserved, ccy),
                updated_at_utc=bal.updated_at.astimezone(timezone.utc),
            )
        )

    exchanges = tuple(
        ExchangeBalancesViewModel(
            exchange_id=ex,
            balances=tuple(sorted(by_ex[ex], key=lambda r: r.currency)),
        )
        for ex in sorted(by_ex.keys())
    )

    positions = tuple(
        PositionRowViewModel(
            exchange_id=pos.exchange_id.strip().lower(),
            symbol=pos.symbol.strip().upper(),
            base_currency=pos.base_currency.strip().upper(),
            quote_currency=pos.quote_currency.strip().upper(),
            quantity_text=format_amount(pos.quantity, pos.base_currency),
            average_entry_price_text=format_amount(pos.average_entry_price, pos.quote_currency),
            cost_basis_text=format_amount(pos.cost_basis, pos.quote_currency),
            realized_pnl_text=format_amount(pos.realized_pnl, pos.quote_currency),
            unrealized_pnl_text=_UNREALIZED_UNAVAILABLE_TEXT,
            unrealized_pnl_available=False,
            untracked_sold_quantity_text=format_decimal(pos.untracked_sold_quantity),
            updated_at_utc=pos.updated_at.astimezone(timezone.utc),
        )
        for pos in sorted(snap.positions, key=lambda p: (p.exchange_id.lower(), p.symbol.upper()))
    )

    return PortfolioOverviewViewModel(
        portfolio_id=snap.portfolio_id,
        schema_version=snap.schema_version,
        retrieved_at_utc=retrieved_utc,
        total_executions=snap.execution_counts.total_executions,
        total_orders=snap.total_orders,
        total_fills=snap.total_fills,
        ledger_entry_count=snap.ledger_entry_count,
        exchanges=exchanges,
        positions=positions,
        unrealized_pnl_available=False,
        unrealized_pnl_status_text=_UNREALIZED_UNAVAILABLE_TEXT,
        data_limitations=snap.data_limitations,
    )
