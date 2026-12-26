"""Profitability Analytics view-model tests (Milestone 8.2)."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from app.analytics.models import (
    ExchangeProfitabilityBreakdown,
    PortfolioProfitabilityReport,
    PositionProfitabilitySummary,
    SideFeeBreakdown,
    SymbolProfitabilityBreakdown,
    UntrackedInventorySummary,
)
from app.dashboard.data_access import RetrievedReport
from app.dashboard.profitability_view_models import (
    ProfitabilityViewModel,
    build_profitability_view_model,
)

T0 = datetime(2026, 9, 1, 12, 0, 0, tzinfo=timezone.utc)


def test_profitability_view_model_currency_isolation_and_unavailable_unrealized() -> None:
    report = PortfolioProfitabilityReport(
        portfolio_id="pf-p",
        schema_version=1,
        period_start=T0,
        period_end=None,
        realized_pnl_by_currency=MappingProxyType({"USDT": Decimal("125.50"), "EUR": Decimal("-42.25")}),
        fees_by_currency=MappingProxyType({"BTC": Decimal("0.001"), "USDT": Decimal("30.15")}),
        buy_fees_by_currency=MappingProxyType({"BTC": Decimal("0.001")}),
        sell_fees_by_currency=MappingProxyType({"USDT": Decimal("30.15")}),
        positive_pnl_position_count=1,
        negative_pnl_position_count=1,
        zero_pnl_position_count=1,
        tracked_inventory_position_count=1,
        untracked_only_position_count=1,
        positions=(
            PositionProfitabilitySummary(
                exchange_id="binance",
                symbol="BTC/USDT",
                base_currency="BTC",
                quote_currency="USDT",
                quantity=Decimal("0.499"),
                gross_quantity_acquired=Decimal("1"),
                average_entry_price=Decimal("60000"),
                cost_basis=Decimal("29940"),
                realized_pnl=Decimal("125.50"),
                unrealized_pnl=None,
                unrealized_pnl_available=False,
                total_buy_fees_base=Decimal("0.001"),
                total_buy_fees_quote_equivalent=Decimal("60"),
                untracked_sold_quantity=Decimal("0"),
                has_tracked_inventory=True,
                has_untracked_sales=False,
                updated_at=T0,
            ),
        ),
        untracked_inventory=(
            UntrackedInventorySummary(
                exchange_id="kraken",
                symbol="SOL/USDT",
                base_currency="SOL",
                quote_currency="USDT",
                untracked_sold_quantity=Decimal("5"),
                has_tracked_inventory=False,
                remaining_tracked_quantity=Decimal("0"),
                updated_at=T0,
            ),
        ),
        by_exchange=(
            ExchangeProfitabilityBreakdown(
                exchange_id="binance",
                position_count=1,
                fill_count=2,
                realized_pnl_by_currency=MappingProxyType({"USDT": Decimal("125.50")}),
                fees_by_currency=MappingProxyType({"BTC": Decimal("0.001"), "USDT": Decimal("30.15")}),
                buy_fees_by_currency=MappingProxyType({"BTC": Decimal("0.001")}),
                sell_fees_by_currency=MappingProxyType({"USDT": Decimal("30.15")}),
            ),
        ),
        by_symbol=(
            SymbolProfitabilityBreakdown(
                symbol="BTC/USDT",
                base_currency="BTC",
                quote_currency="USDT",
                exchanges=("binance",),
                position_count=1,
                fill_count=2,
                realized_pnl_by_currency=MappingProxyType({"USDT": Decimal("125.50")}),
                fees_by_currency=MappingProxyType({"BTC": Decimal("0.001"), "USDT": Decimal("30.15")}),
                buy_fees_by_currency=MappingProxyType({"BTC": Decimal("0.001")}),
                sell_fees_by_currency=MappingProxyType({"USDT": Decimal("30.15")}),
            ),
        ),
        by_side_fees=(
            SideFeeBreakdown(side="buy", fill_count=1, fees_by_currency=MappingProxyType({"BTC": Decimal("0.001")})),
        ),
        unrealized_pnl_available=False,
        unrealized_pnl_note="Unavailable — no freshness metadata.",
        accounting_conventions=("Realized P&L already includes fees.",),
        data_limitations=("Schema v1 stores current position snapshots only.",),
    )

    vm = build_profitability_view_model(RetrievedReport(report=report, retrieved_at_utc=T0))
    assert isinstance(vm, ProfitabilityViewModel)
    assert vm.realized_pnl_entries == (("EUR", "-42.25 EUR"), ("USDT", "125.5 USDT"))
    assert vm.unrealized_pnl_available is False
    assert "unavailable" in vm.unrealized_pnl_note.lower()
    assert "fills.filled_at" in vm.period_disclosure_text
    assert vm.positions[0].quantity_text == "0.499 BTC"
    assert vm.positions[0].realized_pnl_text == "125.5 USDT"
    assert vm.positions[0].untracked_sold_quantity_text == "0 BTC"
    assert vm.positions[0].unrealized_pnl_available is False
    assert vm.untracked_inventory[0].untracked_sold_quantity_text == "5 SOL"
    assert vm.untracked_inventory[0].has_tracked_inventory is False

    with pytest.raises(ValidationError):
        vm.positive_pnl_position_count = 99  # type: ignore[misc]


def test_profitability_view_model_empty_portfolio() -> None:
    report = PortfolioProfitabilityReport(portfolio_id="pf-empty", schema_version=1)
    vm = build_profitability_view_model(RetrievedReport(report=report, retrieved_at_utc=T0))
    assert vm.realized_pnl_entries == ()
    assert vm.fees_entries == ()
    assert vm.positions == ()
    assert vm.untracked_inventory == ()
    assert vm.unrealized_pnl_available is False
