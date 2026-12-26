"""Read-only analytics service orchestrating repository queries and exact Decimal metrics."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from types import MappingProxyType

from app.analytics.exceptions import PortfolioNotFoundError
from app.analytics.metrics import compute_fill_ratio, compute_unfilled_quantity
from app.analytics.models import (
    ExchangeAnalyticsBreakdown,
    HistoricalBalanceRecord,
    HistoricalLedgerEntryRecord,
    PortfolioAnalyticsSnapshot,
    QuantityBreakdown,
    SymbolAnalyticsBreakdown,
)
from app.analytics.repository import AnalyticsRepository
from app.database.connection import DatabaseConnection
from app.trading.fees import parse_spot_symbol


class AnalyticsService:
    """Read-only analytical facade over persisted ArbiX AI paper-trading data."""

    def __init__(
        self,
        db: DatabaseConnection,
        *,
        repository: AnalyticsRepository | None = None,
    ) -> None:
        self._db = db
        self._repo = repository or AnalyticsRepository(db)

    def list_portfolio_ids(self) -> list[str]:
        """List persisted portfolio IDs without modifying the database."""
        return self._repo.list_portfolio_ids()

    def get_portfolio_analytics(self, portfolio_id: str) -> PortfolioAnalyticsSnapshot:
        """Compute a consistent, read-only analytical snapshot for ``portfolio_id``."""
        with self._db.read_transaction() as conn:
            schema_version = self._repo.get_schema_version(conn)
            if not self._repo.portfolio_exists(conn, portfolio_id):
                raise PortfolioNotFoundError(
                    f"PORTFOLIO_NOT_FOUND: portfolio '{portfolio_id}' does not exist."
                )

            exec_counts = self._repo.get_execution_counts(conn, portfolio_id)
            total_orders = self._repo.get_order_count(conn, portfolio_id)
            total_fills = self._repo.get_fill_count(conn, portfolio_id)
            ledger_entry_count = self._repo.get_ledger_entry_count(conn, portfolio_id)
            timings = tuple(self._repo.list_execution_timings(conn, portfolio_id))
            orders = self._repo.list_orders_for_analytics(conn, portfolio_id)
            fills = self._repo.list_fills_for_analytics(conn, portfolio_id)
            initial_balances = self._repo.get_initial_balances(conn, portfolio_id)
            current_balances = tuple(self._repo.get_current_balances(conn, portfolio_id))
            positions = tuple(self._repo.get_positions(conn, portfolio_id))

        # Per-exchange aggregation
        ex_orders: dict[str, int] = {}
        ex_fills: dict[str, int] = {}
        ex_symbols: dict[str, set[str]] = {}
        ex_req_qty: dict[str, dict[str, Decimal]] = {}
        ex_fill_qty: dict[str, dict[str, Decimal]] = {}
        ex_fees: dict[str, dict[str, Decimal]] = {}
        ex_buy_fees: dict[str, dict[str, Decimal]] = {}
        ex_sell_fees: dict[str, dict[str, Decimal]] = {}

        # Per-symbol aggregation
        sym_exchanges: dict[str, set[str]] = {}
        sym_orders: dict[str, int] = {}
        sym_fills: dict[str, int] = {}
        sym_req_qty: dict[str, Decimal] = {}
        sym_fill_qty: dict[str, Decimal] = {}
        sym_notional: dict[str, Decimal] = {}
        sym_fees: dict[str, dict[str, Decimal]] = {}
        sym_buy_fees: dict[str, dict[str, Decimal]] = {}
        sym_sell_fees: dict[str, dict[str, Decimal]] = {}

        # Global fee totals (strictly grouped by currency)
        total_fees: dict[str, Decimal] = {}
        total_buy_fees: dict[str, Decimal] = {}
        total_sell_fees: dict[str, Decimal] = {}

        for o in orders:
            ex = str(o["exchange_id"]).lower()
            sym = str(o["symbol"]).upper()
            qty: Decimal = o["requested_quantity"]  # type: ignore[assignment]

            ex_orders[ex] = ex_orders.get(ex, 0) + 1
            ex_symbols.setdefault(ex, set()).add(sym)
            ex_req_qty.setdefault(ex, {})[sym] = ex_req_qty.get(ex, {}).get(sym, Decimal("0")) + qty

            sym_exchanges.setdefault(sym, set()).add(ex)
            sym_orders[sym] = sym_orders.get(sym, 0) + 1
            sym_req_qty[sym] = sym_req_qty.get(sym, Decimal("0")) + qty

        for f in fills:
            ex = str(f["exchange_id"]).lower()
            sym = str(f["symbol"]).upper()
            side = str(f["side"]).lower()
            f_qty: Decimal = f["filled_quantity"]  # type: ignore[assignment]
            f_price: Decimal = f["fill_price"]  # type: ignore[assignment]
            fee_amt: Decimal = f["fee_amount"]  # type: ignore[assignment]
            fee_ccy = str(f["fee_currency"]).upper()
            notional = f_qty * f_price

            ex_fills[ex] = ex_fills.get(ex, 0) + 1
            ex_symbols.setdefault(ex, set()).add(sym)
            ex_fill_qty.setdefault(ex, {})[sym] = ex_fill_qty.get(ex, {}).get(sym, Decimal("0")) + f_qty
            ex_fees.setdefault(ex, {})[fee_ccy] = ex_fees.get(ex, {}).get(fee_ccy, Decimal("0")) + fee_amt

            sym_exchanges.setdefault(sym, set()).add(ex)
            sym_fills[sym] = sym_fills.get(sym, 0) + 1
            sym_fill_qty[sym] = sym_fill_qty.get(sym, Decimal("0")) + f_qty
            sym_notional[sym] = sym_notional.get(sym, Decimal("0")) + notional
            sym_fees.setdefault(sym, {})[fee_ccy] = sym_fees.get(sym, {}).get(fee_ccy, Decimal("0")) + fee_amt

            total_fees[fee_ccy] = total_fees.get(fee_ccy, Decimal("0")) + fee_amt
            if side == "buy":
                ex_buy_fees.setdefault(ex, {})[fee_ccy] = ex_buy_fees.get(ex, {}).get(fee_ccy, Decimal("0")) + fee_amt
                sym_buy_fees.setdefault(sym, {})[fee_ccy] = sym_buy_fees.get(sym, {}).get(fee_ccy, Decimal("0")) + fee_amt
                total_buy_fees[fee_ccy] = total_buy_fees.get(fee_ccy, Decimal("0")) + fee_amt
            elif side == "sell":
                ex_sell_fees.setdefault(ex, {})[fee_ccy] = ex_sell_fees.get(ex, {}).get(fee_ccy, Decimal("0")) + fee_amt
                sym_sell_fees.setdefault(sym, {})[fee_ccy] = sym_sell_fees.get(sym, {}).get(fee_ccy, Decimal("0")) + fee_amt
                total_sell_fees[fee_ccy] = total_sell_fees.get(fee_ccy, Decimal("0")) + fee_amt

        exchange_breakdowns = tuple(
            ExchangeAnalyticsBreakdown(
                exchange_id=ex,
                order_count=ex_orders.get(ex, 0),
                fill_count=ex_fills.get(ex, 0),
                symbols=tuple(sorted(ex_symbols.get(ex, set()))),
                requested_quantity_by_symbol=MappingProxyType(ex_req_qty.get(ex, {})),
                filled_quantity_by_symbol=MappingProxyType(ex_fill_qty.get(ex, {})),
                fees_by_currency=MappingProxyType(ex_fees.get(ex, {})),
                buy_fees_by_currency=MappingProxyType(ex_buy_fees.get(ex, {})),
                sell_fees_by_currency=MappingProxyType(ex_sell_fees.get(ex, {})),
            )
            for ex in sorted(set(ex_orders.keys()) | set(ex_fills.keys()))
        )

        symbol_breakdowns: list[SymbolAnalyticsBreakdown] = []
        quantity_breakdowns: list[QuantityBreakdown] = []
        for sym in sorted(set(sym_orders.keys()) | set(sym_fills.keys())):
            base, quote = parse_spot_symbol(sym)
            req_q = sym_req_qty.get(sym, Decimal("0"))
            fill_q = sym_fill_qty.get(sym, Decimal("0"))
            unfilled_q = compute_unfilled_quantity(req_q, fill_q)
            ratio = compute_fill_ratio(fill_q, req_q)
            symbol_breakdowns.append(
                SymbolAnalyticsBreakdown(
                    symbol=sym,
                    base_currency=base,
                    quote_currency=quote,
                    exchanges=tuple(sorted(sym_exchanges.get(sym, set()))),
                    order_count=sym_orders.get(sym, 0),
                    fill_count=sym_fills.get(sym, 0),
                    requested_quantity=req_q,
                    filled_quantity=fill_q,
                    unfilled_quantity=unfilled_q,
                    fill_ratio=ratio,
                    executed_notional_quote=sym_notional.get(sym, Decimal("0")),
                    fees_by_currency=MappingProxyType(sym_fees.get(sym, {})),
                    buy_fees_by_currency=MappingProxyType(sym_buy_fees.get(sym, {})),
                    sell_fees_by_currency=MappingProxyType(sym_sell_fees.get(sym, {})),
                )
            )
            quantity_breakdowns.append(
                QuantityBreakdown(
                    symbol=sym,
                    base_currency=base,
                    quote_currency=quote,
                    order_count=sym_orders.get(sym, 0),
                    fill_count=sym_fills.get(sym, 0),
                    requested_quantity=req_q,
                    filled_quantity=fill_q,
                    unfilled_quantity=unfilled_q,
                    fill_ratio=ratio,
                )
            )

        realized_by_ccy: dict[str, Decimal] = {}
        for pos in positions:
            realized_by_ccy[pos.quote_currency] = (
                realized_by_ccy.get(pos.quote_currency, Decimal("0")) + pos.realized_pnl
            )

        limitations: list[str] = [
            "Expected arbitrage profit from risk_assessment is NOT reported as realized P&L.",
            "Unrealized P&L is not computed without fresh market valuation snapshots.",
            "Unrelated currencies are never aggregated into a single portfolio total.",
            "Schema v1 stores current balance snapshots rather than historical point-in-time balance snapshots.",
        ]

        return PortfolioAnalyticsSnapshot(
            portfolio_id=portfolio_id,
            schema_version=schema_version,
            execution_counts=exec_counts,
            total_orders=total_orders,
            total_fills=total_fills,
            execution_timings=timings,
            exchange_breakdowns=exchange_breakdowns,
            symbol_breakdowns=tuple(symbol_breakdowns),
            quantity_breakdowns=tuple(quantity_breakdowns),
            initial_balances=MappingProxyType(initial_balances),
            current_balances=current_balances,
            positions=positions,
            realized_pnl_by_currency=MappingProxyType(realized_by_ccy),
            fees_by_currency=MappingProxyType(total_fees),
            buy_fees_by_currency=MappingProxyType(total_buy_fees),
            sell_fees_by_currency=MappingProxyType(total_sell_fees),
            ledger_entry_count=ledger_entry_count,
            data_limitations=tuple(limitations),
        )

    def get_balance_history(self, portfolio_id: str) -> list[HistoricalBalanceRecord]:
        """Return current persisted balance records for ``portfolio_id`` (read-only)."""
        with self._db.read_transaction() as conn:
            if not self._repo.portfolio_exists(conn, portfolio_id):
                raise PortfolioNotFoundError(
                    f"PORTFOLIO_NOT_FOUND: portfolio '{portfolio_id}' does not exist."
                )
            return self._repo.get_current_balances(conn, portfolio_id)

    def get_ledger_history(
        self,
        portfolio_id: str,
        *,
        entry_type: str | None = None,
        exchange_id: str | None = None,
        currency: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = None,
    ) -> list[HistoricalLedgerEntryRecord]:
        """Return filtered persisted ledger entries in sequence order (read-only)."""
        with self._db.read_transaction() as conn:
            if not self._repo.portfolio_exists(conn, portfolio_id):
                raise PortfolioNotFoundError(
                    f"PORTFOLIO_NOT_FOUND: portfolio '{portfolio_id}' does not exist."
                )
            return self._repo.get_ledger_entries(
                conn,
                portfolio_id,
                entry_type=entry_type,
                exchange_id=exchange_id,
                currency=currency,
                since=since,
                until=until,
                limit=limit,
            )
