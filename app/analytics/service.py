"""Read-only analytics service orchestrating repository queries and exact Decimal metrics."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from types import MappingProxyType

from app.analytics.exceptions import PortfolioNotFoundError
from app.analytics.metrics import (
    compute_average_decimal,
    compute_duration_statistics,
    compute_fill_ratio,
    compute_fill_ratio_distribution,
    compute_rate,
    compute_unfilled_quantity,
)
from app.analytics.models import (
    ExchangeAnalyticsBreakdown,
    ExchangeOrderPerformance,
    ExecutionLegMetric,
    ExecutionPerformanceReport,
    ExecutionRates,
    HistoricalBalanceRecord,
    HistoricalLedgerEntryRecord,
    MultiLegExecutionQuality,
    OrderPerformanceMetric,
    PortfolioAnalyticsSnapshot,
    QuantityBreakdown,
    SideOrderPerformance,
    SymbolAnalyticsBreakdown,
    SymbolOrderPerformance,
)
from app.analytics.repository import AnalyticsRepository
from app.data.models import _normalize_utc_timestamp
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

    def get_execution_performance_report(
        self,
        portfolio_id: str,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> ExecutionPerformanceReport:
        """Compute a read-only Milestone 7.1 execution performance report.

        Reads executions, orders, and fills in a single consistent SQLite read
        snapshot. Supports optional UTC time-period filtering on ``started_at``.
        Never aggregates quantities across different symbols and never treats
        missing durations or zero-quantity orders as zero values.
        """
        period_start = _normalize_utc_timestamp(since) if since is not None else None
        period_end = _normalize_utc_timestamp(until) if until is not None else None

        with self._db.read_transaction() as conn:
            if not self._repo.portfolio_exists(conn, portfolio_id):
                raise PortfolioNotFoundError(
                    f"PORTFOLIO_NOT_FOUND: portfolio '{portfolio_id}' does not exist."
                )
            all_timings = self._repo.list_execution_timings(conn, portfolio_id)
            all_orders = self._repo.list_orders_for_analytics(conn, portfolio_id)
            all_fills = self._repo.list_fills_for_analytics(conn, portfolio_id)

        # Optional time-window filter on execution started_at
        timings = [
            t
            for t in all_timings
            if (period_start is None or t.started_at >= period_start)
            and (period_end is None or t.started_at <= period_end)
        ]
        included_exec_ids = {t.execution_id for t in timings}
        orders = [o for o in all_orders if str(o["execution_id"]) in included_exec_ids]
        fills = [f for f in all_fills if str(f["execution_id"]) in included_exec_ids]

        # Execution counts & rates
        total_exec = len(timings)
        by_status: dict[str, int] = {}
        by_outcome: dict[str, int] = {}
        completed = 0
        partial = 0
        failed = 0
        cancelled = 0
        pending = 0
        residual_exp = 0

        for t in timings:
            by_status[t.status] = by_status.get(t.status, 0) + 1
            by_outcome[t.outcome] = by_outcome.get(t.outcome, 0) + 1
            if t.status == "completed":
                completed += 1
            elif t.status == "partially_executed":
                partial += 1
            elif t.status == "failed":
                failed += 1
            elif t.status == "cancelled":
                cancelled += 1
            elif t.status == "pending":
                pending += 1
            if t.has_residual_exposure:
                residual_exp += 1

        terminal_exec = completed + failed + cancelled
        rates = ExecutionRates(
            total_executions=total_exec,
            terminal_executions=terminal_exec,
            pending_executions=pending,
            completed_executions=completed,
            partially_executed_executions=partial,
            failed_executions=failed,
            cancelled_executions=cancelled,
            executions_with_residual_exposure=residual_exp,
            completion_rate=compute_rate(completed, total_exec),
            partial_execution_rate=compute_rate(partial, total_exec),
            failure_rate=compute_rate(failed, total_exec),
            cancellation_rate=compute_rate(cancelled, total_exec),
            residual_exposure_rate=compute_rate(residual_exp, total_exec),
            terminal_completion_rate=compute_rate(completed, terminal_exec),
        )

        duration_stats = compute_duration_statistics([t.duration_seconds for t in timings])

        # Group fills by order_id for exact per-order metrics
        filled_qty_by_order: dict[str, Decimal] = {}
        fill_count_by_order: dict[str, int] = {}
        for f in fills:
            oid = str(f["order_id"])
            f_qty: Decimal = f["filled_quantity"]  # type: ignore[assignment]
            filled_qty_by_order[oid] = filled_qty_by_order.get(oid, Decimal("0")) + f_qty
            fill_count_by_order[oid] = fill_count_by_order.get(oid, 0) + 1

        order_metrics: list[OrderPerformanceMetric] = []
        valid_ratios: list[Decimal] = []
        all_ratios: list[Decimal | None] = []
        fully_filled = 0
        partially_filled = 0
        unfilled = 0

        orders_by_exec: dict[str, list[OrderPerformanceMetric]] = {}
        ex_groups: dict[str, list[OrderPerformanceMetric]] = {}
        sym_groups: dict[str, list[OrderPerformanceMetric]] = {}
        side_groups: dict[str, list[OrderPerformanceMetric]] = {}

        for o in orders:
            oid = str(o["order_id"])
            exec_id = str(o["execution_id"])
            ex = str(o["exchange_id"]).lower()
            sym = str(o["symbol"]).upper()
            side = str(o["side"]).lower()
            status = str(o["status"])
            req_qty: Decimal = o["requested_quantity"]  # type: ignore[assignment]
            fill_qty = filled_qty_by_order.get(oid, Decimal("0"))
            unfilled_qty = compute_unfilled_quantity(req_qty, fill_qty)
            ratio = compute_fill_ratio(fill_qty, req_qty)

            if req_qty > Decimal("0") and fill_qty == req_qty:
                fully_filled += 1
            elif fill_qty > Decimal("0") and req_qty > Decimal("0") and fill_qty < req_qty:
                partially_filled += 1
            else:
                unfilled += 1

            all_ratios.append(ratio)
            if ratio is not None:
                valid_ratios.append(ratio)

            metric = OrderPerformanceMetric(
                order_id=oid,
                execution_id=exec_id,
                exchange_id=ex,
                symbol=sym,
                side=side,
                status=status,
                requested_quantity=req_qty,
                filled_quantity=fill_qty,
                unfilled_quantity=unfilled_qty,
                fill_ratio=ratio,
            )
            order_metrics.append(metric)
            orders_by_exec.setdefault(exec_id, []).append(metric)
            ex_groups.setdefault(ex, []).append(metric)
            sym_groups.setdefault(sym, []).append(metric)
            side_groups.setdefault(side, []).append(metric)

        # Multi-leg execution quality (never sums quantities across symbols)
        multi_leg_quality: list[MultiLegExecutionQuality] = []
        for t in timings:
            exec_orders = orders_by_exec.get(t.execution_id, [])
            if not exec_orders:
                multi_leg_quality.append(
                    MultiLegExecutionQuality(
                        execution_id=t.execution_id,
                        opportunity_id=t.opportunity_id,
                        status=t.status,
                        outcome=t.outcome,
                        legs_available=False,
                        leg_count=0,
                    )
                )
                continue

            legs: list[ExecutionLegMetric] = []
            l_filled = 0
            l_partial = 0
            l_unfilled = 0
            leg_classifications: set[str] = set()
            for om in exec_orders:
                leg = ExecutionLegMetric(
                    order_id=om.order_id,
                    exchange_id=om.exchange_id,
                    symbol=om.symbol,
                    side=om.side,
                    status=om.status,
                    requested_quantity=om.requested_quantity,
                    filled_quantity=om.filled_quantity,
                    unfilled_quantity=om.unfilled_quantity,
                    fill_ratio=om.fill_ratio,
                )
                legs.append(leg)
                if om.requested_quantity > Decimal("0") and om.filled_quantity == om.requested_quantity:
                    l_filled += 1
                    leg_classifications.add("fully_filled")
                elif om.filled_quantity > Decimal("0") and om.requested_quantity > Decimal("0") and om.filled_quantity < om.requested_quantity:
                    l_partial += 1
                    leg_classifications.add("partially_filled")
                else:
                    l_unfilled += 1
                    leg_classifications.add("unfilled")

            comparable_legs = [lg for lg in legs if lg.fill_ratio is not None]
            least_leg = (
                min(comparable_legs, key=lambda lg: (lg.fill_ratio, lg.order_id))  # type: ignore[arg-type]
                if comparable_legs
                else None
            )
            all_filled_flag = l_filled == len(legs)
            mixed_flag = len(legs) >= 2 and len(leg_classifications) > 1

            multi_leg_quality.append(
                MultiLegExecutionQuality(
                    execution_id=t.execution_id,
                    opportunity_id=t.opportunity_id,
                    status=t.status,
                    outcome=t.outcome,
                    legs_available=True,
                    leg_count=len(legs),
                    filled_leg_count=l_filled,
                    partially_filled_leg_count=l_partial,
                    unfilled_leg_count=l_unfilled,
                    all_legs_filled=all_filled_flag,
                    has_mixed_leg_fills=mixed_flag,
                    least_filled_leg=least_leg,
                    legs=tuple(legs),
                )
            )

        def _classify_group(
            group: list[OrderPerformanceMetric],
        ) -> tuple[int, int, int, int, Decimal | None]:
            fc = sum(fill_count_by_order.get(m.order_id, 0) for m in group)
            ff = sum(1 for m in group if m.requested_quantity > Decimal("0") and m.filled_quantity == m.requested_quantity)
            pf = sum(1 for m in group if m.filled_quantity > Decimal("0") and m.requested_quantity > Decimal("0") and m.filled_quantity < m.requested_quantity)
            uf = len(group) - ff - pf
            rats = [m.fill_ratio for m in group if m.fill_ratio is not None]
            return fc, ff, pf, uf, compute_average_decimal(rats)

        by_exchange = tuple(
            ExchangeOrderPerformance(
                exchange_id=ex,
                order_count=len(grp),
                fill_count=vals[0],
                fully_filled_orders=vals[1],
                partially_filled_orders=vals[2],
                unfilled_orders=vals[3],
                average_fill_ratio=vals[4],
            )
            for ex in sorted(ex_groups.keys())
            for grp in (ex_groups[ex],)
            for vals in (_classify_group(grp),)
        )

        by_symbol = tuple(
            SymbolOrderPerformance(
                symbol=sym,
                order_count=len(grp),
                fill_count=vals[0],
                fully_filled_orders=vals[1],
                partially_filled_orders=vals[2],
                unfilled_orders=vals[3],
                requested_quantity=sum((m.requested_quantity for m in grp), Decimal("0")),
                filled_quantity=sum((m.filled_quantity for m in grp), Decimal("0")),
                unfilled_quantity=sum((m.unfilled_quantity for m in grp), Decimal("0")),
                average_fill_ratio=vals[4],
            )
            for sym in sorted(sym_groups.keys())
            for grp in (sym_groups[sym],)
            for vals in (_classify_group(grp),)
        )

        by_side = tuple(
            SideOrderPerformance(
                side=side,
                order_count=len(grp),
                fill_count=vals[0],
                fully_filled_orders=vals[1],
                partially_filled_orders=vals[2],
                unfilled_orders=vals[3],
                average_fill_ratio=vals[4],
            )
            for side in sorted(side_groups.keys())
            for grp in (side_groups[side],)
            for vals in (_classify_group(grp),)
        )

        return ExecutionPerformanceReport(
            portfolio_id=portfolio_id,
            period_start=period_start,
            period_end=period_end,
            rates=rates,
            duration_statistics=duration_stats,
            total_orders=len(orders),
            total_fills=len(fills),
            fully_filled_orders=fully_filled,
            partially_filled_orders=partially_filled,
            unfilled_orders=unfilled,
            average_fill_ratio=compute_average_decimal(valid_ratios),
            fill_ratio_distribution=compute_fill_ratio_distribution(all_ratios),
            order_metrics=tuple(order_metrics),
            multi_leg_quality=tuple(multi_leg_quality),
            by_exchange=by_exchange,
            by_symbol=by_symbol,
            by_side=by_side,
            by_status=MappingProxyType(by_status),
            by_outcome=MappingProxyType(by_outcome),
        )
