"""Read-only analytics service orchestrating repository queries and exact Decimal metrics."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from decimal import Decimal
from types import MappingProxyType

from app.analytics.exceptions import AnalyticsDataError, PortfolioNotFoundError
from app.analytics.metrics import (
    FillLedgerSignature,
    build_expected_fill_ledger_signatures,
    compute_average_decimal,
    compute_duration_statistics,
    compute_fill_ratio,
    compute_fill_ratio_distribution,
    compute_rate,
    compute_unfilled_quantity,
)
from app.analytics.models import (
    BalanceReconciliationEntry,
    BalanceSnapshotPoint,
    CurrencyBalanceMovementSummary,
    ExchangeAnalyticsBreakdown,
    ExchangeBalanceHistory,
    ExchangeOrderPerformance,
    ExchangeProfitabilityBreakdown,
    ExecutionLegMetric,
    ExecutionPerformanceReport,
    ExecutionRates,
    HistoricalBalanceReconciliationReport,
    HistoricalBalanceReport,
    HistoricalBalanceRecord,
    HistoricalLedgerEntryRecord,
    MultiLegExecutionQuality,
    OrderPerformanceMetric,
    PortfolioAnalyticsSnapshot,
    PortfolioProfitabilityReport,
    PositionProfitabilitySummary,
    QuantityBreakdown,
    ReservationReconciliationEntry,
    SideFeeBreakdown,
    SideOrderPerformance,
    SymbolAnalyticsBreakdown,
    SymbolOrderPerformance,
    SymbolProfitabilityBreakdown,
    UntrackedInventorySummary,
)
from app.analytics.repository import AnalyticsRepository
from app.data.models import _normalize_utc_timestamp
from app.database.connection import DatabaseConnection
from app.trading.exceptions import ExecutionValidationError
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

    def get_portfolio_profitability_report(
        self,
        portfolio_id: str,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> PortfolioProfitabilityReport:
        """Compute a read-only Milestone 7.2 portfolio profitability and P&L report.

        Reuses persisted ``portfolio_positions`` values produced by
        ``PortfolioLedger`` as the sole source of truth for realized P&L.
        Never recomputes P&L using a competing formula, never subtracts fees a
        second time, never combines different currencies, and never fabricates
        unrealized P&L without reliable market valuations.

        Optional ``since`` / ``until`` UTC filters apply reliably to persisted
        fill fees via ``fills.filled_at``. Because Schema v1 stores current
        position snapshots only, realized P&L always reflects the current
        persisted position state and this limitation is documented explicitly.
        """
        period_start = _normalize_utc_timestamp(since) if since is not None else None
        period_end = _normalize_utc_timestamp(until) if until is not None else None
        if period_start is not None and period_end is not None and period_start > period_end:
            raise AnalyticsDataError(
                f"INVALID_PERIOD: period_start ({period_start.isoformat()}) "
                f"exceeds period_end ({period_end.isoformat()})."
            )

        with self._db.read_transaction() as conn:
            schema_version = self._repo.get_schema_version(conn)
            if not self._repo.portfolio_exists(conn, portfolio_id):
                raise PortfolioNotFoundError(
                    f"PORTFOLIO_NOT_FOUND: portfolio '{portfolio_id}' does not exist."
                )
            positions = self._repo.get_positions(conn, portfolio_id)
            all_fills = self._repo.list_fills_for_analytics(conn, portfolio_id)

        # Validate persisted position invariants before aggregating.
        for pos in positions:
            if not pos.exchange_id.strip() or not pos.symbol.strip():
                raise AnalyticsDataError("INVALID_POSITION: exchange_id and symbol must be non-empty.")
            if not pos.base_currency.strip() or not pos.quote_currency.strip():
                raise AnalyticsDataError(
                    f"INVALID_POSITION: missing currencies on {pos.exchange_id}:{pos.symbol}."
                )
            non_neg_fields = (
                ("quantity", pos.quantity),
                ("average_entry_price", pos.average_entry_price),
                ("cost_basis", pos.cost_basis),
                ("gross_quantity_acquired", pos.gross_quantity_acquired),
                ("total_buy_fees_base", pos.total_buy_fees_base),
                ("total_buy_fees_quote_equivalent", pos.total_buy_fees_quote_equivalent),
                ("untracked_sold_quantity", pos.untracked_sold_quantity),
            )
            for fname, val in non_neg_fields:
                if not val.is_finite() or val < Decimal("0"):
                    raise AnalyticsDataError(
                        f"INVALID_POSITION: {fname} must be a finite non-negative Decimal "
                        f"for {pos.exchange_id}:{pos.symbol}, got {val}."
                    )
            if not pos.realized_pnl.is_finite():
                raise AnalyticsDataError(
                    f"INVALID_POSITION: realized_pnl must be finite for "
                    f"{pos.exchange_id}:{pos.symbol}, got {pos.realized_pnl}."
                )
            if pos.quantity > Decimal("0"):
                if pos.cost_basis <= Decimal("0"):
                    raise AnalyticsDataError(
                        f"INVALID_POSITION: open position must have positive cost_basis "
                        f"for {pos.exchange_id}:{pos.symbol}, got {pos.cost_basis}."
                    )
                expected_avg = pos.cost_basis / pos.quantity
                if pos.average_entry_price != expected_avg:
                    raise AnalyticsDataError(
                        f"INVALID_POSITION: average_entry_price ({pos.average_entry_price}) "
                        f"does not equal cost_basis / quantity ({expected_avg}) "
                        f"for {pos.exchange_id}:{pos.symbol}."
                    )
            else:
                if pos.cost_basis != Decimal("0"):
                    raise AnalyticsDataError(
                        f"INVALID_POSITION: zero-quantity position must have zero cost_basis "
                        f"for {pos.exchange_id}:{pos.symbol}, got {pos.cost_basis}."
                    )
                if pos.average_entry_price != Decimal("0"):
                    raise AnalyticsDataError(
                        f"INVALID_POSITION: zero-quantity position must have zero average_entry_price "
                        f"for {pos.exchange_id}:{pos.symbol}, got {pos.average_entry_price}."
                    )

        # Filter fills by UTC filled_at when reporting period is supplied.
        fills: list[dict[str, object]] = []
        for f in all_fills:
            fill_id = str(f["fill_id"])
            filled_at: datetime = f["filled_at"]  # type: ignore[assignment]
            ex_id = str(f["exchange_id"]).strip().lower()
            sym = str(f["symbol"]).strip().upper()
            side = str(f["side"]).strip().lower()
            fee_amt: Decimal = f["fee_amount"]  # type: ignore[assignment]
            fee_ccy = str(f["fee_currency"]).strip().upper()
            f_qty: Decimal = f["filled_quantity"]  # type: ignore[assignment]
            f_price: Decimal = f["fill_price"]  # type: ignore[assignment]

            if not ex_id:
                raise AnalyticsDataError(
                    f"INVALID_FILL: empty exchange_id on fill '{fill_id}'."
                )
            try:
                base, quote = parse_spot_symbol(sym)
            except ExecutionValidationError as exc:
                raise AnalyticsDataError(
                    f"INVALID_FILL: malformed spot symbol '{sym}' on fill '{fill_id}': {exc}"
                ) from exc
            if side not in {"buy", "sell"}:
                raise AnalyticsDataError(
                    f"INVALID_FILL: unsupported side '{side}' on fill '{fill_id}'."
                )
            if not fee_ccy:
                raise AnalyticsDataError(
                    f"INVALID_FILL: empty fee_currency on fill '{fill_id}'."
                )
            if side == "buy" and fee_ccy != base:
                raise AnalyticsDataError(
                    f"INVALID_FILL: buy fill '{fill_id}' fee_currency must be base '{base}', got '{fee_ccy}'."
                )
            if side == "sell" and fee_ccy != quote:
                raise AnalyticsDataError(
                    f"INVALID_FILL: sell fill '{fill_id}' fee_currency must be quote '{quote}', got '{fee_ccy}'."
                )
            if not fee_amt.is_finite() or fee_amt < Decimal("0"):
                raise AnalyticsDataError(
                    f"INVALID_FILL: fee_amount must be finite non-negative on fill '{fill_id}', got {fee_amt}."
                )
            if not f_qty.is_finite() or f_qty <= Decimal("0"):
                raise AnalyticsDataError(
                    f"INVALID_FILL: filled_quantity must be finite positive on fill '{fill_id}', got {f_qty}."
                )
            if not f_price.is_finite() or f_price <= Decimal("0"):
                raise AnalyticsDataError(
                    f"INVALID_FILL: fill_price must be finite positive on fill '{fill_id}', got {f_price}."
                )

            if (period_start is None or filled_at >= period_start) and (
                period_end is None or filled_at <= period_end
            ):
                fills.append(f)

        # Aggregate realized P&L strictly from persisted positions (no currency mixing).
        total_realized: dict[str, Decimal] = {}
        ex_realized: dict[str, dict[str, Decimal]] = {}
        ex_pos_count: dict[str, int] = {}
        sym_realized: dict[str, dict[str, Decimal]] = {}
        sym_pos_count: dict[str, int] = {}
        sym_exchanges: dict[str, set[str]] = {}
        sym_currencies: dict[str, tuple[str, str]] = {}

        pos_summaries: list[PositionProfitabilitySummary] = []
        untracked_summaries: list[UntrackedInventorySummary] = []
        pos_positive = 0
        pos_negative = 0
        pos_zero = 0
        tracked_count = 0
        untracked_only_count = 0

        for pos in positions:
            ex = pos.exchange_id.strip().lower()
            sym = pos.symbol.strip().upper()
            base = pos.base_currency.strip().upper()
            quote = pos.quote_currency.strip().upper()

            has_tracked = pos.quantity > Decimal("0")
            has_untracked = pos.untracked_sold_quantity > Decimal("0")
            if has_tracked:
                tracked_count += 1
            elif has_untracked:
                untracked_only_count += 1

            if pos.realized_pnl > Decimal("0"):
                pos_positive += 1
            elif pos.realized_pnl < Decimal("0"):
                pos_negative += 1
            else:
                pos_zero += 1

            total_realized[quote] = total_realized.get(quote, Decimal("0")) + pos.realized_pnl
            ex_realized.setdefault(ex, {})[quote] = (
                ex_realized.get(ex, {}).get(quote, Decimal("0")) + pos.realized_pnl
            )
            ex_pos_count[ex] = ex_pos_count.get(ex, 0) + 1

            sym_realized.setdefault(sym, {})[quote] = (
                sym_realized.get(sym, {}).get(quote, Decimal("0")) + pos.realized_pnl
            )
            sym_pos_count[sym] = sym_pos_count.get(sym, 0) + 1
            sym_exchanges.setdefault(sym, set()).add(ex)
            sym_currencies[sym] = (base, quote)

            pos_summaries.append(
                PositionProfitabilitySummary(
                    exchange_id=ex,
                    symbol=sym,
                    base_currency=base,
                    quote_currency=quote,
                    quantity=pos.quantity,
                    gross_quantity_acquired=pos.gross_quantity_acquired,
                    average_entry_price=pos.average_entry_price,
                    cost_basis=pos.cost_basis,
                    realized_pnl=pos.realized_pnl,
                    unrealized_pnl=None,
                    unrealized_pnl_available=False,
                    total_buy_fees_base=pos.total_buy_fees_base,
                    total_buy_fees_quote_equivalent=pos.total_buy_fees_quote_equivalent,
                    untracked_sold_quantity=pos.untracked_sold_quantity,
                    has_tracked_inventory=has_tracked,
                    has_untracked_sales=has_untracked,
                    updated_at=pos.updated_at,
                )
            )

            if has_untracked:
                untracked_summaries.append(
                    UntrackedInventorySummary(
                        exchange_id=ex,
                        symbol=sym,
                        base_currency=base,
                        quote_currency=quote,
                        untracked_sold_quantity=pos.untracked_sold_quantity,
                        has_tracked_inventory=has_tracked,
                        remaining_tracked_quantity=pos.quantity,
                        updated_at=pos.updated_at,
                    )
                )

        # Aggregate fees strictly by currency (never subtract from realized_pnl).
        total_fees: dict[str, Decimal] = {}
        total_buy_fees: dict[str, Decimal] = {}
        total_sell_fees: dict[str, Decimal] = {}
        ex_fees: dict[str, dict[str, Decimal]] = {}
        ex_buy_fees: dict[str, dict[str, Decimal]] = {}
        ex_sell_fees: dict[str, dict[str, Decimal]] = {}
        ex_fill_count: dict[str, int] = {}
        sym_fees: dict[str, dict[str, Decimal]] = {}
        sym_buy_fees: dict[str, dict[str, Decimal]] = {}
        sym_sell_fees: dict[str, dict[str, Decimal]] = {}
        sym_fill_count: dict[str, int] = {}
        side_fees: dict[str, dict[str, Decimal]] = {}
        side_fill_count: dict[str, int] = {}

        for f in fills:
            ex = str(f["exchange_id"]).strip().lower()
            sym = str(f["symbol"]).strip().upper()
            side = str(f["side"]).strip().lower()
            fee_amt = f["fee_amount"]  # type: ignore[assignment]
            fee_ccy = str(f["fee_currency"]).strip().upper()

            if sym not in sym_currencies:
                sym_currencies[sym] = parse_spot_symbol(sym)
            sym_exchanges.setdefault(sym, set()).add(ex)

            total_fees[fee_ccy] = total_fees.get(fee_ccy, Decimal("0")) + fee_amt
            ex_fees.setdefault(ex, {})[fee_ccy] = ex_fees.get(ex, {}).get(fee_ccy, Decimal("0")) + fee_amt
            sym_fees.setdefault(sym, {})[fee_ccy] = sym_fees.get(sym, {}).get(fee_ccy, Decimal("0")) + fee_amt
            side_fees.setdefault(side, {})[fee_ccy] = side_fees.get(side, {}).get(fee_ccy, Decimal("0")) + fee_amt

            ex_fill_count[ex] = ex_fill_count.get(ex, 0) + 1
            sym_fill_count[sym] = sym_fill_count.get(sym, 0) + 1
            side_fill_count[side] = side_fill_count.get(side, 0) + 1

            if side == "buy":
                total_buy_fees[fee_ccy] = total_buy_fees.get(fee_ccy, Decimal("0")) + fee_amt
                ex_buy_fees.setdefault(ex, {})[fee_ccy] = ex_buy_fees.get(ex, {}).get(fee_ccy, Decimal("0")) + fee_amt
                sym_buy_fees.setdefault(sym, {})[fee_ccy] = sym_buy_fees.get(sym, {}).get(fee_ccy, Decimal("0")) + fee_amt
            else:
                total_sell_fees[fee_ccy] = total_sell_fees.get(fee_ccy, Decimal("0")) + fee_amt
                ex_sell_fees.setdefault(ex, {})[fee_ccy] = ex_sell_fees.get(ex, {}).get(fee_ccy, Decimal("0")) + fee_amt
                sym_sell_fees.setdefault(sym, {})[fee_ccy] = sym_sell_fees.get(sym, {}).get(fee_ccy, Decimal("0")) + fee_amt

        all_exchanges = sorted(set(ex_pos_count.keys()) | set(ex_fill_count.keys()))
        by_exchange = tuple(
            ExchangeProfitabilityBreakdown(
                exchange_id=ex,
                position_count=ex_pos_count.get(ex, 0),
                fill_count=ex_fill_count.get(ex, 0),
                realized_pnl_by_currency=MappingProxyType(ex_realized.get(ex, {})),
                fees_by_currency=MappingProxyType(ex_fees.get(ex, {})),
                buy_fees_by_currency=MappingProxyType(ex_buy_fees.get(ex, {})),
                sell_fees_by_currency=MappingProxyType(ex_sell_fees.get(ex, {})),
            )
            for ex in all_exchanges
        )

        all_symbols = sorted(set(sym_pos_count.keys()) | set(sym_fill_count.keys()))
        by_symbol = tuple(
            SymbolProfitabilityBreakdown(
                symbol=sym,
                base_currency=sym_currencies[sym][0],
                quote_currency=sym_currencies[sym][1],
                exchanges=tuple(sorted(sym_exchanges.get(sym, set()))),
                position_count=sym_pos_count.get(sym, 0),
                fill_count=sym_fill_count.get(sym, 0),
                realized_pnl_by_currency=MappingProxyType(sym_realized.get(sym, {})),
                fees_by_currency=MappingProxyType(sym_fees.get(sym, {})),
                buy_fees_by_currency=MappingProxyType(sym_buy_fees.get(sym, {})),
                sell_fees_by_currency=MappingProxyType(sym_sell_fees.get(sym, {})),
            )
            for sym in all_symbols
        )

        by_side_fees = tuple(
            SideFeeBreakdown(
                side=side,
                fill_count=side_fill_count[side],
                fees_by_currency=MappingProxyType(side_fees.get(side, {})),
            )
            for side in sorted(side_fill_count.keys())
        )

        unrealized_note = (
            "Unrealized P&L is unavailable because Schema v1 does not persist "
            "valuation timestamp or freshness metadata; any stored unrealized_pnl "
            "column value cannot be verified as current and is not exposed."
        )

        accounting_conventions = (
            "Realized P&L is read directly from persisted portfolio_positions and uses PortfolioLedger's average-cost convention in each position's quote_currency.",
            "Buy-side base-currency fees reduce net tracked quantity while cost_basis records quote currency spent, so average_entry_price reflects net breakeven cost without double-counting fees.",
            "Sell-side quote-currency fees are already deducted from net proceeds inside realized_pnl; reported fee breakdowns must NOT be subtracted again from realized_pnl.",
            "Sells exceeding tracked spot quantity are recorded in untracked_sold_quantity and excluded from average-cost realized_pnl.",
        )

        data_limitations = [
            "Expected arbitrage profit from risk_assessment is NOT reported as realized P&L.",
            "Unrelated currencies are never aggregated or converted using invented exchange rates.",
            unrealized_note,
            "Schema v1 stores current position snapshots only; point-in-time historical position reconstruction is not supported.",
        ]
        if period_start is not None or period_end is not None:
            data_limitations.append(
                "Reporting period filters apply to fill fees via fills.filled_at; realized P&L reflects current persisted position snapshots."
            )

        return PortfolioProfitabilityReport(
            portfolio_id=portfolio_id,
            schema_version=schema_version,
            period_start=period_start,
            period_end=period_end,
            realized_pnl_by_currency=MappingProxyType(total_realized),
            fees_by_currency=MappingProxyType(total_fees),
            buy_fees_by_currency=MappingProxyType(total_buy_fees),
            sell_fees_by_currency=MappingProxyType(total_sell_fees),
            positive_pnl_position_count=pos_positive,
            negative_pnl_position_count=pos_negative,
            zero_pnl_position_count=pos_zero,
            tracked_inventory_position_count=tracked_count,
            untracked_only_position_count=untracked_only_count,
            positions=tuple(pos_summaries),
            untracked_inventory=tuple(untracked_summaries),
            by_exchange=by_exchange,
            by_symbol=by_symbol,
            by_side_fees=by_side_fees,
            unrealized_pnl_available=False,
            unrealized_pnl_note=unrealized_note,
            accounting_conventions=accounting_conventions,
            data_limitations=tuple(data_limitations),
        )

    def get_historical_balance_report(
        self,
        portfolio_id: str,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        include_snapshots: bool = True,
    ) -> HistoricalBalanceReport:
        """Reconstruct and reconcile historical portfolio balances (Milestone 7.3.1).

        Performs all reads and full-history integrity checks inside a single
        read-only ``DatabaseConnection.read_transaction()`` snapshot. Raises
        ``AnalyticsDataError`` with immutable structured ``details`` on any
        integrity, attribution, sequence, monotonicity (when windowed), or
        reconciliation failure.
        """
        period_start = _normalize_utc_timestamp(since) if since is not None else None
        period_end = _normalize_utc_timestamp(until) if until is not None else None
        if period_start is not None and period_end is not None and period_start > period_end:
            raise AnalyticsDataError(
                f"INVALID_PERIOD: period_start ({period_start.isoformat()}) "
                f"exceeds period_end ({period_end.isoformat()}).",
                details={
                    "period_start": period_start.isoformat(),
                    "period_end": period_end.isoformat(),
                },
            )
        is_windowed = period_start is not None or period_end is not None

        with self._db.read_transaction() as conn:
            schema_version = self._repo.get_schema_version(conn)
            meta = self._repo.get_portfolio_metadata(conn, portfolio_id)
            if meta is None:
                raise PortfolioNotFoundError(
                    f"PORTFOLIO_NOT_FOUND: portfolio '{portfolio_id}' does not exist."
                )
            raw_initial = self._repo.list_raw_initial_balances(conn, portfolio_id)
            raw_current = self._repo.list_raw_current_balances(conn, portfolio_id)
            raw_reservations = self._repo.list_raw_reservations(conn, portfolio_id)
            raw_settled_ids = self._repo.list_raw_settled_fill_ids(conn, portfolio_id)
            raw_orders = self._repo.list_orders_metadata(conn, portfolio_id)
            exec_rowid_pairs = self._repo.list_executions_rowid_order(conn, portfolio_id)
            raw_fills = self._repo.list_raw_fills(conn, portfolio_id)
            entries = self._repo.get_ledger_entries(conn, portfolio_id)

        entry_seq = int(meta["entry_seq"])  # type: ignore[arg-type]

        # ------------------------------------------------------------------
        # 1) Validate raw initial balances (no silent key overwriting)
        # ------------------------------------------------------------------
        initial_balances: dict[tuple[str, str], Decimal] = {}
        for row in raw_initial:
            raw_ex = str(row["exchange_id"])
            raw_ccy = str(row["currency"])
            amt: Decimal = row["amount"]  # type: ignore[assignment]
            ex = raw_ex.strip().lower()
            ccy = raw_ccy.strip().upper()
            if not ex or not ccy or raw_ex != ex or raw_ccy != ccy:
                raise AnalyticsDataError(
                    f"INVALID_INITIAL_BALANCE: noncanonical or empty identifier "
                    f"({raw_ex!r}, {raw_ccy!r}).",
                    details={"exchange_id": raw_ex, "currency": raw_ccy},
                )
            if not amt.is_finite() or amt < Decimal("0"):
                raise AnalyticsDataError(
                    f"INVALID_INITIAL_BALANCE: invalid amount {amt} for {ex}:{ccy}.",
                    details={"balance_keys": (f"{ex}:{ccy}",), "amount": str(amt)},
                )
            key = (ex, ccy)
            if key in initial_balances:
                raise AnalyticsDataError(
                    f"INVALID_INITIAL_BALANCE: duplicate normalized key {ex}:{ccy}.",
                    details={"balance_keys": (f"{ex}:{ccy}",)},
                )
            initial_balances[key] = amt

        # ------------------------------------------------------------------
        # 2) Validate raw current balances (no silent key overwriting)
        # ------------------------------------------------------------------
        persisted_balances: dict[tuple[str, str], tuple[Decimal, Decimal, Decimal]] = {}
        for row in raw_current:
            raw_ex = str(row["exchange_id"])
            raw_ccy = str(row["currency"])
            total: Decimal = row["total"]  # type: ignore[assignment]
            available: Decimal = row["available"]  # type: ignore[assignment]
            reserved: Decimal = row["reserved"]  # type: ignore[assignment]
            ex = raw_ex.strip().lower()
            ccy = raw_ccy.strip().upper()
            if not ex or not ccy or raw_ex != ex or raw_ccy != ccy:
                raise AnalyticsDataError(
                    f"INVALID_BALANCE_RECORD: noncanonical or empty identifier "
                    f"({raw_ex!r}, {raw_ccy!r}).",
                    details={"exchange_id": raw_ex, "currency": raw_ccy},
                )
            key = (ex, ccy)
            if key in persisted_balances:
                raise AnalyticsDataError(
                    f"INVALID_BALANCE_RECORD: duplicate normalized key {ex}:{ccy}.",
                    details={"balance_keys": (f"{ex}:{ccy}",)},
                )
            if (
                not total.is_finite()
                or not available.is_finite()
                or not reserved.is_finite()
                or total < Decimal("0")
                or available < Decimal("0")
                or reserved < Decimal("0")
            ):
                raise AnalyticsDataError(
                    f"INVALID_BALANCE_RECORD: invalid or negative balance component for {ex}:{ccy}.",
                    details={"balance_keys": (f"{ex}:{ccy}",)},
                )
            if total != available + reserved:
                raise AnalyticsDataError(
                    f"INVALID_BALANCE_RECORD: balance equation violated for {ex}:{ccy} "
                    f"(total={total}, available={available}, reserved={reserved}).",
                    details={"balance_keys": (f"{ex}:{ccy}",)},
                )
            persisted_balances[key] = (total, available, reserved)

        # ------------------------------------------------------------------
        # 3) Validate raw reservations & orders metadata
        # ------------------------------------------------------------------
        persisted_reservations: dict[tuple[str, str, str], Decimal] = {}
        seen_res_orders: set[str] = set()
        for row in raw_reservations:
            raw_oid = str(row["order_id"])
            raw_ex = str(row["exchange_id"])
            raw_ccy = str(row["currency"])
            amt = row["amount"]  # type: ignore[assignment]
            oid = raw_oid.strip()
            ex = raw_ex.strip().lower()
            ccy = raw_ccy.strip().upper()
            if not oid or not ex or not ccy or raw_ex != ex or raw_ccy != ccy:
                raise AnalyticsDataError(
                    f"RESERVATION_RECONCILIATION_FAILED: invalid reservation identifiers "
                    f"order_id={raw_oid!r}, exchange_id={raw_ex!r}, currency={raw_ccy!r}.",
                    details={"order_ids": (raw_oid,)},
                )
            if oid in seen_res_orders:
                raise AnalyticsDataError(
                    f"RESERVATION_RECONCILIATION_FAILED: duplicate reservation for order '{oid}'.",
                    details={"order_ids": (oid,), "reservation_keys": (f"{ex}:{ccy}:{oid}",)},
                )
            if not amt.is_finite() or amt <= Decimal("0"):
                raise AnalyticsDataError(
                    f"RESERVATION_RECONCILIATION_FAILED: non-positive reservation amount {amt} "
                    f"for order '{oid}'.",
                    details={"order_ids": (oid,), "reservation_keys": (f"{ex}:{ccy}:{oid}",)},
                )
            seen_res_orders.add(oid)
            persisted_reservations[(ex, ccy, oid)] = amt

        orders_by_id: dict[str, dict[str, str]] = {}
        for o in raw_orders:
            oid = o["order_id"].strip()
            ex = o["exchange_id"].strip().lower()
            sym = o["symbol"].strip().upper()
            side = o["side"].strip().lower()
            exec_id = o["execution_id"].strip()
            if not oid or not ex or not sym or not exec_id or side not in {"buy", "sell"}:
                raise AnalyticsDataError(
                    f"INVALID_LEDGER_ENTRY: malformed persisted order metadata '{oid}'.",
                    details={"order_ids": (oid,)},
                )
            if oid in orders_by_id:
                raise AnalyticsDataError(
                    f"INVALID_LEDGER_ENTRY: duplicate order_id '{oid}'.",
                    details={"order_ids": (oid,)},
                )
            orders_by_id[oid] = {
                "order_id": oid,
                "execution_id": exec_id,
                "exchange_id": ex,
                "symbol": sym,
                "side": side,
            }

        # ------------------------------------------------------------------
        # 4) Validate ledger entry sequence, IDs, types, signs & monotonicity
        # ------------------------------------------------------------------
        if entry_seq < 0 or entry_seq != len(entries):
            raise AnalyticsDataError(
                f"INVALID_ENTRY_SEQUENCE: portfolio entry_seq ({entry_seq}) does not match "
                f"persisted ledger entry count ({len(entries)}).",
                details={"expected": len(entries), "actual": entry_seq},
            )

        supported_types = {
            "initial_balance",
            "trade_credit",
            "trade_debit",
            "fee",
            "reserve",
            "release_reservation",
            "realized_pnl_adjustment",
        }
        fill_entry_types = ("trade_debit", "trade_credit", "fee", "realized_pnl_adjustment")
        ledger_init: dict[tuple[str, str], Decimal] = {}

        for idx, entry in enumerate(entries):
            if entry.seq_index != idx:
                raise AnalyticsDataError(
                    f"INVALID_ENTRY_SEQUENCE: expected seq_index {idx}, got {entry.seq_index}.",
                    details={"entry_ids": (entry.entry_id,), "expected": idx, "actual": entry.seq_index},
                )
            expected_id = f"{portfolio_id}-entry-{idx + 1}"
            if entry.entry_id != expected_id:
                raise AnalyticsDataError(
                    f"INVALID_ENTRY_SEQUENCE: expected entry_id '{expected_id}', got '{entry.entry_id}'.",
                    details={"entry_ids": (entry.entry_id,), "expected": expected_id, "actual": entry.entry_id},
                )
            if entry.entry_type not in supported_types:
                raise AnalyticsDataError(
                    f"INVALID_LEDGER_ENTRY: unsupported entry_type '{entry.entry_type}' "
                    f"on '{entry.entry_id}'.",
                    details={"entry_ids": (entry.entry_id,), "entry_type": entry.entry_type},
                )
            ex = entry.exchange_id.strip().lower()
            ccy = entry.currency.strip().upper()
            if not ex or not ccy or entry.exchange_id != ex or entry.currency != ccy:
                raise AnalyticsDataError(
                    f"INVALID_LEDGER_ENTRY: noncanonical or empty exchange/currency on '{entry.entry_id}'.",
                    details={"entry_ids": (entry.entry_id,)},
                )
            if not entry.amount.is_finite():
                raise AnalyticsDataError(
                    f"INVALID_LEDGER_ENTRY: non-finite amount on '{entry.entry_id}'.",
                    details={"entry_ids": (entry.entry_id,)},
                )

            et = entry.entry_type
            amt = entry.amount
            if et == "initial_balance":
                if amt <= Decimal("0"):
                    raise AnalyticsDataError(
                        f"INVALID_LEDGER_ENTRY: initial_balance must be > 0 on '{entry.entry_id}'.",
                        details={"entry_ids": (entry.entry_id,), "amount": str(amt)},
                    )
                ikey = (ex, ccy)
                if ikey in ledger_init:
                    raise AnalyticsDataError(
                        f"INITIAL_BALANCE_MISMATCH: duplicate initial_balance entry for {ex}:{ccy}.",
                        details={"entry_ids": (entry.entry_id,), "balance_keys": (f"{ex}:{ccy}",)},
                    )
                ledger_init[ikey] = amt
            elif et == "trade_credit" and amt <= Decimal("0"):
                raise AnalyticsDataError(
                    f"INVALID_LEDGER_ENTRY: trade_credit must be > 0 on '{entry.entry_id}'.",
                    details={"entry_ids": (entry.entry_id,), "amount": str(amt)},
                )
            elif et == "trade_debit" and amt >= Decimal("0"):
                raise AnalyticsDataError(
                    f"INVALID_LEDGER_ENTRY: trade_debit must be < 0 on '{entry.entry_id}'.",
                    details={"entry_ids": (entry.entry_id,), "amount": str(amt)},
                )
            elif et == "fee" and amt >= Decimal("0"):
                raise AnalyticsDataError(
                    f"INVALID_LEDGER_ENTRY: fee must be < 0 on '{entry.entry_id}'.",
                    details={"entry_ids": (entry.entry_id,), "amount": str(amt)},
                )
            elif et in {"reserve", "release_reservation"} and amt <= Decimal("0"):
                raise AnalyticsDataError(
                    f"INVALID_LEDGER_ENTRY: {et} must be > 0 on '{entry.entry_id}'.",
                    details={"entry_ids": (entry.entry_id,), "amount": str(amt)},
                )

            if et in fill_entry_types and (not entry.execution_id or not entry.order_id or not entry.fill_id):
                raise AnalyticsDataError(
                    f"INVALID_LEDGER_ENTRY: {et} requires execution_id, order_id, and fill_id "
                    f"on '{entry.entry_id}'.",
                    details={"entry_ids": (entry.entry_id,)},
                )
            if et in {"reserve", "release_reservation"} and (not entry.order_id or not entry.execution_id):
                raise AnalyticsDataError(
                    f"INVALID_LEDGER_ENTRY: {et} requires order_id and execution_id on '{entry.entry_id}'.",
                    details={"entry_ids": (entry.entry_id,)},
                )

        # Cross-check non-zero initial_balances against initial_balance ledger entries
        expected_init_nonzero = {k: v for k, v in initial_balances.items() if v != Decimal("0")}
        if expected_init_nonzero != ledger_init:
            missing_k = sorted(f"{k[0]}:{k[1]}" for k in set(expected_init_nonzero) - set(ledger_init))
            unexpected_k = sorted(f"{k[0]}:{k[1]}" for k in set(ledger_init) - set(expected_init_nonzero))
            mismatched_k = sorted(
                f"{k[0]}:{k[1]}"
                for k in set(expected_init_nonzero) & set(ledger_init)
                if expected_init_nonzero[k] != ledger_init[k]
            )
            raise AnalyticsDataError(
                f"INITIAL_BALANCE_MISMATCH: portfolio_initial_balances do not match "
                f"initial_balance ledger entries for '{portfolio_id}'.",
                details={
                    "missing_keys": tuple(missing_k),
                    "unexpected_keys": tuple(unexpected_k),
                    "mismatched_keys": tuple(mismatched_k),
                },
            )

        # Monotonicity check
        timestamps_monotonic = True
        for idx in range(1, len(entries)):
            if entries[idx].timestamp < entries[idx - 1].timestamp:
                timestamps_monotonic = False
                if is_windowed:
                    raise AnalyticsDataError(
                        f"NON_MONOTONIC_LEDGER_TIMESTAMPS: entry '{entries[idx].entry_id}' "
                        f"({entries[idx].timestamp.isoformat()}) precedes "
                        f"'{entries[idx - 1].entry_id}' ({entries[idx - 1].timestamp.isoformat()}).",
                        details={
                            "entry_ids": (entries[idx - 1].entry_id, entries[idx].entry_id),
                            "seq_index": entries[idx].seq_index,
                            "prev_ts": entries[idx - 1].timestamp.isoformat(),
                            "curr_ts": entries[idx].timestamp.isoformat(),
                        },
                    )

        # ------------------------------------------------------------------
        # 5) Independent fill coverage, order attribution & exact signatures
        # ------------------------------------------------------------------
        exec_rowid_by_id = {eid: rid for rid, eid in exec_rowid_pairs}

        # Check duplicate fill_ids in raw fills
        raw_fill_ids_list: list[str] = []
        seen_raw_fill_ids: set[str] = set()
        for f in raw_fills:
            fid = str(f["fill_id"])
            if fid in seen_raw_fill_ids:
                raise AnalyticsDataError(
                    f"FILL_COVERAGE_MISMATCH: duplicate fill_id '{fid}' in fills table.",
                    details={"fill_ids": (fid,)},
                )
            seen_raw_fill_ids.add(fid)
            raw_fill_ids_list.append(fid)

            # Verify execution exists in this portfolio
            f_exec_id = str(f["execution_id"])
            if f_exec_id not in exec_rowid_by_id:
                raise AnalyticsDataError(
                    f"FILL_EXECUTION_MISMATCH: fill '{fid}' references missing or "
                    f"cross-portfolio execution '{f_exec_id}'.",
                    details={"fill_ids": (fid,), "execution_id": f_exec_id},
                )

        # Construct canonical replay sequence: (executions.rowid ASC, fills.rowid ASC)
        canonical_fills = sorted(
            raw_fills,
            key=lambda f: (exec_rowid_by_id[str(f["execution_id"])], int(f["rowid"])),  # type: ignore[arg-type]
        )
        canonical_fill_ids = [str(f["fill_id"]) for f in canonical_fills]
        if len(canonical_fill_ids) != len(raw_fill_ids_list) or set(canonical_fill_ids) != seen_raw_fill_ids:
            raise AnalyticsDataError(
                "FILL_COVERAGE_MISMATCH: canonical replay sequence does not cover every raw fill exactly once.",
                details={
                    "fill_ids": tuple(sorted(seen_raw_fill_ids ^ set(canonical_fill_ids))),
                },
            )

        # Check duplicate & bidirectional settled fill IDs
        if len(raw_settled_ids) != len(set(raw_settled_ids)):
            dups = tuple(sorted(k for k, v in Counter(raw_settled_ids).items() if v > 1))
            raise AnalyticsDataError(
                f"FILL_LEDGER_MISMATCH: duplicate fill_ids in portfolio_settled_fills: {dups}.",
                details={"fill_ids": dups},
            )
        settled_id_set = set(raw_settled_ids)
        if settled_id_set != seen_raw_fill_ids:
            missing_settled = tuple(sorted(seen_raw_fill_ids - settled_id_set))
            extra_settled = tuple(sorted(settled_id_set - seen_raw_fill_ids))
            raise AnalyticsDataError(
                "FILL_LEDGER_MISMATCH: fills table and portfolio_settled_fills do not match.",
                details={
                    "fill_ids": tuple(sorted(set(missing_settled) | set(extra_settled))),
                    "missing": missing_settled,
                    "unexpected": extra_settled,
                },
            )

        # Validate fill-to-order attribution & per-fill constraints (including buy fee < qty)
        for f in canonical_fills:
            fid = str(f["fill_id"])
            f_oid = str(f["order_id"])
            f_exec = str(f["execution_id"])
            f_ex = str(f["exchange_id"]).strip().lower()
            f_sym = str(f["symbol"]).strip().upper()
            f_side = str(f["side"]).strip().lower()
            f_qty: Decimal = f["filled_quantity"]  # type: ignore[assignment]
            f_price: Decimal = f["fill_price"]  # type: ignore[assignment]
            f_fee: Decimal = f["fee_amount"]  # type: ignore[assignment]
            f_fee_ccy = str(f["fee_currency"]).strip().upper()

            if not f_ex:
                raise AnalyticsDataError(
                    f"INVALID_FILL: empty exchange_id on fill '{fid}'.",
                    details={"fill_ids": (fid,)},
                )
            try:
                base, quote = parse_spot_symbol(f_sym)
            except ExecutionValidationError as exc:
                raise AnalyticsDataError(
                    f"INVALID_FILL: malformed spot symbol '{f_sym}' on fill '{fid}': {exc}",
                    details={"fill_ids": (fid,), "symbol": f_sym},
                ) from exc
            if f_side not in {"buy", "sell"}:
                raise AnalyticsDataError(
                    f"INVALID_FILL: unsupported side '{f_side}' on fill '{fid}'.",
                    details={"fill_ids": (fid,), "side": f_side},
                )
            if not f_qty.is_finite() or f_qty <= Decimal("0"):
                raise AnalyticsDataError(
                    f"INVALID_FILL: filled_quantity must be finite positive on fill '{fid}', got {f_qty}.",
                    details={"fill_ids": (fid,), "filled_quantity": str(f_qty)},
                )
            if not f_price.is_finite() or f_price <= Decimal("0"):
                raise AnalyticsDataError(
                    f"INVALID_FILL: fill_price must be finite positive on fill '{fid}', got {f_price}.",
                    details={"fill_ids": (fid,), "fill_price": str(f_price)},
                )
            if not f_fee.is_finite() or f_fee < Decimal("0"):
                raise AnalyticsDataError(
                    f"INVALID_FILL: fee_amount must be finite non-negative on fill '{fid}', got {f_fee}.",
                    details={"fill_ids": (fid,), "fee_amount": str(f_fee)},
                )
            order_meta = orders_by_id.get(f_oid)
            if order_meta is None:
                raise AnalyticsDataError(
                    f"FILL_ORDER_MISMATCH: fill '{fid}' references unknown order '{f_oid}'.",
                    details={"fill_ids": (fid,), "order_ids": (f_oid,)},
                )
            if (
                f_exec != order_meta["execution_id"]
                or f_ex != order_meta["exchange_id"]
                or f_sym != order_meta["symbol"]
                or f_side != order_meta["side"]
            ):
                raise AnalyticsDataError(
                    f"FILL_ORDER_MISMATCH: fill '{fid}' does not match order '{f_oid}' attribution.",
                    details={
                        "fill_ids": (fid,),
                        "order_ids": (f_oid,),
                        "expected": dict(order_meta),
                        "actual": {
                            "execution_id": f_exec,
                            "exchange_id": f_ex,
                            "symbol": f_sym,
                            "side": f_side,
                        },
                    },
                )
            if f_side == "buy":
                if f_fee_ccy != base:
                    raise AnalyticsDataError(
                        f"INVALID_FILL: buy fill '{fid}' fee_currency must be base '{base}', got '{f_fee_ccy}'.",
                        details={"fill_ids": (fid,), "expected": base, "actual": f_fee_ccy},
                    )
                if f_fee >= f_qty:
                    raise AnalyticsDataError(
                        f"INVALID_FILL: buy fill '{fid}' fee_amount ({f_fee}) must be strictly "
                        f"less than filled_quantity ({f_qty}).",
                        details={
                            "fill_id": fid,
                            "fill_ids": (fid,),
                            "filled_quantity": str(f_qty),
                            "fee_amount": str(f_fee),
                        },
                    )
            else:
                if f_fee_ccy != quote:
                    raise AnalyticsDataError(
                        f"INVALID_FILL: sell fill '{fid}' fee_currency must be quote '{quote}', got '{f_fee_ccy}'.",
                        details={"fill_ids": (fid,), "expected": quote, "actual": f_fee_ccy},
                    )

        # Exact 7-field Counter signature comparison
        expected_sig, _reconstructed_positions = build_expected_fill_ledger_signatures(canonical_fills)
        persisted_sig: Counter[FillLedgerSignature] = Counter(
            (
                e.entry_type,
                e.execution_id,
                e.order_id,
                e.fill_id,
                e.exchange_id,
                e.currency,
                e.amount,
            )
            for e in entries
            if e.entry_type in fill_entry_types or e.fill_id is not None
        )
        if persisted_sig != expected_sig:
            missing_sigs = tuple(expected_sig - persisted_sig)
            unexpected_sigs = tuple(persisted_sig - expected_sig)
            affected_fids = tuple(
                sorted(
                    {
                        str(sig[3])
                        for sig in (set((expected_sig - persisted_sig).keys()) | set((persisted_sig - expected_sig).keys()))
                        if sig[3] is not None
                    }
                )
            )
            raise AnalyticsDataError(
                "FILL_LEDGER_MISMATCH: persisted fill-linked ledger entries do not match "
                "canonical settlement replay signatures.",
                details={
                    "fill_ids": affected_fids,
                    "missing": tuple((expected_sig - persisted_sig).elements()),
                    "unexpected": tuple((persisted_sig - expected_sig).elements()),
                },
            )

        # ------------------------------------------------------------------
        # 6) Full ledger replay in seq_index ASC with window tracking
        # ------------------------------------------------------------------
        running_bal: dict[tuple[str, str], list[Decimal]] = {}  # [total, available, reserved]
        running_res: dict[tuple[str, str, str], Decimal] = {}
        res_exec_id: dict[tuple[str, str, str], str] = {}

        opening_bal: dict[tuple[str, str], tuple[Decimal, Decimal, Decimal]] = {}
        closing_bal: dict[tuple[str, str], tuple[Decimal, Decimal, Decimal]] = {}
        opening_captured = period_start is None
        closing_captured = False

        # Per (ex, ccy) window accumulators
        def _empty_acc() -> dict[str, Decimal | int]:
            return {
                "initial_in_period": Decimal("0"),
                "trade_credits": Decimal("0"),
                "trade_debits": Decimal("0"),
                "fees": Decimal("0"),
                "total_reserved_delta": Decimal("0"),
                "total_released_delta": Decimal("0"),
                "realized_pnl_memo": Decimal("0"),
                "trade_movement_event_count": 0,
                "reservation_event_count": 0,
            }

        pair_acc: dict[tuple[str, str], dict[str, Decimal | int]] = {}
        pair_snapshots: dict[tuple[str, str], list[BalanceSnapshotPoint]] = {}
        period_ledger_entries = 0

        for entry in entries:
            ts = entry.timestamp
            ex = entry.exchange_id
            ccy = entry.currency
            key = (ex, ccy)
            et = entry.entry_type
            amt = entry.amount

            # Capture opening snapshot immediately before first entry with ts >= period_start
            if not opening_captured and period_start is not None and ts >= period_start:
                opening_bal = {k: (v[0], v[1], v[2]) for k, v in running_bal.items()}
                opening_captured = True

            # Capture closing snapshot immediately before first entry with ts > period_end
            if not closing_captured and period_end is not None and ts > period_end:
                closing_bal = {k: (v[0], v[1], v[2]) for k, v in running_bal.items()}
                closing_captured = True

            # Validate reservation-to-order attribution before applying
            if et in {"reserve", "release_reservation"}:
                oid = entry.order_id or ""
                order_meta = orders_by_id.get(oid)
                if order_meta is None:
                    raise AnalyticsDataError(
                        f"RESERVATION_ORDER_MISMATCH: {et} '{entry.entry_id}' references unknown order '{oid}'.",
                        details={"entry_ids": (entry.entry_id,), "order_ids": (oid,)},
                    )
                if entry.execution_id != order_meta["execution_id"] or ex != order_meta["exchange_id"]:
                    raise AnalyticsDataError(
                        f"RESERVATION_ORDER_MISMATCH: {et} '{entry.entry_id}' does not match order '{oid}'.",
                        details={
                            "entry_ids": (entry.entry_id,),
                            "order_ids": (oid,),
                            "expected": {
                                "execution_id": order_meta["execution_id"],
                                "exchange_id": order_meta["exchange_id"],
                            },
                            "actual": {"execution_id": entry.execution_id, "exchange_id": ex},
                        },
                    )
                try:
                    o_base, o_quote = parse_spot_symbol(order_meta["symbol"])
                except ExecutionValidationError as exc:
                    raise AnalyticsDataError(
                        f"RESERVATION_ORDER_MISMATCH: malformed symbol on order '{oid}': {exc}",
                        details={"entry_ids": (entry.entry_id,), "order_ids": (oid,)},
                    ) from exc
                expected_res_ccy = o_quote if order_meta["side"] == "buy" else o_base
                if ccy != expected_res_ccy:
                    raise AnalyticsDataError(
                        f"RESERVATION_ORDER_MISMATCH: {et} '{entry.entry_id}' currency '{ccy}' "
                        f"does not match expected '{expected_res_ccy}' for {order_meta['side']} order '{oid}'.",
                        details={
                            "entry_ids": (entry.entry_id,),
                            "order_ids": (oid,),
                            "expected": expected_res_ccy,
                            "actual": ccy,
                        },
                    )

            bal = running_bal.setdefault(key, [Decimal("0"), Decimal("0"), Decimal("0")])
            d_total = Decimal("0")
            d_avail = Decimal("0")
            d_res = Decimal("0")
            is_trade_mv = False
            is_res_mv = False

            if et in {"initial_balance", "trade_credit", "trade_debit", "fee"}:
                d_total = amt
                d_avail = amt
                bal[0] += amt
                bal[1] += amt
                is_trade_mv = et in {"trade_credit", "trade_debit", "fee"}
            elif et == "reserve":
                d_avail = -amt
                d_res = amt
                bal[1] -= amt
                bal[2] += amt
                rkey = (ex, ccy, entry.order_id or "")
                running_res[rkey] = running_res.get(rkey, Decimal("0")) + amt
                res_exec_id[rkey] = entry.execution_id or ""
                is_res_mv = True
            elif et == "release_reservation":
                rkey = (ex, ccy, entry.order_id or "")
                outstanding = running_res.get(rkey)
                if outstanding is None:
                    raise AnalyticsDataError(
                        f"INVALID_RESERVATION_TRANSITION: release '{entry.entry_id}' has no active "
                        f"reservation for {ex}:{ccy}:{entry.order_id}.",
                        details={
                            "entry_ids": (entry.entry_id,),
                            "order_ids": (entry.order_id or "",),
                            "reservation_keys": (f"{ex}:{ccy}:{entry.order_id}",),
                        },
                    )
                if res_exec_id.get(rkey) != (entry.execution_id or ""):
                    raise AnalyticsDataError(
                        f"INVALID_RESERVATION_TRANSITION: release '{entry.entry_id}' execution_id "
                        f"does not match original reservation.",
                        details={
                            "entry_ids": (entry.entry_id,),
                            "order_ids": (entry.order_id or "",),
                            "reservation_keys": (f"{ex}:{ccy}:{entry.order_id}",),
                        },
                    )
                if amt > outstanding:
                    raise AnalyticsDataError(
                        f"INVALID_RESERVATION_TRANSITION: release amount ({amt}) exceeds "
                        f"outstanding ({outstanding}) for {ex}:{ccy}:{entry.order_id}.",
                        details={
                            "entry_ids": (entry.entry_id,),
                            "order_ids": (entry.order_id or "",),
                            "reservation_keys": (f"{ex}:{ccy}:{entry.order_id}",),
                            "outstanding": str(outstanding),
                            "release_amount": str(amt),
                        },
                    )
                new_rem = outstanding - amt
                if new_rem == Decimal("0"):
                    del running_res[rkey]
                    del res_exec_id[rkey]
                else:
                    running_res[rkey] = new_rem
                d_avail = amt
                d_res = -amt
                bal[1] += amt
                bal[2] -= amt
                is_res_mv = True

            # Enforce step invariants
            if bal[0] < Decimal("0") or bal[1] < Decimal("0") or bal[2] < Decimal("0") or bal[0] != bal[1] + bal[2]:
                raise AnalyticsDataError(
                    f"INVALID_BALANCE_TRANSITION: step invariant violated after '{entry.entry_id}' "
                    f"for {ex}:{ccy} (total={bal[0]}, available={bal[1]}, reserved={bal[2]}).",
                    details={"entry_ids": (entry.entry_id,), "balance_keys": (f"{ex}:{ccy}",)},
                )

            in_window = (period_start is None or ts >= period_start) and (
                period_end is None or ts <= period_end
            )
            if in_window:
                period_ledger_entries += 1
                acc = pair_acc.setdefault(key, _empty_acc())
                if et == "initial_balance":
                    acc["initial_in_period"] = acc["initial_in_period"] + amt  # type: ignore[operator]
                elif et == "trade_credit":
                    acc["trade_credits"] = acc["trade_credits"] + amt  # type: ignore[operator]
                    acc["trade_movement_event_count"] = int(acc["trade_movement_event_count"]) + 1
                elif et == "trade_debit":
                    acc["trade_debits"] = acc["trade_debits"] + amt  # type: ignore[operator]
                    acc["trade_movement_event_count"] = int(acc["trade_movement_event_count"]) + 1
                elif et == "fee":
                    acc["fees"] = acc["fees"] + amt  # type: ignore[operator]
                    acc["trade_movement_event_count"] = int(acc["trade_movement_event_count"]) + 1
                elif et == "reserve":
                    acc["total_reserved_delta"] = acc["total_reserved_delta"] + amt  # type: ignore[operator]
                    acc["reservation_event_count"] = int(acc["reservation_event_count"]) + 1
                elif et == "release_reservation":
                    acc["total_released_delta"] = acc["total_released_delta"] + amt  # type: ignore[operator]
                    acc["reservation_event_count"] = int(acc["reservation_event_count"]) + 1
                elif et == "realized_pnl_adjustment":
                    acc["realized_pnl_memo"] = acc["realized_pnl_memo"] + amt  # type: ignore[operator]

                if include_snapshots:
                    pair_snapshots.setdefault(key, []).append(
                        BalanceSnapshotPoint(
                            seq_index=entry.seq_index,
                            entry_id=entry.entry_id,
                            timestamp=ts,
                            exchange_id=ex,
                            currency=ccy,
                            entry_type=et,
                            entry_amount=amt,
                            delta_total=d_total,
                            delta_available=d_avail,
                            delta_reserved=d_res,
                            total_after=bal[0],
                            available_after=bal[1],
                            reserved_after=bal[2],
                            is_trade_balance_movement=is_trade_mv,
                            is_reservation_movement=is_res_mv,
                            execution_id=entry.execution_id,
                            order_id=entry.order_id,
                            fill_id=entry.fill_id,
                        )
                    )

        # If window never opened (e.g., since after final event), opening = final state
        if not opening_captured:
            opening_bal = {k: (v[0], v[1], v[2]) for k, v in running_bal.items()}
        # If window never closed (no entry > period_end), closing = final state
        if not closing_captured:
            closing_bal = {k: (v[0], v[1], v[2]) for k, v in running_bal.items()}

        # ------------------------------------------------------------------
        # 7) Full-history reconciliation against persisted balances & reservations
        # ------------------------------------------------------------------
        all_bal_keys = sorted(set(running_bal.keys()) | set(persisted_balances.keys()))
        recon_entries: list[BalanceReconciliationEntry] = []
        mismatched_bal_keys: list[str] = []
        diffs_map: dict[str, dict[str, str]] = {}

        for key in all_bal_keys:
            ex, ccy = key
            rec_t, rec_a, rec_r = running_bal.get(key, [Decimal("0"), Decimal("0"), Decimal("0")])
            per_t, per_a, per_r = persisted_balances.get(key, (Decimal("0"), Decimal("0"), Decimal("0")))
            dt = rec_t - per_t
            da = rec_a - per_a
            dr = rec_r - per_r
            matched = dt == Decimal("0") and da == Decimal("0") and dr == Decimal("0")
            if not matched:
                kstr = f"{ex}:{ccy}"
                mismatched_bal_keys.append(kstr)
                diffs_map[kstr] = {"total_diff": str(dt), "available_diff": str(da), "reserved_diff": str(dr)}
            recon_entries.append(
                BalanceReconciliationEntry(
                    exchange_id=ex,
                    currency=ccy,
                    reconstructed_total=rec_t,
                    reconstructed_available=rec_a,
                    reconstructed_reserved=rec_r,
                    persisted_total=per_t,
                    persisted_available=per_a,
                    persisted_reserved=per_r,
                    total_diff=dt,
                    available_diff=da,
                    reserved_diff=dr,
                    matched=matched,
                )
            )

        if mismatched_bal_keys:
            raise AnalyticsDataError(
                f"BALANCE_RECONCILIATION_FAILED: reconstructed balances do not match "
                f"persisted portfolio_balances for keys {mismatched_bal_keys}.",
                details={"balance_keys": tuple(mismatched_bal_keys), "diffs": diffs_map},
            )

        all_res_keys = sorted(set(running_res.keys()) | set(persisted_reservations.keys()))
        res_entries: list[ReservationReconciliationEntry] = []
        mismatched_res_keys: list[str] = []
        for rkey in all_res_keys:
            ex, ccy, oid = rkey
            rec_amt = running_res.get(rkey, Decimal("0"))
            per_amt = persisted_reservations.get(rkey, Decimal("0"))
            diff = rec_amt - per_amt
            matched = diff == Decimal("0")
            if not matched:
                mismatched_res_keys.append(f"{ex}:{ccy}:{oid}")
            res_entries.append(
                ReservationReconciliationEntry(
                    order_id=oid,
                    exchange_id=ex,
                    currency=ccy,
                    reconstructed_amount=rec_amt,
                    persisted_amount=per_amt,
                    diff=diff,
                    matched=matched,
                )
            )

        if mismatched_res_keys:
            raise AnalyticsDataError(
                f"RESERVATION_RECONCILIATION_FAILED: reconstructed reservations do not match "
                f"persisted portfolio_reservations for keys {mismatched_res_keys}.",
                details={"reservation_keys": tuple(mismatched_res_keys)},
            )

        # ------------------------------------------------------------------
        # 8) Build exchange histories & same-currency portfolio summaries
        # ------------------------------------------------------------------
        all_history_keys = sorted(
            set(initial_balances.keys()) | set(running_bal.keys()) | set(persisted_balances.keys())
        )
        init_by_ex_ccy: dict[str, Decimal] = {}
        init_by_ccy: dict[str, Decimal] = {}
        exchange_histories: list[ExchangeBalanceHistory] = []
        ccy_agg: dict[str, dict[str, Decimal | int]] = {}

        for key in all_history_keys:
            ex, ccy = key
            init_amt = initial_balances.get(key, Decimal("0"))
            init_by_ex_ccy[f"{ex}:{ccy}"] = init_amt
            init_by_ccy[ccy] = init_by_ccy.get(ccy, Decimal("0")) + init_amt

            op_t, op_a, op_r = opening_bal.get(key, (Decimal("0"), Decimal("0"), Decimal("0")))
            cl_t, cl_a, cl_r = closing_bal.get(key, (Decimal("0"), Decimal("0"), Decimal("0")))
            acc = pair_acc.get(key, _empty_acc())
            init_in_p: Decimal = acc["initial_in_period"]  # type: ignore[assignment]
            t_cred: Decimal = acc["trade_credits"]  # type: ignore[assignment]
            t_deb: Decimal = acc["trade_debits"]  # type: ignore[assignment]
            fees: Decimal = acc["fees"]  # type: ignore[assignment]
            net_trade_mv = t_cred + t_deb + fees
            net_bal_change = cl_t - op_t
            res_d: Decimal = acc["total_reserved_delta"]  # type: ignore[assignment]
            rel_d: Decimal = acc["total_released_delta"]  # type: ignore[assignment]
            pnl_memo: Decimal = acc["realized_pnl_memo"]  # type: ignore[assignment]
            t_cnt = int(acc["trade_movement_event_count"])
            r_cnt = int(acc["reservation_event_count"])

            summary = CurrencyBalanceMovementSummary(
                currency=ccy,
                initial_allocation=init_amt,
                initial_allocations_in_period=init_in_p,
                opening_total=op_t,
                opening_available=op_a,
                opening_reserved=op_r,
                closing_total=cl_t,
                closing_available=cl_a,
                closing_reserved=cl_r,
                trade_credits=t_cred,
                trade_debits=t_deb,
                fees=fees,
                net_trade_balance_movement=net_trade_mv,
                net_balance_change=net_bal_change,
                total_reserved_delta=res_d,
                total_released_delta=rel_d,
                realized_pnl_memo=pnl_memo,
                trade_movement_event_count=t_cnt,
                reservation_event_count=r_cnt,
            )
            exchange_histories.append(
                ExchangeBalanceHistory(
                    exchange_id=ex,
                    currency=ccy,
                    initial_allocation=init_amt,
                    movement_summary=summary,
                    snapshots=tuple(pair_snapshots.get(key, ())),
                )
            )

            ca = ccy_agg.setdefault(
                ccy,
                {
                    "initial_allocation": Decimal("0"),
                    "initial_allocations_in_period": Decimal("0"),
                    "opening_total": Decimal("0"),
                    "opening_available": Decimal("0"),
                    "opening_reserved": Decimal("0"),
                    "closing_total": Decimal("0"),
                    "closing_available": Decimal("0"),
                    "closing_reserved": Decimal("0"),
                    "trade_credits": Decimal("0"),
                    "trade_debits": Decimal("0"),
                    "fees": Decimal("0"),
                    "total_reserved_delta": Decimal("0"),
                    "total_released_delta": Decimal("0"),
                    "realized_pnl_memo": Decimal("0"),
                    "trade_movement_event_count": 0,
                    "reservation_event_count": 0,
                },
            )
            ca["initial_allocation"] = ca["initial_allocation"] + init_amt  # type: ignore[operator]
            ca["initial_allocations_in_period"] = ca["initial_allocations_in_period"] + init_in_p  # type: ignore[operator]
            ca["opening_total"] = ca["opening_total"] + op_t  # type: ignore[operator]
            ca["opening_available"] = ca["opening_available"] + op_a  # type: ignore[operator]
            ca["opening_reserved"] = ca["opening_reserved"] + op_r  # type: ignore[operator]
            ca["closing_total"] = ca["closing_total"] + cl_t  # type: ignore[operator]
            ca["closing_available"] = ca["closing_available"] + cl_a  # type: ignore[operator]
            ca["closing_reserved"] = ca["closing_reserved"] + cl_r  # type: ignore[operator]
            ca["trade_credits"] = ca["trade_credits"] + t_cred  # type: ignore[operator]
            ca["trade_debits"] = ca["trade_debits"] + t_deb  # type: ignore[operator]
            ca["fees"] = ca["fees"] + fees  # type: ignore[operator]
            ca["total_reserved_delta"] = ca["total_reserved_delta"] + res_d  # type: ignore[operator]
            ca["total_released_delta"] = ca["total_released_delta"] + rel_d  # type: ignore[operator]
            ca["realized_pnl_memo"] = ca["realized_pnl_memo"] + pnl_memo  # type: ignore[operator]
            ca["trade_movement_event_count"] = int(ca["trade_movement_event_count"]) + t_cnt
            ca["reservation_event_count"] = int(ca["reservation_event_count"]) + r_cnt

        movements_by_currency = tuple(
            CurrencyBalanceMovementSummary(
                currency=ccy,
                initial_allocation=ca["initial_allocation"],  # type: ignore[arg-type]
                initial_allocations_in_period=ca["initial_allocations_in_period"],  # type: ignore[arg-type]
                opening_total=ca["opening_total"],  # type: ignore[arg-type]
                opening_available=ca["opening_available"],  # type: ignore[arg-type]
                opening_reserved=ca["opening_reserved"],  # type: ignore[arg-type]
                closing_total=ca["closing_total"],  # type: ignore[arg-type]
                closing_available=ca["closing_available"],  # type: ignore[arg-type]
                closing_reserved=ca["closing_reserved"],  # type: ignore[arg-type]
                trade_credits=ca["trade_credits"],  # type: ignore[arg-type]
                trade_debits=ca["trade_debits"],  # type: ignore[arg-type]
                fees=ca["fees"],  # type: ignore[arg-type]
                net_trade_balance_movement=(
                    ca["trade_credits"] + ca["trade_debits"] + ca["fees"]  # type: ignore[operator]
                ),
                net_balance_change=(ca["closing_total"] - ca["opening_total"]),  # type: ignore[operator]
                total_reserved_delta=ca["total_reserved_delta"],  # type: ignore[arg-type]
                total_released_delta=ca["total_released_delta"],  # type: ignore[arg-type]
                realized_pnl_memo=ca["realized_pnl_memo"],  # type: ignore[arg-type]
                trade_movement_event_count=int(ca["trade_movement_event_count"]),
                reservation_event_count=int(ca["reservation_event_count"]),
            )
            for ccy in sorted(ccy_agg.keys())
            for ca in (ccy_agg[ccy],)
        )

        reconciliation = HistoricalBalanceReconciliationReport(
            reconciled=True,
            initial_balances_matched=True,
            entry_seq_matched=True,
            reservations_matched=True,
            fill_ledger_matched=True,
            realized_pnl_adjustments_matched=True,
            checked_pairs=len(recon_entries),
            mismatched_pairs=0,
            entries=tuple(recon_entries),
            reservation_entries=tuple(res_entries),
            issues=(),
        )

        data_limitations: list[str] = [
            "Per-currency balance movements include base-asset inventory movements and do not represent profit, fiat cash flow, or portfolio equity.",
            "Schema v1 does not persist historical market valuations; historical equity, ROI, drawdown, and unrealized P&L are not available.",
            "Unrelated currencies are never aggregated or converted using invented exchange rates.",
        ]
        if not timestamps_monotonic:
            data_limitations.append(
                "Ledger timestamps are non-monotonic relative to seq_index; full-history replay used canonical seq_index order, and since/until filtering is rejected for this portfolio."
            )

        return HistoricalBalanceReport(
            portfolio_id=portfolio_id,
            schema_version=schema_version,
            period_start=period_start,
            period_end=period_end,
            entry_seq=entry_seq,
            total_ledger_entries_replayed=len(entries),
            period_ledger_entries=period_ledger_entries,
            timestamps_monotonic=timestamps_monotonic,
            initial_allocations_by_exchange_currency=MappingProxyType(init_by_ex_ccy),
            initial_allocations_by_currency=MappingProxyType(init_by_ccy),
            movements_by_currency=movements_by_currency,
            exchange_histories=tuple(exchange_histories),
            reconciliation=reconciliation,
            data_limitations=tuple(data_limitations),
        )


