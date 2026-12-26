"""Deterministic backtesting engine with mark-to-market valuation (Milestone 10.3).

Accounting guarantees:
- Values EVERY non-zero initial asset balance (both quote and base inventory) using
  contemporaneous historical mid-prices available at or before the simulation timestamp.
- Never uses future prices or live exchange data for valuation (zero look-ahead).
- Values cash balances and open inventory at every equity-curve observation so adverse
  inventory repricing produces accurate mark-to-market drawdown even without realized trades.
- Converts fees in non-quote currencies using contemporaneous historical prices (or
  ``fill.fill_price`` when the fee currency matches the fill's base asset), and raises an
  explicit ``ValueError("UNSUPPORTED_FEE_CURRENCY: ...")`` if no conversion price exists.
- Preserves exact identities:
  - ``net_pnl == final_equity - initial_equity``
  - ``gross_pnl == net_pnl + total_fees``
  - ``unrealized_pnl == net_pnl - realized_pnl``
  - ``equity_curve[-1].equity == metrics.final_equity``
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from app.backtesting.metrics import compute_backtest_metrics
from app.backtesting.models import BacktestConfig, BacktestResult, EquityPoint
from app.data.models import OrderBookSnapshot
from app.data.validator import MarketDataValidator
from app.database.connection import DatabaseConnection
from app.database.persistence_service import PersistenceService
from app.historical.models import HistoricalOrderBookSnapshotEvent
from app.replay.adapter import ReplayExecutionAdapter
from app.replay.config import ReplayConfig
from app.replay.engine import CandidateSpec, ReplayEngine
from app.replay.market_state import MarketStateReconstructor
from app.replay.source import HistoricalDatasetSource, ScheduledEnvelope
from app.risk.engine import RiskEngine
from app.risk.fees import FeeSchedule
from app.strategies.cross_exchange import CrossExchangeArbitrageEngine
from app.trading.portfolio import PortfolioState


def _mid_price_from_snapshot(book: OrderBookSnapshot | HistoricalOrderBookSnapshotEvent) -> Decimal | None:
    if not book.bids or not book.asks:
        return None
    best_bid = max(lvl.price for lvl in book.bids)
    best_ask = min(lvl.price for lvl in book.asks)
    return (best_bid + best_ask) / Decimal("2")


def _value_total_equity_in_quote(
    balances_by_currency: Mapping[str, Decimal],
    mark_prices: Mapping[str, Decimal],
    quote_ccy: str,
    *,
    at_ts: datetime,
) -> Decimal:
    total = Decimal("0")
    for raw_ccy, qty in balances_by_currency.items():
        ccy = raw_ccy.upper()
        if qty == Decimal("0"):
            continue
        if ccy == quote_ccy:
            total += qty
            continue
        pair = f"{ccy}/{quote_ccy}"
        price = mark_prices.get(pair)
        if price is None:
            raise ValueError(
                f"MISSING_VALUATION_PRICE: cannot value balance {qty} {ccy} in {quote_ccy} "
                f"at {at_ts.isoformat()} without a contemporaneous historical price for {pair}."
            )
        total += qty * price
    return total


def _balances_map_from_state(state: PortfolioState) -> dict[str, Decimal]:
    return dict(state.total_equity)


def _balances_map_from_initial(
    initial_balances: Mapping[str, Mapping[str, Decimal]],
) -> dict[str, Decimal]:
    totals: dict[str, Decimal] = {}
    for bal_map in initial_balances.values():
        for raw_ccy, qty in bal_map.items():
            ccy = raw_ccy.upper()
            totals[ccy] = totals.get(ccy, Decimal("0")) + Decimal(str(qty))
    return totals


class BacktestEngine:
    """Runs deterministic offline backtests over validated Milestone 10.1 datasets."""

    def __init__(
        self,
        *,
        dataset_root: str | Path,
        replay_root: str | Path,
        fee_schedule: FeeSchedule | None = None,
        protected_db_paths: Sequence[str | Path] = (),
    ) -> None:
        self._dataset_root = Path(dataset_root)
        self._replay_root = Path(replay_root)
        self._fee_schedule = fee_schedule or FeeSchedule()
        self._protected_db_paths = tuple(protected_db_paths)

    def _collect_initial_mark_prices(
        self,
        config: BacktestConfig,
    ) -> dict[str, Decimal]:
        """Collect contemporaneous historical prices strictly ``<= start_utc`` (no look-ahead)."""
        if config.start_utc is None:
            return {}
        source = HistoricalDatasetSource(
            self._dataset_root,
            config.dataset_id,
            expected_manifest_sha256=config.dataset_manifest_sha256,
            availability_mode=config.availability_mode,
            limits=config.limits,
        )
        prices: dict[str, Decimal] = {}
        latest_ts_by_pair: dict[str, datetime] = {}
        for env in source.verify_and_stream():
            if env.effective_ts > config.start_utc:
                continue
            if config.exchanges and env.event.exchange not in config.exchanges:
                continue
            if isinstance(env.event, HistoricalOrderBookSnapshotEvent):
                mid = _mid_price_from_snapshot(env.event)
                if mid is not None:
                    sym = env.event.symbol.upper()
                    prev_ts = latest_ts_by_pair.get(sym)
                    if prev_ts is None or env.effective_ts >= prev_ts:
                        prices[sym] = mid
                        latest_ts_by_pair[sym] = env.effective_ts
        return prices

    def run(
        self,
        config: BacktestConfig,
        *,
        run_id: str,
        portfolio_id: str | None = None,
    ) -> BacktestResult:
        """Execute a deterministic backtest strictly within ``[start_utc, end_utc]``."""
        quote_ccy = config.quote_currency.upper()
        initial_totals = _balances_map_from_initial(config.initial_balances)

        # Require contemporaneous historical valuation at start_utc for all non-quote balances.
        mark_prices: dict[str, Decimal] = self._collect_initial_mark_prices(config)
        initial_equity: Decimal | None = None
        if config.start_utc is not None:
            initial_equity = _value_total_equity_in_quote(
                initial_totals,
                mark_prices,
                quote_ccy,
                at_ts=config.start_utc,
            )

        replay_config = ReplayConfig(
            dataset_id=config.dataset_id,
            dataset_manifest_sha256=config.dataset_manifest_sha256,
            availability_mode=config.availability_mode,
            fidelity_tier=config.fidelity_tier,
            l2_gap_policy=config.l2_gap_policy,
            scope="cross_exchange" if config.strategy_kind == "cross_exchange" else "single_exchange",
            exchanges=config.exchanges,
            symbols=config.symbols,
            sync=config.sync,
            limits=config.limits,
        )
        risk_engine = RiskEngine(config.risk_policy)
        validator = MarketDataValidator(
            max_age_seconds=int(config.sync.max_book_age_seconds) + 1
            if config.sync.max_book_age_seconds >= Decimal("1")
            else 1
        )
        skew_s = float(config.sync.max_venue_skew_ms or 0) / 1000.0
        strategy = CrossExchangeArbitrageEngine(
            self._fee_schedule,
            validator=validator,
            min_profit_percent=config.min_profit_percent,
            max_timestamp_skew_seconds=skew_s,
        )

        directions: list[tuple[str, str, str]] = []
        for sym in sorted(config.symbols):
            for buy_ex in sorted(config.exchanges):
                for sell_ex in sorted(config.exchanges):
                    if buy_ex != sell_ex:
                        directions.append((sym, buy_ex, sell_ex))

        # Contemporaneous mark-to-market curve tracking during replay (zero look-ahead).
        curve: list[EquityPoint] = []
        peak_equity: Decimal = initial_equity or Decimal("0")
        observed_prices_by_ts: dict[datetime, dict[str, Decimal]] = {}

        if initial_equity is not None and config.start_utc is not None:
            curve.append(
                EquityPoint(
                    timestamp_utc=config.start_utc,
                    equity=initial_equity,
                    drawdown=Decimal("0"),
                    drawdown_percent=Decimal("0"),
                    realized_pnl=Decimal("0"),
                    unrealized_pnl=Decimal("0"),
                )
            )

        def _candidate_generator(
            env: ScheduledEnvelope,
            market_state: MarketStateReconstructor,
            clock_now: datetime,
        ) -> list[CandidateSpec]:
            out: list[CandidateSpec] = []
            for sym, buy_ex, sell_ex in directions:
                if env.event.symbol != sym:
                    continue
                if env.event.exchange not in (buy_ex, sell_ex):
                    continue

                def _recalc(
                    books: Mapping[tuple[str, str], OrderBookSnapshot],
                    now_ts: datetime,
                    *,
                    _sym: str = sym,
                    _buy: str = buy_ex,
                    _sell: str = sell_ex,
                ):
                    return strategy.evaluate_direction(
                        symbol=_sym,
                        buy_exchange=_buy,
                        sell_exchange=_sell,
                        buy_book=books.get((_buy, _sym)),
                        sell_book=books.get((_sell, _sym)),
                        quote_amount=config.trade_quote_amount,
                        now=now_ts,
                    )

                out.append(
                    CandidateSpec(
                        required_legs=((buy_ex, sym), (sell_ex, sym)),
                        recalculate=_recalc,
                    )
                )
            return out

        def _on_event(
            env: ScheduledEnvelope,
            market_state: MarketStateReconstructor,
            adapter: ReplayExecutionAdapter,
            clock_now: datetime,
        ) -> None:
            nonlocal initial_equity, peak_equity
            book = market_state.get_executable_book(
                env.event.exchange,
                env.event.symbol,
                now=clock_now,
                max_age_seconds=config.sync.max_book_age_seconds,
            )
            if book is not None:
                mid = _mid_price_from_snapshot(book)
                if mid is not None:
                    mark_prices[env.event.symbol.upper()] = mid
            observed_prices_by_ts[clock_now] = dict(mark_prices)

            state = adapter.snapshot(now=clock_now)
            if initial_equity is None:
                # Only reachable when config.start_utc is None.
                initial_equity = _value_total_equity_in_quote(
                    initial_totals, mark_prices, quote_ccy, at_ts=clock_now
                )
                peak_equity = initial_equity

            equity = _value_total_equity_in_quote(
                _balances_map_from_state(state), mark_prices, quote_ccy, at_ts=clock_now
            )
            if equity > peak_equity:
                peak_equity = equity
            dd = peak_equity - equity
            dd_pct = (dd / peak_equity) * Decimal("100") if peak_equity > Decimal("0") else Decimal("0")
            realized = state.realized_pnl.get(quote_ccy, Decimal("0"))
            unrealized = (equity - initial_equity) - realized

            pt = EquityPoint(
                timestamp_utc=clock_now,
                equity=equity,
                drawdown=dd,
                drawdown_percent=dd_pct,
                realized_pnl=realized,
                unrealized_pnl=unrealized,
            )
            if curve and curve[-1].timestamp_utc == clock_now:
                curve[-1] = pt
            else:
                curve.append(pt)

        pid = portfolio_id or f"bt-{run_id}"
        engine = ReplayEngine(
            replay_config=replay_config,
            paper_config=config.paper_config,
            risk_engine=risk_engine,
            dataset_root=self._dataset_root,
            replay_root=self._replay_root,
            initial_balances=config.initial_balances,
            portfolio_id=pid,
            protected_db_paths=self._protected_db_paths,
            fee_schedule=self._fee_schedule,
            fixed_fee_rate=config.fixed_fee_rate,
            fixed_adverse_slippage_percent=config.fixed_adverse_slippage_percent,
        )
        replay_result = engine.run(
            run_id=run_id,
            candidate_generator=_candidate_generator,
            start_utc=config.start_utc,
            end_utc=config.end_utc,
            on_event=_on_event,
        )

        # Read back committed portfolio & execution history for exact fee/P&L reconciliation.
        persistence = PersistenceService(DatabaseConnection(replay_result.db_path))
        ledger, history = persistence.load_portfolio_snapshot(pid)
        final_state = ledger.snapshot(now=config.end_utc)

        if initial_equity is None:
            initial_equity = _value_total_equity_in_quote(
                initial_totals,
                mark_prices,
                quote_ccy,
                at_ts=config.start_utc or final_state.created_at,
            )

        # Convert ALL fill fees (quote and non-quote) using contemporaneous historical prices.
        total_fees = Decimal("0")
        for ex in history:
            ex_ts = ex.completed_at or ex.started_at
            ex_prices = observed_prices_by_ts.get(ex_ts, mark_prices)
            for fill in ex.fills:
                fee_ccy = fill.fee_currency.upper()
                if fill.fee_amount == Decimal("0"):
                    continue
                if fee_ccy == quote_ccy:
                    total_fees += fill.fee_amount
                elif fill.symbol.upper() == f"{fee_ccy}/{quote_ccy}":
                    # Exact contemporaneous execution price for base-currency fees.
                    total_fees += fill.fee_amount * fill.fill_price
                else:
                    pair = f"{fee_ccy}/{quote_ccy}"
                    conv_price = ex_prices.get(pair)
                    if conv_price is None:
                        raise ValueError(
                            f"UNSUPPORTED_FEE_CURRENCY: cannot convert fee "
                            f"{fill.fee_amount} {fee_ccy} to {quote_ccy} without a "
                            f"contemporaneous historical price for {pair}."
                        )
                    total_fees += fill.fee_amount * conv_price

        final_equity = (
            curve[-1].equity
            if curve
            else _value_total_equity_in_quote(
                _balances_map_from_state(final_state),
                mark_prices,
                quote_ccy,
                at_ts=config.end_utc or final_state.updated_at,
            )
        )
        net_pnl = final_equity - initial_equity
        gross_pnl = net_pnl + total_fees
        realized_pnl = final_state.realized_pnl.get(quote_ccy, Decimal("0"))
        unrealized_pnl = net_pnl - realized_pnl

        trade_pnls: list[Decimal] = []
        for ex in history:
            exec_pnl = sum(
                (
                    entry.amount
                    for entry in ledger.entries
                    if entry.execution_id == ex.execution_id
                    and entry.entry_type == "realized_pnl_adjustment"
                    and entry.currency.upper() == quote_ccy
                ),
                Decimal("0"),
            )
            trade_pnls.append(exec_pnl)

        metrics = compute_backtest_metrics(
            currency=quote_ccy,
            initial_equity=initial_equity,
            final_equity=final_equity,
            gross_pnl=gross_pnl,
            total_fees=total_fees,
            realized_pnl=realized_pnl,
            unrealized_pnl=unrealized_pnl,
            trade_pnls=trade_pnls,
            equity_curve=curve,
            rejected_opportunities=replay_result.executions_rejected,
            start_utc=config.start_utc,
            end_utc=config.end_utc,
        )

        return BacktestResult(
            config=config,
            replay_result=replay_result,
            metrics=metrics,
            equity_curve=tuple(curve),
            executions_count=len(history),
            financial_output_digest=replay_result.financial_output_digest,
        )


__all__ = ["BacktestEngine"]
