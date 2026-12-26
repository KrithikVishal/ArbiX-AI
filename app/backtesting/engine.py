"""Deterministic backtesting engine with venue-specific mark-to-market valuation (Milestone 10.3).

Accounting guarantees:
- Venue-specific mark-to-market prices keyed by ``(exchange, symbol)`` storing
  ``(mid_price, observation_ts)``. Never overwrites one venue's price with another's.
- Initial valuation uses ONLY historical observations at or before ``start_utc``.
- Raises ``MISSING_VALUATION_PRICE`` if a non-quote balance lacks a price on its own
  venue, and ``STALE_VALUATION_PRICE`` if that venue's price exceeds ``max_book_age_seconds``.
- Fee conversion provenance is captured at execution time per committed fill (NO
  unbounded ``observed_prices_by_ts`` dictionary retention):
  - Quote currency: conversion price ``1`` (``source="quote_currency"``).
  - Traded pair's base currency: exact ``fill.fill_price`` (``source="fill_execution_price"``).
  - Other fee currency: contemporaneous price on THAT SAME exchange
    (``source="venue_mark_price"``), never another venue as fallback.
  - Missing/stale conversion prices fail explicitly with ``UNSUPPORTED_FEE_CURRENCY`` /
    ``STALE_FEE_CONVERSION_PRICE``.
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
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.backtesting.metrics import compute_backtest_metrics
from app.backtesting.models import (
    BacktestConfig,
    BacktestResult,
    EquityPoint,
    FeeConversionRecord,
)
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
from app.trading.models import PaperFill
from app.trading.portfolio import PortfolioState

VenueMarkPrices = dict[tuple[str, str], tuple[Decimal, datetime]]


def _mid_price_from_snapshot(
    book: OrderBookSnapshot | HistoricalOrderBookSnapshotEvent,
) -> Decimal | None:
    if not book.bids or not book.asks:
        return None
    best_bid = max(lvl.price for lvl in book.bids)
    best_ask = min(lvl.price for lvl in book.asks)
    return (best_bid + best_ask) / Decimal("2")


def _lookup_venue_price(
    mark_prices: VenueMarkPrices,
    *,
    exchange: str,
    symbol: str,
    at_ts: datetime,
    max_age_seconds: Decimal,
    context: str,
    missing_code: str,
    stale_code: str,
) -> Decimal:
    key = (exchange.lower(), symbol.upper())
    entry = mark_prices.get(key)
    if entry is None:
        raise ValueError(
            f"{missing_code}: {context} — no historical price for {key[1]} on '{key[0]}' "
            f"at {at_ts.isoformat()}."
        )
    price, price_ts = entry
    if price_ts > at_ts:
        raise ValueError(
            f"LOOK_AHEAD_PRICE: {context} — price timestamp {price_ts.isoformat()} "
            f"is after {at_ts.isoformat()}."
        )
    age_s = Decimal(str((at_ts - price_ts).total_seconds()))
    if age_s > max_age_seconds:
        raise ValueError(
            f"{stale_code}: {context} — price for {key[1]} on '{key[0]}' at "
            f"{price_ts.isoformat()} is {age_s}s old (limit {max_age_seconds}s)."
        )
    return price


def _value_balances_by_exchange(
    exchange_balances: Mapping[tuple[str, str], Decimal],
    mark_prices: VenueMarkPrices,
    quote_ccy: str,
    *,
    at_ts: datetime,
    max_age_seconds: Decimal,
) -> Decimal:
    """Value every ``(exchange, currency)`` balance strictly on its own venue."""
    total = Decimal("0")
    for (ex, raw_ccy), qty in exchange_balances.items():
        if qty == Decimal("0"):
            continue
        ccy = raw_ccy.upper()
        if ccy == quote_ccy:
            total += qty
            continue
        pair = f"{ccy}/{quote_ccy}"
        price = _lookup_venue_price(
            mark_prices,
            exchange=ex,
            symbol=pair,
            at_ts=at_ts,
            max_age_seconds=max_age_seconds,
            context=f"balance {qty} {ccy} on '{ex}'",
            missing_code="MISSING_VALUATION_PRICE",
            stale_code="STALE_VALUATION_PRICE",
        )
        total += qty * price
    return total


def _balances_from_initial(
    initial_balances: Mapping[str, Mapping[str, Decimal]],
) -> dict[tuple[str, str], Decimal]:
    out: dict[tuple[str, str], Decimal] = {}
    for ex, bal_map in initial_balances.items():
        norm_ex = ex.lower()
        for raw_ccy, qty in bal_map.items():
            ccy = raw_ccy.upper()
            out[(norm_ex, ccy)] = out.get((norm_ex, ccy), Decimal("0")) + Decimal(str(qty))
    return out


def _balances_from_state(state: PortfolioState) -> dict[tuple[str, str], Decimal]:
    return {
        (bal.exchange_id.lower(), bal.currency.upper()): bal.total
        for bal in state.balances.values()
    }


def _convert_fill_fee(
    fill: PaperFill,
    *,
    execution_id: str,
    quote_ccy: str,
    mark_prices: VenueMarkPrices,
    at_ts: datetime,
    max_age_seconds: Decimal,
) -> FeeConversionRecord | None:
    if fill.fee_amount == Decimal("0"):
        return None
    fee_ccy = fill.fee_currency.upper()
    ex = fill.exchange_id.lower()
    if fee_ccy == quote_ccy:
        return FeeConversionRecord(
            execution_id=execution_id,
            fill_id=fill.fill_id,
            exchange_id=ex,
            fee_currency=fee_ccy,
            fee_amount=fill.fee_amount,
            conversion_pair=None,
            conversion_price=Decimal("1"),
            fee_in_quote=fill.fee_amount,
            source="quote_currency",
            timestamp_utc=at_ts,
        )
    pair = f"{fee_ccy}/{quote_ccy}"
    if fill.symbol.upper() == pair:
        return FeeConversionRecord(
            execution_id=execution_id,
            fill_id=fill.fill_id,
            exchange_id=ex,
            fee_currency=fee_ccy,
            fee_amount=fill.fee_amount,
            conversion_pair=pair,
            conversion_price=fill.fill_price,
            fee_in_quote=fill.fee_amount * fill.fill_price,
            source="fill_execution_price",
            timestamp_utc=at_ts,
        )
    conv_price = _lookup_venue_price(
        mark_prices,
        exchange=ex,
        symbol=pair,
        at_ts=at_ts,
        max_age_seconds=max_age_seconds,
        context=f"fee {fill.fee_amount} {fee_ccy} on '{ex}' (fill {fill.fill_id})",
        missing_code="UNSUPPORTED_FEE_CURRENCY",
        stale_code="STALE_FEE_CONVERSION_PRICE",
    )
    return FeeConversionRecord(
        execution_id=execution_id,
        fill_id=fill.fill_id,
        exchange_id=ex,
        fee_currency=fee_ccy,
        fee_amount=fill.fee_amount,
        conversion_pair=pair,
        conversion_price=conv_price,
        fee_in_quote=fill.fee_amount * conv_price,
        source="venue_mark_price",
        timestamp_utc=at_ts,
    )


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

    def _collect_initial_mark_prices(self, config: BacktestConfig) -> VenueMarkPrices:
        """Collect venue-specific historical prices strictly ``<= start_utc`` (no look-ahead)."""
        if config.start_utc is None:
            return {}
        source = HistoricalDatasetSource(
            self._dataset_root,
            config.dataset_id,
            expected_manifest_sha256=config.dataset_manifest_sha256,
            availability_mode=config.availability_mode,
            limits=config.limits,
        )
        prices: VenueMarkPrices = {}
        for env in source.verify_and_stream_merged(
            exchanges=config.exchanges,
            symbols=config.symbols,
        ):
            if env.effective_ts > config.start_utc:
                continue
            if isinstance(env.event, HistoricalOrderBookSnapshotEvent):
                mid = _mid_price_from_snapshot(env.event)
                if mid is not None:
                    key = (env.event.exchange.lower(), env.event.symbol.upper())
                    prev = prices.get(key)
                    if prev is None or env.effective_ts >= prev[1]:
                        prices[key] = (mid, env.effective_ts)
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
        max_age = config.sync.max_book_age_seconds
        initial_ex_balances = _balances_from_initial(config.initial_balances)

        mark_prices: VenueMarkPrices = self._collect_initial_mark_prices(config)
        initial_equity: Decimal | None = None
        if config.start_utc is not None:
            initial_equity = _value_balances_by_exchange(
                initial_ex_balances,
                mark_prices,
                quote_ccy,
                at_ts=config.start_utc,
                max_age_seconds=max_age,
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
            max_age_seconds=int(max_age) + 1 if max_age >= Decimal("1") else 1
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

        curve: list[EquityPoint] = []
        peak_equity: Decimal = initial_equity or Decimal("0")
        total_fees = Decimal("0")
        recorded_exec_count = 0
        fee_records: list[FeeConversionRecord] = []
        fee_record_count = 0
        fee_records_truncated = False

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
            nonlocal initial_equity, peak_equity, total_fees, recorded_exec_count
            nonlocal fee_record_count, fee_records_truncated
            ex = env.event.exchange.lower()
            sym = env.event.symbol.upper()
            book = market_state.get_executable_book(
                ex,
                sym,
                now=clock_now,
                max_age_seconds=max_age,
            )
            if book is not None:
                mid = _mid_price_from_snapshot(book)
                if mid is not None:
                    # Update ONLY the (exchange, symbol) for this valid book.
                    mark_prices[(ex, sym)] = (mid, book.timestamp)

            # Capture fee conversion provenance for any newly committed executions
            # at exact contemporaneous execution time (no unbounded price history).
            history = adapter.execution_history
            while recorded_exec_count < len(history):
                new_exec = history[recorded_exec_count]
                for fill in new_exec.fills:
                    rec = _convert_fill_fee(
                        fill,
                        execution_id=new_exec.execution_id,
                        quote_ccy=quote_ccy,
                        mark_prices=mark_prices,
                        at_ts=clock_now,
                        max_age_seconds=max_age,
                    )
                    if rec is not None:
                        total_fees += rec.fee_in_quote
                        fee_record_count += 1
                        if len(fee_records) < config.max_fee_conversion_records:
                            fee_records.append(rec)
                        else:
                            fee_records_truncated = True
                recorded_exec_count += 1

            state = adapter.snapshot(now=clock_now)
            if initial_equity is None:
                initial_equity = _value_balances_by_exchange(
                    initial_ex_balances,
                    mark_prices,
                    quote_ccy,
                    at_ts=clock_now,
                    max_age_seconds=max_age,
                )
                peak_equity = initial_equity

            equity = _value_balances_by_exchange(
                _balances_from_state(state),
                mark_prices,
                quote_ccy,
                at_ts=clock_now,
                max_age_seconds=max_age,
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

        persistence = PersistenceService(DatabaseConnection(replay_result.db_path))
        ledger, history = persistence.load_portfolio_snapshot(pid)
        final_state = ledger.snapshot(now=config.end_utc)

        if initial_equity is None:
            initial_equity = _value_balances_by_exchange(
                initial_ex_balances,
                mark_prices,
                quote_ccy,
                at_ts=config.start_utc or final_state.created_at,
                max_age_seconds=max_age,
            )

        final_equity = (
            curve[-1].equity
            if curve
            else _value_balances_by_exchange(
                _balances_from_state(final_state),
                mark_prices,
                quote_ccy,
                at_ts=config.end_utc or final_state.updated_at,
                max_age_seconds=max_age,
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
            fee_conversion_records=tuple(fee_records),
            fee_conversion_record_count=fee_record_count,
            fee_conversion_records_truncated=fee_records_truncated,
        )


__all__ = [
    "BacktestEngine",
    "FeeConversionRecord",
    "VenueMarkPrices",
]
