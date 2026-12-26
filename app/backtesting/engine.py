"""Deterministic backtesting engine built on top of ReplayEngine (Milestone 10.3).

Reuses:
- ``ReplayEngine`` (isolated SQLite, monotonic clock, verified source, fresh risk gate)
- ``CrossExchangeArbitrageEngine`` (verbatim strategy evaluation with ``now=clock_now``)
- ``RiskEngine`` (verbatim pre-trade risk evaluation)
- ``DatabaseConnection`` + ``PersistenceService`` (readback of committed fills & state)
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
from app.replay.config import ReplayConfig
from app.replay.engine import CandidateSpec, ReplayEngine
from app.replay.market_state import MarketStateReconstructor
from app.replay.source import ScheduledEnvelope
from app.risk.engine import RiskEngine
from app.risk.fees import FeeSchedule
from app.strategies.cross_exchange import CrossExchangeArbitrageEngine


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

    def run(
        self,
        config: BacktestConfig,
        *,
        run_id: str,
        portfolio_id: str | None = None,
    ) -> BacktestResult:
        """Execute a deterministic backtest strictly within ``[start_utc, end_utc]``."""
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

        # Build directed exchange pairs deterministically.
        directions: list[tuple[str, str, str]] = []
        for sym in sorted(config.symbols):
            for buy_ex in sorted(config.exchanges):
                for sell_ex in sorted(config.exchanges):
                    if buy_ex != sell_ex:
                        directions.append((sym, buy_ex, sell_ex))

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
        )

        # Read back exact committed portfolio & execution history from isolated replay.db.
        persistence = PersistenceService(DatabaseConnection(replay_result.db_path))
        ledger, history = persistence.load_portfolio_snapshot(pid)
        quote_ccy = config.quote_currency.upper()

        initial_equity = sum(
            (
                Decimal(str(bal_map.get(quote_ccy, Decimal("0"))))
                for bal_map in config.initial_balances.values()
            ),
            Decimal("0"),
        )
        state = ledger.snapshot(now=config.end_utc)

        # Calculate exact fees paid in quote currency and per-execution realized P&L delta.
        total_fees = Decimal("0")
        for ex in history:
            for fill in ex.fills:
                if fill.fee_currency.upper() == quote_ccy:
                    total_fees += fill.fee_amount

        total_realized_net = state.realized_pnl.get(quote_ccy, Decimal("0"))
        # gross_pnl = net realized P&L + quote-denominated fees paid.
        gross_pnl = total_realized_net + total_fees
        final_equity = initial_equity + total_realized_net

        # Build equity curve from committed execution timestamps.
        curve: list[EquityPoint] = []
        peak = initial_equity
        cumulative_realized = Decimal("0")
        trade_pnls: list[Decimal] = []
        if config.start_utc is not None:
            curve.append(
                EquityPoint(
                    timestamp_utc=config.start_utc,
                    equity=initial_equity,
                    drawdown=Decimal("0"),
                    drawdown_percent=Decimal("0"),
                    realized_pnl=Decimal("0"),
                )
            )

        for ex in history:
            exec_pnl = Decimal("0")
            for entry in ledger.entries:
                if (
                    entry.execution_id == ex.execution_id
                    and entry.entry_type == "realized_pnl_adjustment"
                    and entry.currency.upper() == quote_ccy
                ):
                    exec_pnl += entry.amount
            trade_pnls.append(exec_pnl)
            cumulative_realized += exec_pnl
            eq = initial_equity + cumulative_realized
            if eq > peak:
                peak = eq
            dd = peak - eq
            dd_pct = (dd / peak) * Decimal("100") if peak > Decimal("0") else Decimal("0")
            ts = ex.completed_at or ex.started_at
            curve.append(
                EquityPoint(
                    timestamp_utc=ts,
                    equity=eq,
                    drawdown=dd,
                    drawdown_percent=dd_pct,
                    realized_pnl=cumulative_realized,
                )
            )

        metrics = compute_backtest_metrics(
            currency=quote_ccy,
            initial_equity=initial_equity,
            final_equity=final_equity,
            gross_pnl=gross_pnl,
            total_fees=total_fees,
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
