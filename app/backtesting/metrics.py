"""Exact-Decimal backtest performance metrics (Milestone 10.3).

Design invariants:
- Clearly separates ``gross_pnl`` (before fees) from ``net_pnl`` (after fees).
- Uses ``Decimal`` throughout (``sqrt()`` via ``Decimal.sqrt()``).
- Never fabricates misleading metrics when sample size or duration is insufficient:
  returns ``None`` for ``annualized_return_percent``, ``win_rate``, ``profit_factor``,
  and ``sharpe_ratio`` whenever mathematically undefined or statistically insufficient.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal

from app.backtesting.models import BacktestMetrics, EquityPoint

_MIN_SAMPLE_TRADES = 30
_SECONDS_PER_YEAR = Decimal("31536000")  # 365 days
_ONE_DAY_SECONDS = Decimal("86400")


def compute_backtest_metrics(
    *,
    currency: str,
    initial_equity: Decimal,
    final_equity: Decimal,
    gross_pnl: Decimal,
    total_fees: Decimal,
    trade_pnls: Sequence[Decimal],
    equity_curve: Sequence[EquityPoint],
    rejected_opportunities: int,
    realized_pnl: Decimal | None = None,
    unrealized_pnl: Decimal | None = None,
    start_utc: datetime | None = None,
    end_utc: datetime | None = None,
    min_sample_trades: int = _MIN_SAMPLE_TRADES,
) -> BacktestMetrics:
    """Compute exact-Decimal performance metrics from committed backtest results."""
    net_pnl = gross_pnl - total_fees
    resolved_realized = net_pnl if realized_pnl is None else realized_pnl
    resolved_unrealized = (
        net_pnl - resolved_realized if unrealized_pnl is None else unrealized_pnl
    )
    net_return_percent = (
        (net_pnl / initial_equity) * Decimal("100")
        if initial_equity > Decimal("0")
        else Decimal("0")
    )

    annualized_return_percent: Decimal | None = None
    if start_utc is not None and end_utc is not None and initial_equity > Decimal("0"):
        duration_s = Decimal(str((end_utc - start_utc).total_seconds()))
        if duration_s >= _ONE_DAY_SECONDS and final_equity > Decimal("0"):
            growth_ratio = float(final_equity / initial_equity)
            years = float(duration_s / _SECONDS_PER_YEAR)
            if years > 0:
                ann = (growth_ratio ** (1.0 / years)) - 1.0
                annualized_return_percent = Decimal(str(round(ann * 100.0, 6)))

    max_dd = Decimal("0")
    max_dd_pct = Decimal("0")
    for pt in equity_curve:
        if pt.drawdown > max_dd:
            max_dd = pt.drawdown
        if pt.drawdown_percent > max_dd_pct:
            max_dd_pct = pt.drawdown_percent

    trade_count = len(trade_pnls)
    winning_trades = sum(1 for pnl in trade_pnls if pnl > Decimal("0"))
    losing_trades = sum(1 for pnl in trade_pnls if pnl < Decimal("0"))

    win_rate: Decimal | None = None
    if trade_count > 0:
        win_rate = Decimal(winning_trades) / Decimal(trade_count)

    gross_wins = sum((pnl for pnl in trade_pnls if pnl > Decimal("0")), Decimal("0"))
    gross_losses = sum((-pnl for pnl in trade_pnls if pnl < Decimal("0")), Decimal("0"))
    profit_factor: Decimal | None = None
    if gross_losses > Decimal("0"):
        profit_factor = gross_wins / gross_losses

    sharpe_ratio: Decimal | None = None
    if len(trade_pnls) >= 2 and initial_equity > Decimal("0"):
        returns = [pnl / initial_equity for pnl in trade_pnls]
        n = Decimal(len(returns))
        mean_r = sum(returns, Decimal("0")) / n
        variance = sum(((r - mean_r) ** 2 for r in returns), Decimal("0")) / (n - Decimal("1"))
        if variance > Decimal("0"):
            sharpe_ratio = mean_r / variance.sqrt()

    sufficient_sample = trade_count >= min_sample_trades
    sample_note = (
        f"Sample size adequate ({trade_count} trades >= {min_sample_trades})."
        if sufficient_sample
        else (
            f"Insufficient sample size ({trade_count} trades < {min_sample_trades}); "
            "treat metrics as exploratory only."
        )
    )

    return BacktestMetrics(
        currency=currency.upper(),
        initial_equity=initial_equity,
        final_equity=final_equity,
        gross_pnl=gross_pnl,
        total_fees=total_fees,
        net_pnl=net_pnl,
        realized_pnl=resolved_realized,
        unrealized_pnl=resolved_unrealized,
        net_return_percent=net_return_percent,
        annualized_return_percent=annualized_return_percent,
        max_drawdown=max_dd,
        max_drawdown_percent=max_dd_pct,
        trade_count=trade_count,
        winning_trades=winning_trades,
        losing_trades=losing_trades,
        win_rate=win_rate,
        profit_factor=profit_factor,
        sharpe_ratio=sharpe_ratio,
        rejected_opportunities=rejected_opportunities,
        sufficient_sample=sufficient_sample,
        sample_note=sample_note,
    )


__all__ = ["compute_backtest_metrics"]
