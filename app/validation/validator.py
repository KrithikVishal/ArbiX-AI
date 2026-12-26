"""Walk-forward strategy validator with strict out-of-sample isolation (Milestone 10.3).

Guarantees:
- Parameter selection sees ONLY each window's **train** split metrics.
- Selected parameters are evaluated strictly on the isolated **test** split.
- Reports per-window and aggregate out-of-sample performance plus degradation analysis.
- Explicitly flags insufficient sample sizes; never presents unreliable metrics as conclusive.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from decimal import Decimal
from typing import Any

from app.backtesting.models import BacktestMetrics
from app.validation.models import (
    TimeWindow,
    ValidationReport,
    WalkForwardConfig,
    WindowEvaluation,
)
from app.validation.splitter import create_walk_forward_windows

EvaluatorFn = Callable[[TimeWindow, dict[str, Any]], BacktestMetrics]


class WalkForwardValidator:
    """Runs rolling or anchored walk-forward validation with zero train/test leakage."""

    def __init__(self, *, min_total_oos_trades: int = 30) -> None:
        if min_total_oos_trades < 1:
            raise ValueError("min_total_oos_trades must be >= 1.")
        self._min_total_oos_trades = min_total_oos_trades

    def validate(
        self,
        *,
        start_utc: datetime,
        end_utc: datetime,
        config: WalkForwardConfig,
        param_grid: Sequence[dict[str, Any]],
        evaluate_fn: EvaluatorFn,
        score_fn: Callable[[BacktestMetrics], Decimal] | None = None,
    ) -> ValidationReport:
        """Select parameters on train windows only and evaluate on isolated test windows."""
        if not param_grid:
            raise ValueError("param_grid must contain at least one parameter dictionary.")

        scorer = score_fn or (lambda m: m.net_return_percent)
        windows = create_walk_forward_windows(start_utc, end_utc, config)
        evaluations: list[WindowEvaluation] = []

        for win in windows:
            # 1. Select best parameters strictly using the TRAIN window (no test access).
            best_params: dict[str, Any] | None = None
            best_train_metrics: BacktestMetrics | None = None
            best_score: Decimal | None = None

            for params in param_grid:
                train_metrics = evaluate_fn(win.train, dict(params))
                score = scorer(train_metrics)
                if best_score is None or score > best_score:
                    best_score = score
                    best_params = dict(params)
                    best_train_metrics = train_metrics

            assert best_params is not None and best_train_metrics is not None

            # 2. Evaluate ONLY the chosen parameters on the isolated TEST window.
            oos_metrics = evaluate_fn(win.test, best_params)
            degradation = best_train_metrics.net_return_percent - oos_metrics.net_return_percent

            evaluations.append(
                WindowEvaluation(
                    window=win,
                    selected_params=best_params,
                    in_sample_metrics=best_train_metrics,
                    out_of_sample_metrics=oos_metrics,
                    return_degradation_percent=degradation,
                )
            )

        agg_pnl = sum((e.out_of_sample_metrics.net_pnl for e in evaluations), Decimal("0"))
        agg_trades = sum(e.out_of_sample_metrics.trade_count for e in evaluations)
        n = Decimal(len(evaluations))
        mean_oos_ret = (
            sum((e.out_of_sample_metrics.net_return_percent for e in evaluations), Decimal("0")) / n
        )
        degs = [
            e.return_degradation_percent
            for e in evaluations
            if e.return_degradation_percent is not None
        ]
        mean_deg = (
            sum(degs, Decimal("0")) / Decimal(len(degs))
            if degs
            else None
        )

        sufficient = agg_trades >= self._min_total_oos_trades
        limitations: list[str] = []
        if not sufficient:
            limitations.append(
                f"INSUFFICIENT_OOS_SAMPLE: {agg_trades} total out-of-sample trades "
                f"(< {self._min_total_oos_trades}); results are exploratory and inconclusive."
            )
        if len(evaluations) < 3:
            limitations.append(
                f"FEW_WINDOWS: only {len(evaluations)} walk-forward window(s) evaluated."
            )

        return ValidationReport(
            mode=config.mode,
            windows=tuple(evaluations),
            aggregate_oos_net_pnl=agg_pnl,
            aggregate_oos_trades=agg_trades,
            mean_oos_return_percent=mean_oos_ret,
            mean_return_degradation_percent=mean_deg,
            test_period_isolated=True,
            sufficient_sample=sufficient,
            limitations=tuple(limitations),
        )


__all__ = ["EvaluatorFn", "WalkForwardValidator"]
