"""Pure exact-Decimal research metrics for Milestone 10.5a.

Contract: docs/milestone-10.5-research-analytics-architecture.md (commit 4524853).

Guarantees:
- Zero database access, zero I/O, zero external API calls.
- Exact ``Decimal`` arithmetic throughout (uses ``Decimal.sqrt()``, never ``float``).
- Never conflates execution-level / fill-level ``realized_pnl_adjustment`` entries
  with completed round-trip trades.
- Never annualizes irregular event-timestamped or per-trade observations.
- Preserves mathematically valid small-sample exploratory metrics with
  ``status="insufficient_sample"`` while keeping mathematically undefined metrics
  as ``value=None, status="unavailable"``.
- Never forward-fills missing time-series intervals with zero returns.
- Never reuses fee-conversion marks or cross-venue prices for inventory valuation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal

from app.analytics.research_models import (
    DEFAULT_MIN_RATIO_OBSERVATIONS,
    DEFAULT_MIN_SAMPLE_TRADES,
    AnnotatedMetric,
    CompletedTradeStatistics,
    DrawdownSummary,
    MetricStatus,
    RiskAdjustedRatioSummary,
    RobustnessSummary,
    SamplingAssumptions,
    TradeOutcome,
    WalkForwardMode,
    WindowDegradationSummary,
    to_exact_decimal,
)


def _unavailable(
    unit: str,
    formula_id: str,
    warning: str,
    source_refs: tuple[str, ...] = (),
) -> AnnotatedMetric:
    return AnnotatedMetric(
        value=None,
        status="unavailable",
        unit=unit,
        formula_id=formula_id,
        source_refs=source_refs,
        warning=warning,
    )


def _metric(
    value: Decimal,
    *,
    status: MetricStatus = "available",
    unit: str,
    formula_id: str,
    source_refs: tuple[str, ...] = (),
    warning: str | None = None,
) -> AnnotatedMetric:
    return AnnotatedMetric(
        value=value,
        status=status,
        unit=unit,
        formula_id=formula_id,
        source_refs=source_refs,
        warning=warning,
    )


def _decimal_quantile(sorted_values: Sequence[Decimal], q: Decimal) -> Decimal:
    """Linear-interpolation quantile over a non-empty sorted Decimal sequence."""
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    pos = q * Decimal(n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - Decimal(lo)
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def compute_completed_trade_statistics(
    trades: Sequence[TradeOutcome],
    *,
    currency: str,
    min_sample_trades: int = DEFAULT_MIN_SAMPLE_TRADES,
) -> CompletedTradeStatistics:
    """Compute statistics strictly from caller-supplied completed round-trip trades."""
    if min_sample_trades < 1:
        raise ValueError("min_sample_trades must be >= 1.")
    target_ccy = currency.strip().upper()
    refs = ("caller:completed_trades",)

    for t in trades:
        if t.quote_currency != target_ccy:
            raise ValueError(
                f"CURRENCY_MISMATCH: trade '{t.trade_id}' uses quote currency "
                f"'{t.quote_currency}', expected '{target_ccy}'."
            )

    n = len(trades)
    if n == 0:
        unavail = lambda uid, fid: _unavailable(uid, fid, "ZERO_TRADES", refs)
        return CompletedTradeStatistics(
            trade_count=0,
            winning_trades=0,
            losing_trades=0,
            flat_trades=0,
            win_rate=unavail("fraction", "completed_trade_win_rate"),
            loss_rate=unavail("fraction", "completed_trade_loss_rate"),
            flat_rate=unavail("fraction", "completed_trade_flat_rate"),
            average_win=unavail(target_ccy, "completed_trade_average_win"),
            average_loss=unavail(target_ccy, "completed_trade_average_loss"),
            payoff_ratio=unavail("ratio", "completed_trade_payoff_ratio"),
            profit_factor=unavail("ratio", "completed_trade_profit_factor"),
            expectancy=unavail(f"{target_ccy}/trade", "completed_trade_expectancy"),
            sufficient_sample=False,
        )

    wins = [t.net_pnl for t in trades if t.net_pnl > Decimal("0")]
    losses = [t.net_pnl for t in trades if t.net_pnl < Decimal("0")]
    flats = n - len(wins) - len(losses)

    sufficient = n >= min_sample_trades
    sample_status: MetricStatus = "available" if sufficient else "insufficient_sample"
    sample_warn = (
        None
        if sufficient
        else f"INSUFFICIENT_SAMPLE: {n} trades < exploratory threshold {min_sample_trades}."
    )

    n_dec = Decimal(n)
    gross_wins = sum(wins, Decimal("0"))
    gross_losses_abs = sum((-pnl for pnl in losses), Decimal("0"))
    total_pnl = sum((t.net_pnl for t in trades), Decimal("0"))

    avg_win_val: Decimal | None = gross_wins / Decimal(len(wins)) if wins else None
    avg_loss_val: Decimal | None = gross_losses_abs / Decimal(len(losses)) if losses else None

    avg_win_metric = (
        _metric(avg_win_val, status=sample_status, unit=target_ccy, formula_id="completed_trade_average_win", source_refs=refs, warning=sample_warn)
        if avg_win_val is not None
        else _unavailable(target_ccy, "completed_trade_average_win", "NO_WINNING_TRADES", refs)
    )
    avg_loss_metric = (
        _metric(avg_loss_val, status=sample_status, unit=target_ccy, formula_id="completed_trade_average_loss", source_refs=refs, warning=sample_warn)
        if avg_loss_val is not None
        else _unavailable(target_ccy, "completed_trade_average_loss", "NO_LOSING_TRADES", refs)
    )

    if avg_win_val is not None and avg_loss_val is not None and avg_loss_val > Decimal("0"):
        payoff_metric = _metric(
            avg_win_val / avg_loss_val,
            status=sample_status,
            unit="ratio",
            formula_id="completed_trade_payoff_ratio",
            source_refs=refs,
            warning=sample_warn,
        )
    else:
        payoff_metric = _unavailable("ratio", "completed_trade_payoff_ratio", "UNDEFINED_PAYOFF_RATIO", refs)

    if gross_losses_abs > Decimal("0"):
        pf_metric = _metric(
            gross_wins / gross_losses_abs,
            status=sample_status,
            unit="ratio",
            formula_id="completed_trade_profit_factor",
            source_refs=refs,
            warning=sample_warn,
        )
    else:
        pf_metric = _unavailable("ratio", "completed_trade_profit_factor", "NO_LOSING_TRADES", refs)

    return CompletedTradeStatistics(
        trade_count=n,
        winning_trades=len(wins),
        losing_trades=len(losses),
        flat_trades=flats,
        win_rate=_metric(Decimal(len(wins)) / n_dec, status=sample_status, unit="fraction", formula_id="completed_trade_win_rate", source_refs=refs, warning=sample_warn),
        loss_rate=_metric(Decimal(len(losses)) / n_dec, status=sample_status, unit="fraction", formula_id="completed_trade_loss_rate", source_refs=refs, warning=sample_warn),
        flat_rate=_metric(Decimal(flats) / n_dec, status=sample_status, unit="fraction", formula_id="completed_trade_flat_rate", source_refs=refs, warning=sample_warn),
        average_win=avg_win_metric,
        average_loss=avg_loss_metric,
        payoff_ratio=payoff_metric,
        profit_factor=pf_metric,
        expectancy=_metric(total_pnl / n_dec, status=sample_status, unit=f"{target_ccy}/trade", formula_id="completed_trade_expectancy", source_refs=refs, warning=sample_warn),
        sufficient_sample=sufficient,
    )


def compute_drawdown_summary(
    equity_points: Sequence[tuple[datetime, Decimal]],
    *,
    currency: str,
) -> DrawdownSummary:
    """Compute mark-to-market max drawdown and longest drawdown duration."""
    target_ccy = currency.strip().upper()
    refs = ("equity_curve",)

    if not equity_points:
        return DrawdownSummary(
            max_drawdown=_unavailable(target_ccy, "max_drawdown_abs", "EMPTY_EQUITY_CURVE", refs),
            max_drawdown_percent=_unavailable("%", "max_drawdown_percent", "EMPTY_EQUITY_CURVE", refs),
            max_drawdown_duration_seconds=_unavailable("seconds", "max_drawdown_duration_seconds", "EMPTY_EQUITY_CURVE", refs),
        )

    parsed: list[tuple[datetime, Decimal]] = []
    for ts, eq in equity_points:
        if ts.tzinfo is None or ts.tzinfo.utcoffset(ts) is None:
            raise ValueError("Equity curve timestamps must be timezone-aware UTC datetimes.")
        dec_eq = to_exact_decimal(eq, "equity")
        if parsed and ts < parsed[-1][0]:
            raise ValueError("Equity curve timestamps must be non-decreasing.")
        parsed.append((ts, dec_eq))

    peak_eq = parsed[0][1]
    peak_ts = parsed[0][0]
    max_dd = Decimal("0")
    max_dd_pct = Decimal("0")
    best_peak_ts: datetime | None = parsed[0][0]
    best_trough_ts: datetime | None = parsed[0][0]

    dd_start_ts: datetime | None = None
    max_dur_s = Decimal("0")
    max_dur_unrecovered = False
    best_recovery_ts: datetime | None = None

    for ts, eq in parsed:
        if eq >= peak_eq:
            if dd_start_ts is not None:
                dur = Decimal(str((ts - dd_start_ts).total_seconds()))
                if dur > max_dur_s:
                    max_dur_s = dur
                    max_dur_unrecovered = False
                    best_recovery_ts = ts
                dd_start_ts = None
            peak_eq = eq
            peak_ts = ts
        else:
            if dd_start_ts is None:
                dd_start_ts = peak_ts
            dd = peak_eq - eq
            if dd > max_dd:
                max_dd = dd
                best_peak_ts = peak_ts
                best_trough_ts = ts
            if peak_eq > Decimal("0"):
                dd_pct = (dd / peak_eq) * Decimal("100")
                if dd_pct > max_dd_pct:
                    max_dd_pct = dd_pct

    is_unrecovered = False
    if dd_start_ts is not None:
        is_unrecovered = True
        tail_dur = Decimal(str((parsed[-1][0] - dd_start_ts).total_seconds()))
        if tail_dur >= max_dur_s:
            max_dur_s = tail_dur
            max_dur_unrecovered = True
            best_recovery_ts = None

    if len(parsed) < 2:
        dur_metric = _unavailable("seconds", "max_drawdown_duration_seconds", "INSUFFICIENT_CURVE_POINTS", refs)
    elif max_dd == Decimal("0"):
        dur_metric = _metric(Decimal("0"), unit="seconds", formula_id="max_drawdown_duration_seconds", source_refs=refs)
    else:
        warn = "UNRECOVERED_DRAWDOWN" if max_dur_unrecovered else None
        dur_metric = _metric(max_dur_s, unit="seconds", formula_id="max_drawdown_duration_seconds", source_refs=refs, warning=warn)

    pct_metric = (
        _metric(max_dd_pct, unit="%", formula_id="max_drawdown_percent", source_refs=refs)
        if peak_eq > Decimal("0") or max_dd_pct > Decimal("0")
        else _unavailable("%", "max_drawdown_percent", "NON_POSITIVE_PEAK_EQUITY", refs)
    )

    return DrawdownSummary(
        max_drawdown=_metric(max_dd, unit=target_ccy, formula_id="max_drawdown_abs", source_refs=refs),
        max_drawdown_percent=pct_metric,
        max_drawdown_duration_seconds=dur_metric,
        is_unrecovered=is_unrecovered,
        peak_timestamp_utc=best_peak_ts if max_dd > Decimal("0") else None,
        trough_timestamp_utc=best_trough_ts if max_dd > Decimal("0") else None,
        recovery_timestamp_utc=best_recovery_ts,
    )


def compute_equity_returns(
    equity_points: Sequence[tuple[datetime, Decimal]],
    *,
    period_seconds: int | None = None,
) -> tuple[tuple[Decimal, ...], int]:
    """Compute fractional equity returns without ever forward-filling missing intervals.

    When ``period_seconds`` is specified, only consecutive points spaced by exactly
    ``period_seconds`` produce a return; larger gaps increment ``missing_interval_count``
    and are NOT filled with zero returns.
    """
    if period_seconds is not None and period_seconds < 1:
        raise ValueError("period_seconds must be >= 1.")
    if len(equity_points) < 2:
        return (), 0

    returns: list[Decimal] = []
    missing_intervals = 0
    for i in range(1, len(equity_points)):
        prev_ts, prev_eq = equity_points[i - 1]
        cur_ts, cur_eq = equity_points[i]
        if prev_ts.tzinfo is None or cur_ts.tzinfo is None:
            raise ValueError("Equity timestamps must be timezone-aware UTC datetimes.")
        if cur_ts < prev_ts:
            raise ValueError("Equity timestamps must be non-decreasing.")
        prev_dec = to_exact_decimal(prev_eq, "equity")
        cur_dec = to_exact_decimal(cur_eq, "equity")

        if period_seconds is not None:
            delta_s = (cur_ts - prev_ts).total_seconds()
            if delta_s != float(period_seconds):
                if delta_s > float(period_seconds):
                    gap_steps = int(delta_s // period_seconds) - 1
                    missing_intervals += max(1, gap_steps)
                else:
                    missing_intervals += 1
                continue

        if prev_dec <= Decimal("0"):
            missing_intervals += 1
            continue
        returns.append((cur_dec - prev_dec) / prev_dec)

    return tuple(returns), missing_intervals


def compute_risk_adjusted_ratios(
    returns: Sequence[Decimal],
    *,
    sampling: SamplingAssumptions,
    min_ratio_observations: int = DEFAULT_MIN_RATIO_OBSERVATIONS,
) -> RiskAdjustedRatioSummary:
    """Compute volatility, Sharpe, and Sortino ratios with strict sampling rules."""
    if min_ratio_observations < 2:
        raise ValueError("min_ratio_observations must be >= 2.")
    clean = [to_exact_decimal(r, "return") for r in returns]
    n = len(clean)
    refs = (f"return_series:{sampling.basis}",)

    if n < 2:
        return RiskAdjustedRatioSummary(
            sampling_assumptions=sampling,
            return_volatility=_unavailable("fraction", "sample_return_volatility", "INSUFFICIENT_OBSERVATIONS", refs),
            downside_deviation=_unavailable("fraction", "downside_deviation", "INSUFFICIENT_OBSERVATIONS", refs),
            downside_observation_count=0,
            sharpe_ratio=_unavailable("dimensionless", "sharpe_ratio", "INSUFFICIENT_OBSERVATIONS", refs),
            sortino_ratio=_unavailable("dimensionless", "sortino_ratio", "INSUFFICIENT_OBSERVATIONS", refs),
            annualized_sharpe_ratio=_unavailable("dimensionless", "annualized_sharpe_ratio", "INSUFFICIENT_OBSERVATIONS", refs),
            annualized_sortino_ratio=_unavailable("dimensionless", "annualized_sortino_ratio", "INSUFFICIENT_OBSERVATIONS", refs),
        )

    n_dec = Decimal(n)
    mean_r = sum(clean, Decimal("0")) / n_dec
    variance = sum(((r - mean_r) ** 2 for r in clean), Decimal("0")) / Decimal(n - 1)
    std_dev = variance.sqrt() if variance > Decimal("0") else Decimal("0")

    sufficient = n >= min_ratio_observations
    sample_status: MetricStatus = "available" if sufficient else "insufficient_sample"
    sample_warn = (
        None
        if sufficient
        else f"INSUFFICIENT_SAMPLE: {n} observations < exploratory threshold {min_ratio_observations}."
    )

    vol_metric = _metric(
        std_dev,
        status=sample_status,
        unit="fraction",
        formula_id="sample_return_volatility",
        source_refs=refs,
        warning=sample_warn,
    )

    # Sharpe ratio
    if std_dev == Decimal("0"):
        sharpe_val: Decimal | None = None
        sharpe_metric = _unavailable("dimensionless", "sharpe_ratio", "ZERO_VARIANCE", refs)
    else:
        sharpe_val = (mean_r - sampling.risk_free_rate_per_period) / std_dev
        sharpe_metric = _metric(
            sharpe_val,
            status=sample_status,
            unit="dimensionless",
            formula_id="sharpe_ratio",
            source_refs=refs,
            warning=sample_warn,
        )

    # Sortino ratio (downside deviation over all n observations against mar_per_period)
    downside_diffs = [min(Decimal("0"), r - sampling.mar_per_period) for r in clean]
    downside_count = sum(1 for d in downside_diffs if d < Decimal("0"))
    downside_var = sum((d * d for d in downside_diffs), Decimal("0")) / n_dec
    downside_dev = downside_var.sqrt() if downside_var > Decimal("0") else Decimal("0")

    if downside_count == 0 or downside_dev == Decimal("0"):
        downside_metric = _unavailable("fraction", "downside_deviation", "ZERO_DOWNSIDE_DEVIATION", refs)
        sortino_val: Decimal | None = None
        sortino_metric = _unavailable("dimensionless", "sortino_ratio", "ZERO_DOWNSIDE_DEVIATION", refs)
    else:
        downside_metric = _metric(
            downside_dev,
            status=sample_status,
            unit="fraction",
            formula_id="downside_deviation",
            source_refs=refs,
            warning=sample_warn,
        )
        sortino_val = (mean_r - sampling.mar_per_period) / downside_dev
        sortino_metric = _metric(
            sortino_val,
            status=sample_status,
            unit="dimensionless",
            formula_id="sortino_ratio",
            source_refs=refs,
            warning=sample_warn,
        )

    # Annualization ONLY permitted on verified regular time series with zero missing intervals.
    can_annualize = (
        sampling.basis == "regular_time_series"
        and sampling.annualization_factor is not None
        and sampling.missing_interval_count == 0
    )
    if not can_annualize:
        ann_reason = (
            "IRREGULAR_SAMPLING_ANNUALIZATION_FORBIDDEN"
            if sampling.basis != "regular_time_series"
            else (
                "MISSING_INTERVALS_ANNUALIZATION_FORBIDDEN"
                if sampling.missing_interval_count > 0
                else "MISSING_ANNUALIZATION_FACTOR"
            )
        )
        ann_sharpe = _unavailable("dimensionless", "annualized_sharpe_ratio", ann_reason, refs)
        ann_sortino = _unavailable("dimensionless", "annualized_sortino_ratio", ann_reason, refs)
    else:
        assert sampling.annualization_factor is not None
        sqrt_factor = sampling.annualization_factor.sqrt()
        ann_sharpe = (
            _metric(
                sharpe_val * sqrt_factor,
                status=sample_status,
                unit="dimensionless",
                formula_id="annualized_sharpe_ratio",
                source_refs=refs,
                warning=sample_warn,
            )
            if sharpe_val is not None
            else _unavailable("dimensionless", "annualized_sharpe_ratio", "ZERO_VARIANCE", refs)
        )
        ann_sortino = (
            _metric(
                sortino_val * sqrt_factor,
                status=sample_status,
                unit="dimensionless",
                formula_id="annualized_sortino_ratio",
                source_refs=refs,
                warning=sample_warn,
            )
            if sortino_val is not None
            else _unavailable("dimensionless", "annualized_sortino_ratio", "ZERO_DOWNSIDE_DEVIATION", refs)
        )

    return RiskAdjustedRatioSummary(
        sampling_assumptions=sampling,
        return_volatility=vol_metric,
        downside_deviation=downside_metric,
        downside_observation_count=downside_count,
        sharpe_ratio=sharpe_metric,
        sortino_ratio=sortino_metric,
        annualized_sharpe_ratio=ann_sharpe,
        annualized_sortino_ratio=ann_sortino,
    )


def compute_turnover(
    *,
    total_executed_notional: Decimal,
    mean_equity: Decimal | None,
    currency: str,
) -> AnnotatedMetric:
    """Compute portfolio turnover (``total_executed_notional / mean_equity``)."""
    notional = to_exact_decimal(total_executed_notional, "total_executed_notional")
    if mean_equity is None:
        return _unavailable("x", "portfolio_turnover", "MISSING_EQUITY_DENOMINATOR")
    eq = to_exact_decimal(mean_equity, "mean_equity")
    if eq <= Decimal("0"):
        return _unavailable("x", "portfolio_turnover", "NON_POSITIVE_EQUITY_DENOMINATOR")
    return _metric(
        notional / eq,
        unit="x",
        formula_id="portfolio_turnover",
        source_refs=(f"executed_notional:{currency.upper()}", "equity_curve"),
    )


def compute_peak_capital_requirement(
    time_resolved_exposure: Sequence[Decimal] | None,
    *,
    currency: str,
) -> AnnotatedMetric:
    """Compute peak simultaneous deployed+reserved capital (never substitutes initial equity)."""
    if not time_resolved_exposure:
        return _unavailable(
            currency.upper(),
            "peak_capital_requirement",
            "TIME_RESOLVED_EXPOSURE_UNAVAILABLE",
        )
    vals = [to_exact_decimal(v, "exposure") for v in time_resolved_exposure]
    return _metric(
        max(vals),
        unit=currency.upper(),
        formula_id="peak_capital_requirement",
        source_refs=("time_resolved_exposure",),
    )


def compute_capital_utilization(
    exposure_and_equity: Sequence[tuple[Decimal, Decimal]] | None,
) -> AnnotatedMetric:
    """Compute mean ``deployed_plus_reserved / total_equity`` from time-resolved series."""
    if not exposure_and_equity:
        return _unavailable(
            "fraction",
            "capital_utilization",
            "TIME_RESOLVED_EXPOSURE_UNAVAILABLE",
        )
    ratios: list[Decimal] = []
    for exp, eq in exposure_and_equity:
        dec_exp = to_exact_decimal(exp, "exposure")
        dec_eq = to_exact_decimal(eq, "total_equity")
        if dec_eq <= Decimal("0"):
            return _unavailable("fraction", "capital_utilization", "NON_POSITIVE_EQUITY")
        ratios.append(dec_exp / dec_eq)
    return _metric(
        sum(ratios, Decimal("0")) / Decimal(len(ratios)),
        unit="fraction",
        formula_id="capital_utilization",
        source_refs=("time_resolved_exposure", "equity_curve"),
    )


def compute_quote_equivalent_exposure(
    balances_by_venue: Mapping[tuple[str, str], Decimal],
    *,
    venue_marks: Mapping[tuple[str, str], tuple[Decimal, datetime]] | None,
    quote_currency: str,
    at_ts: datetime,
    max_age_seconds: Decimal,
) -> AnnotatedMetric:
    """Value non-quote inventory strictly using contemporaneous venue-specific marks.

    Never falls back across exchanges and never reuses fee-conversion marks.
    """
    quote_ccy = quote_currency.strip().upper()
    max_age = to_exact_decimal(max_age_seconds, "max_age_seconds")
    if max_age < Decimal("0"):
        raise ValueError("max_age_seconds cannot be negative.")
    if at_ts.tzinfo is None or at_ts.tzinfo.utcoffset(at_ts) is None:
        raise ValueError("at_ts must be a timezone-aware UTC datetime.")

    total = Decimal("0")
    for (raw_ex, raw_ccy), raw_qty in balances_by_venue.items():
        qty = to_exact_decimal(raw_qty, "balance_quantity")
        if qty == Decimal("0"):
            continue
        ex = raw_ex.strip().lower()
        ccy = raw_ccy.strip().upper()
        if ccy == quote_ccy:
            total += qty
            continue
        if not venue_marks:
            return _unavailable(
                quote_ccy,
                "quote_equivalent_inventory_exposure",
                f"MISSING_VENUE_MARK:{ex}:{ccy}/{quote_ccy}",
            )
        entry = venue_marks.get((ex, f"{ccy}/{quote_ccy}"))
        if entry is None:
            return _unavailable(
                quote_ccy,
                "quote_equivalent_inventory_exposure",
                f"MISSING_VENUE_MARK:{ex}:{ccy}/{quote_ccy}",
            )
        price, mark_ts = entry
        if mark_ts.tzinfo is None or mark_ts > at_ts:
            return _unavailable(
                quote_ccy,
                "quote_equivalent_inventory_exposure",
                f"INVALID_OR_FUTURE_VENUE_MARK:{ex}:{ccy}/{quote_ccy}",
            )
        age_s = Decimal(str((at_ts - mark_ts).total_seconds()))
        if age_s > max_age:
            return _unavailable(
                quote_ccy,
                "quote_equivalent_inventory_exposure",
                f"STALE_VENUE_MARK:{ex}:{ccy}/{quote_ccy}",
            )
        total += qty * to_exact_decimal(price, "mark_price")

    return _metric(
        total,
        unit=quote_ccy,
        formula_id="quote_equivalent_inventory_exposure",
        source_refs=("portfolio_balances", "venue_marks"),
    )


def compute_walk_forward_robustness(
    *,
    mode: WalkForwardMode,
    windows: Sequence[dict[str, object]],
    min_sample_trades: int = DEFAULT_MIN_SAMPLE_TRADES,
) -> RobustnessSummary:
    """Compute equal-window walk-forward degradation (``R_IS - R_OOS`` in percentage points).

    Each item in ``windows`` must supply:
    - ``window_index`` (int)
    - ``in_sample_return_percent`` (Decimal | None)
    - ``out_of_sample_return_percent`` (Decimal | None)
    - ``train_duration_seconds`` (int)
    - ``test_duration_seconds`` (int)
    - ``oos_trade_count`` (int)
    - ``sufficient_sample`` (bool, optional)
    """
    summaries: list[WindowDegradationSummary] = []
    valid_oos_returns: list[Decimal] = []
    valid_degradations: list[Decimal] = []
    profitable_count = 0
    excluded_count = 0
    aggregate_oos_trades = 0
    train_durations: list[int] = []
    warnings: list[str] = []

    for item in windows:
        idx = int(item["window_index"])  # type: ignore[arg-type]
        is_ret_raw = item.get("in_sample_return_percent")
        oos_ret_raw = item.get("out_of_sample_return_percent")
        is_ret = to_exact_decimal(is_ret_raw, "in_sample_return_percent") if is_ret_raw is not None else None
        oos_ret = to_exact_decimal(oos_ret_raw, "out_of_sample_return_percent") if oos_ret_raw is not None else None
        train_dur = int(item["train_duration_seconds"])  # type: ignore[arg-type]
        test_dur = int(item["test_duration_seconds"])  # type: ignore[arg-type]
        oos_trades = int(item.get("oos_trade_count", 0))  # type: ignore[arg-type]
        win_sufficient = bool(item.get("sufficient_sample", oos_trades >= min_sample_trades))

        train_durations.append(train_dur)
        aggregate_oos_trades += oos_trades
        mismatch = train_dur != test_dur
        if mismatch and "TRAIN_TEST_DURATION_MISMATCH" not in warnings:
            warnings.append("TRAIN_TEST_DURATION_MISMATCH")

        if is_ret is None or oos_ret is None:
            excluded_count += 1
            deg_metric = _unavailable("pp", "walk_forward_degradation_pp", "MISSING_WINDOW_RETURN")
            oos_prof: bool | None = None
        else:
            deg_val = is_ret - oos_ret
            deg_status: MetricStatus = "available" if win_sufficient else "insufficient_sample"
            deg_metric = _metric(
                deg_val,
                status=deg_status,
                unit="pp",
                formula_id="walk_forward_degradation_pp",
                source_refs=(f"window:{idx}",),
                warning=None if win_sufficient else "INSUFFICIENT_WINDOW_SAMPLE",
            )
            valid_oos_returns.append(oos_ret)
            valid_degradations.append(deg_val)
            oos_prof = oos_ret > Decimal("0")
            if oos_prof:
                profitable_count += 1

        summaries.append(
            WindowDegradationSummary(
                window_index=idx,
                in_sample_return_percent=is_ret,
                out_of_sample_return_percent=oos_ret,
                degradation_pp=deg_metric,
                train_duration_seconds=train_dur,
                test_duration_seconds=test_dur,
                duration_mismatch_warning=mismatch,
                sufficient_sample=win_sufficient,
                oos_profitable=oos_prof,
            )
        )

    if mode == "anchored" and len(set(train_durations)) > 1:
        warnings.append("ANCHORED_DURATION_GROWTH")

    valid_n = len(valid_oos_returns)
    overall_sufficient = valid_n >= 3 and aggregate_oos_trades >= min_sample_trades
    if valid_n < 3:
        warnings.append("FEW_VALID_WINDOWS")
    if aggregate_oos_trades < min_sample_trades:
        warnings.append("INSUFFICIENT_OOS_SAMPLE")

    agg_status: MetricStatus = "available" if overall_sufficient else "insufficient_sample"
    agg_warn = None if overall_sufficient else "INSUFFICIENT_SAMPLE"

    if valid_n == 0:
        return RobustnessSummary(
            mode=mode,
            total_windows=len(windows),
            valid_window_count=0,
            excluded_window_count=excluded_count,
            window_summaries=tuple(summaries),
            mean_oos_return_percent=_unavailable("%", "mean_oos_return_percent", "NO_VALID_WINDOWS"),
            median_oos_return_percent=_unavailable("%", "median_oos_return_percent", "NO_VALID_WINDOWS"),
            mean_degradation_pp=_unavailable("pp", "mean_degradation_pp", "NO_VALID_WINDOWS"),
            median_degradation_pp=_unavailable("pp", "median_degradation_pp", "NO_VALID_WINDOWS"),
            iqr_degradation_pp=_unavailable("pp", "iqr_degradation_pp", "NO_VALID_WINDOWS"),
            pct_profitable_oos_windows=_unavailable("fraction", "pct_profitable_oos_windows", "NO_VALID_WINDOWS"),
            aggregate_oos_trades=aggregate_oos_trades,
            sufficient_sample=False,
            warnings=tuple(sorted(set(warnings))),
        )

    sorted_oos = sorted(valid_oos_returns)
    sorted_deg = sorted(valid_degradations)
    n_dec = Decimal(valid_n)
    q1 = _decimal_quantile(sorted_deg, Decimal("0.25"))
    q3 = _decimal_quantile(sorted_deg, Decimal("0.75"))

    return RobustnessSummary(
        mode=mode,
        total_windows=len(windows),
        valid_window_count=valid_n,
        excluded_window_count=excluded_count,
        window_summaries=tuple(summaries),
        mean_oos_return_percent=_metric(sum(sorted_oos, Decimal("0")) / n_dec, status=agg_status, unit="%", formula_id="mean_oos_return_percent", warning=agg_warn),
        median_oos_return_percent=_metric(_decimal_quantile(sorted_oos, Decimal("0.5")), status=agg_status, unit="%", formula_id="median_oos_return_percent", warning=agg_warn),
        mean_degradation_pp=_metric(sum(sorted_deg, Decimal("0")) / n_dec, status=agg_status, unit="pp", formula_id="mean_degradation_pp", warning=agg_warn),
        median_degradation_pp=_metric(_decimal_quantile(sorted_deg, Decimal("0.5")), status=agg_status, unit="pp", formula_id="median_degradation_pp", warning=agg_warn),
        iqr_degradation_pp=_metric(q3 - q1, status=agg_status, unit="pp", formula_id="iqr_degradation_pp", warning=agg_warn),
        pct_profitable_oos_windows=_metric(Decimal(profitable_count) / n_dec, status=agg_status, unit="fraction", formula_id="pct_profitable_oos_windows", warning=agg_warn),
        aggregate_oos_trades=aggregate_oos_trades,
        sufficient_sample=overall_sufficient,
        warnings=tuple(sorted(set(warnings))),
    )


__all__ = [
    "compute_capital_utilization",
    "compute_completed_trade_statistics",
    "compute_drawdown_summary",
    "compute_equity_returns",
    "compute_peak_capital_requirement",
    "compute_quote_equivalent_exposure",
    "compute_risk_adjusted_ratios",
    "compute_turnover",
    "compute_walk_forward_robustness",
]
