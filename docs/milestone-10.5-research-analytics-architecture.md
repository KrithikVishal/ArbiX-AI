# Milestone 10.5 — Research Analytics Architecture

> **Status:** Design-only architecture proposal awaiting independent review and explicit approval.
> **Baseline `HEAD`:** `3d85f0de51651633ce22c7ad20501dc5ecfc6e90`
> **Constraints:** Python 3.12 · Exact `Decimal` arithmetic · No new mandatory dependencies · No SQLite Schema v1 changes · Offline paper-trading research only · No live trading, exchange credentials, wallets, deposits, or withdrawals.

This document specifies the architecture for **Milestone 10.5 (Research Analytics)** — the final milestone of ArbiX AI. It does **not** implement code, modify existing modules, alter database schemas, or add dependencies.

---

## 1. Existing Components and Reuse Assessment

All paths and interfaces below were inspected directly at commit `3d85f0de51651633ce22c7ad20501dc5ecfc6e90`.

| Component | Verified Location & Interfaces | Reuse Verdict | Verified Gaps / Constraints |
|---|---|---|---|
| **SQLite Schema v1** | `app/database/schema.py` (`portfolios`, `portfolio_initial_balances`, `portfolio_balances`, `portfolio_positions`, `portfolio_reservations`, `portfolio_settled_fills`, `executions`, `orders`, `fills`, `ledger_entries`) | Reuse read-only, **no migration** | `executions` includes `risk_assessment_json` (evaluated notional, net profit, net return %, rejection reasons), **not** `strategy_kind`, decision-time top-of-book reference prices, mark-to-market equity curves, fee-conversion provenance, or walk-forward window metadata. |
| **Read-Only DB Adapter** | `app/database/read_only_connection.py` (`ReadOnlyDatabaseConnection`: `mode=ro`, `PRAGMA query_only=ON`, WAL compatible, no write `transaction()`) | Reuse verbatim | Required boundary for all analytics queries over isolated `replay.db`. |
| **Core Analytics** | `app/analytics/service.py` (`AnalyticsService`: `get_portfolio_analytics()`, `get_execution_performance_report()`, `get_portfolio_profitability_report()`, `get_historical_balance_report()`), `app/analytics/metrics.py` (`compute_rate()`, `compute_average_decimal()`, `compute_duration_statistics()`, `compute_nearest_rank_percentile()`, `compute_fill_ratio()`) | Reuse verbatim | Does **not** compute research-level metrics: trade expectancy, average win/loss, drawdown duration, return volatility, Sortino ratio, capital utilization, turnover, peak capital, cross-run comparison, sensitivity sweeps, or degradation analysis. |
| **Replay Engine** | `app/replay/engine.py` (`ReplayRunResult`: `status`, `replay_spec_id`, `run_id`, `events_processed`, `executions_attempted`, `executions_persisted`, `executions_rejected`, `ambiguity_count`, `late_dropped_events`, `dropped_unsynced_deltas`, `total_resync_count`, `resync_records_truncated`, `peak_scheduler_buffer`, `financial_output_digest`, `db_path`, `rejection_reasons`, `rejection_reasons_truncated`) | Reuse verbatim | Does not persist `ReplayRunResult` into SQLite; research analytics accepts `ReplayRunResult` / `BacktestResult` objects directly (or serialized JSON sidecar artifacts). |
| **Backtesting** | `app/backtesting/models.py` (`BacktestConfig`, `BacktestMetrics`, `BacktestResult`, `EquityPoint`, `FeeConversionRecord`), `app/backtesting/metrics.py` (`compute_backtest_metrics()`) | Reuse verbatim | Already computes `initial_equity`, `final_equity`, `gross_pnl`, `total_fees`, `net_pnl`, `realized_pnl`, `unrealized_pnl`, `net_return_percent`, `annualized_return_percent`, `max_drawdown`, `max_drawdown_percent`, `trade_count`, `winning_trades`, `losing_trades`, `win_rate`, `profit_factor`, `sharpe_ratio`, `rejected_opportunities`, `sufficient_sample`, and retains bounded `fee_conversion_records`. **Note:** `BacktestMetrics.sharpe_ratio` currently uses per-trade returns with no explicit annualization/periodicity metadata; research analytics must report sampling assumptions explicitly and mark irregular per-trade ratios as non-annualized. |
| **Validation** | `app/validation/models.py` (`TimeWindow`, `SplitConfig`, `WalkForwardConfig`, `WalkForwardWindow`, `WindowEvaluation`, `ValidationReport`), `app/validation/validator.py` (`WalkForwardValidator`) | Reuse verbatim | Computes `aggregate_oos_net_pnl`, `aggregate_oos_trades`, `mean_oos_return_percent`, `mean_return_degradation_percent`, `test_period_isolated`, `sufficient_sample`, `limitations`. Does **not** compute per-window consistency ratios (% profitable OOS windows), median/IQR degradation, or parameter-sensitivity summaries. |
| **Output & Analyst** | `app/analyst/output_writer.py`, `app/analyst/renderers.py` | Reuse pattern (or thin wrapper) | Provides atomic, hard-link-safe exact-`Decimal` JSON and Markdown rendering conventions. No dashboard duplication. |

**Key architectural principle:**
Research analytics is a **pure, read-only, deterministic aggregation layer** over already-committed `AnalyticsService` reports (via `ReadOnlyDatabaseConnection`), `BacktestResult` objects, and `ValidationReport` objects. It **never** recomputes portfolio balances, fill settlement, or cost basis from scratch, and **never** introduces a second accounting convention or modifies SQLite Schema v1.

---

## 2. Proposed Module and Class Structure

Extend the existing `app/analytics/` package with focused, decoupled research modules (avoiding a parallel top-level package):

```text
app/analytics/
├── __init__.py                   # Existing + additive Milestone 10.5 exports
├── exceptions.py                 # Existing AnalyticsError / AnalyticsDataError
├── metrics.py                    # Existing pure Decimal helpers (reused verbatim)
├── models.py                     # Existing Milestones 7.0–7.3 models (unchanged)
├── repository.py                 # Existing read-only SQLite queries (unchanged)
├── service.py                    # Existing AnalyticsService (unchanged)
├── research_models.py            # [NEW] Immutable Pydantic v2 research models & provenance
├── research_metrics.py           # [NEW] Pure Decimal statistical & capital-efficiency functions
├── research_service.py           # [NEW] ResearchAnalyticsService orchestrating single/multi-run reports
└── research_renderer.py          # [NEW] Deterministic JSON & Markdown research report renderers
```

### Core Classes / Models
- `MetricValue[T]` / `AnnotatedMetric`: pairs a numeric value (`Decimal | None`) with `status: Literal["available", "unavailable", "insufficient_sample"]`, `unit: str`, `formula_id: str`, `source_refs: tuple[str, ...]`, and `warning: str | None`.
- `SamplingAssumptions`: explicit `basis: Literal["per_trade", "regular_time_series"]`, `period_seconds: int | None`, `annualization_factor: Decimal | None`, `risk_free_rate: Decimal`, `observation_count: int`.
- `ResearchPerformanceSummary`: net/gross P&L, return %, realized vs. mark-to-market P&L, trade expectancy, win/loss rates, profit factor, average win/loss, payoff ratio, max drawdown, drawdown duration, return volatility, Sharpe, Sortino (with `SamplingAssumptions`).
- `ResearchExecutionSummary`: execution success/rejection rates, realized vs. expected profitability (from `executions.risk_assessment_json` where present), fee impact & per-currency fee breakdown (from `fee_conversion_records` and `PortfolioProfitabilityReport`), slippage/deviation status (explicitly `"unavailable"` when reference price is absent), order/fill statistics (reused from `ExecutionPerformanceReport`).
- `ExposureAndCapitalSummary`: capital utilization, inventory exposure, holding duration (only when paired open/close data exists), turnover, peak capital requirement.
- `ResearchBreakdowns`: breakdowns by `strategy_kind`, `symbol`, `exchange`, `exchange_pair`, `market_regime` (explicitly `"unavailable"` unless externally labeled), `time_period`, and `walk_forward_window`.
- `RobustnessReport`: IS vs. OOS comparison, cross-window consistency, sensitivity sweep summaries (fees, slippage, latency, execution assumptions), and stress-scenario degradation.
- `ResearchReport`: top-level immutable report combining all sections, `provenance` (commit/engine versions, `replay_spec_id`, `dataset_manifest_sha256`, `financial_output_digest`, retrieval timestamps, read-transaction count), `data_availability_matrix`, `warnings`, and deterministic `report_sha256`.

---

## 3. Data Flow

```mermaid
flowchart TD
    RDB[("Isolated replay.db\n(Schema v1, read-only)")] --> RO["ReadOnlyDatabaseConnection\n(mode=ro, query_only=ON)"]
    RO --> AS["AnalyticsService\n(existing M7.0–M7.3 reports)"]
    BT["BacktestResult\n(equity_curve, metrics,\nfee_conversion_records, replay_result)"] --> RS["ResearchAnalyticsService"]
    WF["ValidationReport\n(windows, IS/OOS metrics,\ndegradation)"] --> RS
    SW["Sensitivity / Stress Runs\n(sequence of BacktestResult)"] --> RS
    AS --> RS
    RS --> RM["research_metrics.py\n(pure exact-Decimal math,\nexplicit None / warnings)"]
    RM --> RR["ResearchReport\n(immutable, provenance,\ndata availability, warnings)"]
    RR --> REN["research_renderer.py\n(canonical JSON & Markdown)"]
```

**Separation of truth:**
- Committed trade/balance/fill/ledger truth → `AnalyticsService` via `ReadOnlyDatabaseConnection`.
- Mark-to-market equity curve, drawdown, and fee-conversion provenance → `BacktestResult` (with explicit check that `replay_result.financial_output_digest == backtest_result.financial_output_digest`).
- Train/test/walk-forward isolation provenance → `ValidationReport` (verifies `test_period_isolated is True`).
- No live exchange calls, no write transactions, no re-implementation of settlement or cost-basis accounting.

---

## 4. Metric Definitions, Formulas, Units, and Assumptions

All monetary math uses exact finite `Decimal` (rejecting `bool`, `float`, `NaN`, `Infinity`). **Every** metric records its unit, formula, source data, assumptions, and failure/`None` condition.

### 4.1 Performance Metrics

| Metric | Formula | Unit | Source Data | Assumptions / `None` / Warning Behavior |
|---|---|---|---|---|
| **Net P&L** | `final_equity - initial_equity` (mark-to-market) and `realized_pnl` (separate field) | `quote_currency` | `BacktestMetrics` / `PortfolioProfitabilityReport` | Never merges realized and unrealized without labeling both. |
| **Gross P&L** | `net_pnl + total_fees_quote` | `quote_currency` | `BacktestMetrics` + `fee_conversion_records` | Equals net P&L plus all quote-converted fees. |
| **Net Return %** | `(net_pnl / initial_equity) * 100` | `%` | `BacktestMetrics` | `None` if `initial_equity <= 0`. Denominator is always initial total mark-to-market equity. |
| **Win Rate / Loss Rate** | `winning_trades / trade_count`; `losing_trades / trade_count` (breakeven counted separately as `flat_trades`) | fraction `[0, 1]` | Per-execution `realized_pnl_adjustment` deltas | `None` when `trade_count == 0`. Breakeven trades are neither wins nor losses. |
| **Average Win / Average Loss** | `sum(wins) / winning_trades`; `abs(sum(losses)) / losing_trades` | `quote_currency` | Per-execution `realized_pnl_adjustment` | `None` when `winning_trades == 0` / `losing_trades == 0`. |
| **Payoff Ratio** | `avg_win / avg_loss` | ratio | Above | `None` when `avg_loss is None` or `== 0`. |
| **Profit Factor** | `sum(wins) / abs(sum(losses))` | ratio | Above | `None` when gross losses `== 0` (never reports `Infinity`). |
| **Trade Expectancy** | `(win_rate * avg_win) - (loss_rate * avg_loss)` (equivalently `sum(trade_pnls) / trade_count`) | `quote_currency / trade` | Per-execution `realized_pnl_adjustment` | `None` when `trade_count == 0`. Flagged `insufficient_sample` when `trade_count < min_sample_trades` (default `30`). |
| **Maximum Drawdown (abs / %)** | `max(peak_i - equity_i)` and `max((peak_i - equity_i) / peak_i * 100)` | `quote_currency` / `%` | `BacktestResult.equity_curve` | Computed on **total mark-to-market equity**, never realized P&L alone. `None` if curve empty. |
| **Max Drawdown Duration** | Longest contiguous interval `(t_end - t_start)` where `equity(t) < prior_peak` (including unrecovered tail marked `is_unrecovered=True`) | `seconds` | `BacktestResult.equity_curve` | `None` if curve has `< 2` points or zero drawdown; flags `is_unrecovered=True` when peak is never regained before `end_utc`. |
| **Return Volatility** | Sample std dev: `sqrt(sum((r_i - mean_r)^2) / (n - 1))` | fraction | Regular-interval equity returns OR per-trade returns | `None` if `n < 2` or variance `< 0`. Never treats missing intervals as `0` return. |
| **Sharpe Ratio** | `(mean_r - rf_per_period) / std_dev_r` (optional annualization `* sqrt(annualization_factor)` **only** when `basis == "regular_time_series"` and interval is verified uniform) | dimensionless | Regular-interval returns (default `rf=0`) | `None` if `n < min_ratio_observations` (default `30` for regular series; explicitly flagged if computed on `< 30` exploratory), `std_dev == 0`, or irregular sampling without explicit `basis="per_trade"` opt-in. |
| **Sortino Ratio** | `(mean_r - mar_per_period) / downside_deviation`, where `downside_deviation = sqrt(sum(min(0, r_i - mar)^2) / n)` | dimensionless | Same return series & `SamplingAssumptions` | `None` if `n < min_ratio_observations`, downside count `== 0`, or `downside_deviation == 0`. Never reports `Infinity`. |

### 4.2 Execution Analytics

| Metric | Formula | Unit | Source Data | Assumptions / Limitations |
|---|---|---|---|---|
| **Success / Rejection Rates** | `executions_persisted / executions_attempted`; `executions_rejected / executions_attempted` | fraction | `ReplayRunResult` | `None` when `executions_attempted == 0`. Keeps execution-time risk rejections separate from strategy non-opportunities. |
| **Realized vs. Expected Profitability** | `realized_exec_pnl - expected_net_profit` (where `expected_net_profit` comes from `executions.risk_assessment_json.evaluated_net_profit` and `realized_exec_pnl` from `realized_pnl_adjustment` entries for that `execution_id`) | `quote_currency` & `%` | `executions.risk_assessment_json` + `ledger_entries` | `unavailable` if `evaluated_net_profit` is absent/null in `risk_assessment_json`. Never fabricates expected profit. |
| **Fee Impact (% of Gross Profit / Notional)** | `total_fees_quote / gross_pnl * 100` (when `gross_pnl > 0`); `total_fees_quote / total_executed_notional * 100` | `%` | `fee_conversion_records` + `BacktestMetrics` | `None` if denominator `<= 0`. Warns explicitly if `fee_conversion_records_truncated is True` (aggregate `total_fees` remains exact). |
| **Fee-Currency Breakdown** | Sum of `fee_amount` by `(exchange_id, fee_currency)` and sum of `fee_in_quote` by `source` (`quote_currency`, `fill_execution_price`, `venue_mark_price`) | native & `quote_currency` | `fee_conversion_records` + `PortfolioProfitabilityReport` | Never sums distinct native currencies together. |
| **Slippage / Price Deviation** | `unavailable` in Schema v1 without reference decision price | `bps` / `quote_currency` | Future external reference-price attachment only | **Explicit limitation:** Current `orders`/`fills` tables do **not** persist decision-time mid/top-of-book prices. Must report `status="unavailable"` rather than guessing zero slippage. |
| **Order & Fill Statistics** | Reused verbatim: `fill_ratio`, `fill_ratio_distribution`, `unfilled_quantity`, `has_mixed_leg_fills`, duration stats (`min`/`mean`/`p50`/`p95`/`max`) | counts / ratios / `seconds` | `ExecutionPerformanceReport` | Never duplicated from `app/analytics/service.py`. |

### 4.3 Exposure and Capital Efficiency

| Metric | Formula | Unit | Source Data | Assumptions / Limitations |
|---|---|---|---|---|
| **Peak Capital Requirement** | `max(reserved_or_deployed_notional_t)` across observed executions / equity curve (with fallback `initial_equity` labeled as allocated capital) | `quote_currency` | `BacktestResult.equity_curve` + executed order notionals | Explicitly distinguishes **allocated** capital (`initial_equity`) from **deployed** trade notional (`sum(fill_qty * fill_price)`). |
| **Capital Utilization** | Time-weighted or event-weighted `deployed_notional / total_equity` | fraction `[0, 1]` | `equity_curve` (if `open_exposure` populated) or execution notionals | `unavailable` when `open_exposure` series is not populated; never reports misleading `0`. |
| **Inventory Exposure** | End-of-run and peak per-`(exchange_id, currency)` balance totals & quote-equivalent values | native & `quote_currency` | `HistoricalBalanceReport` + venue mark prices | Quote-equivalent marked `"unavailable"` when no valid contemporaneous venue price exists. |
| **Holding Duration** | Interval from position open (`quantity: 0 -> > 0`) to close (`quantity: > 0 -> 0`) per `(exchange_id, symbol)` | `seconds` | Canonical fill replay (`fills` + `executions`) | `unavailable` for positions still open at `end_utc` or seeded with pre-existing untracked inventory. |
| **Turnover** | `total_executed_notional_quote / mean_equity_quote` (or `initial_equity` when curve has `< 2` points, explicitly labeled) | multiple (`x`) | `SymbolAnalyticsBreakdown.executed_notional_quote` + `equity_curve` | `None` if denominator `<= 0`. |

### 4.4 Research Breakdowns

- **By Strategy (`strategy_kind`):** sourced from `BacktestConfig.strategy_kind` (never guessed from DB alone).
- **By Trading Pair (`symbol`):** reused from `SymbolAnalyticsBreakdown` / `SymbolProfitabilityBreakdown`.
- **By Exchange & Exchange Pair:** reused from `ExchangeAnalyticsBreakdown` / `ExchangeProfitabilityBreakdown`; exchange pairs `(buy_exchange, sell_exchange)` derived from multi-leg execution orders (single-exchange executions labeled separately).
- **By Market Conditions:** explicit `status="unavailable"` unless caller supplies deterministic external regime tags (e.g., spread/volatility buckets computed from historical snapshots with zero look-ahead).
- **By Time Period:** UTC calendar day / custom non-overlapping UTC windows (reusing `AnalyticsService` period filtering with `since <= until` validation).
- **By Walk-Forward Window:** directly wraps `ValidationReport.windows` preserving `index`, `train`, `test`, `purge_gap_seconds`, and `selected_params`.

### 4.5 Robustness Analysis

- **In-Sample vs. Out-of-Sample:** per-window `in_sample_metrics`, `out_of_sample_metrics`, `return_degradation_percent`, plus `median_degradation`, `iqr_degradation`, and `pct_profitable_oos_windows` (`count(oos_net_pnl > 0) / len(windows)`).
- **Sensitivity Analysis:** deterministic aggregation across a sequence of `BacktestResult` runs varying one explicit axis (`fee_rate`, `slippage_percent`, `max_venue_skew_ms`, `max_book_age_seconds`, or `min_profit_percent`), verifying all runs share identical `dataset_manifest_sha256` and `initial_balances`.
- **Stress-Scenario Degradation:** delta between baseline `BacktestResult` and labeled stress `BacktestResult`s (e.g., spike, outage, L2 gap resync), reporting P&L delta, drawdown delta, and execution-count delta.

---

## 5. Input Validation and Insufficient-Data Behavior

| Condition | Exact Behavior |
|---|---|
| Zero trades (`trade_count == 0`) | `win_rate=None`, `loss_rate=None`, `avg_win=None`, `avg_loss=None`, `payoff_ratio=None`, `profit_factor=None`, `expectancy=None`, `sharpe_ratio=None`, `sortino_ratio=None`, `sufficient_sample=False`, warning `"ZERO_TRADES"`. |
| Zero variance / zero downside deviation | `sharpe_ratio=None` / `sortino_ratio=None` (never `Infinity`, `NaN`, or `0`). Warning `"ZERO_VARIANCE"` / `"ZERO_DOWNSIDE_DEVIATION"`. |
| Missing intervals in time series | **Never** forward-filled with zero returns. Missing gaps are counted in `missing_interval_count` and flagged `"IRREGULAR_SAMPLING"`; annualized Sharpe/Sortino suppressed (`None`). |
| `< min_sample_trades` (default `30`) | `sufficient_sample=False` with explicit `"INSUFFICIENT_SAMPLE"` warning. Ratios are suppressed or marked `status="insufficient_sample"` — never presented as conclusive. |
| Missing expected profit or reference price | `status="unavailable"`, value `None`, warning citing exact missing source field. |
| Truncated upstream diagnostics | Propagates `fee_conversion_records_truncated`, `rejection_reasons_truncated`, `resync_records_truncated` into `ResearchReport.warnings`. |
| Cross-run digest / manifest mismatch in sensitivity sweep | Fails loudly with `AnalyticsDataError("INCOMPATIBLE_RESEARCH_INPUTS")` before aggregating. |
| `bool`, `float`, `NaN`, `Infinity`, or naive timestamps | Rejected strictly at Pydantic validation time. |

---

## 6. Determinism and Reproducibility Strategy

- Every `ResearchReport` carries a canonical exact-`Decimal` SHA-256 `report_sha256` computed over sorted JSON keys (`separators=(",", ":")`, `allow_nan=False`), excluding wall-clock generation timestamps (`generated_at_utc`) and host file paths.
- Input provenance pins `replay_spec_id`, `dataset_manifest_sha256`, `financial_output_digest`, `python_version`, `sqlite_version`, and `pydantic_version`.
- Two research reports generated from identical `BacktestResult` / `ValidationReport` / `replay.db` inputs produce bit-for-bit identical `report_sha256` regardless of execution time or host path.
- JSON/Markdown serialization reuses the atomic, hard-link-safe writer pattern from `app/analyst/output_writer.py`.

---

## 7. Walk-Forward and Out-of-Sample Evaluation Contracts

- `ResearchAnalyticsService.analyze_validation(report: ValidationReport)` strictly requires `report.test_period_isolated is True`; otherwise raises `AnalyticsDataError("TEST_PERIOD_NOT_ISOLATED")`.
- Re-verifies every `WindowEvaluation` satisfies `(w.test.start_utc - w.train.end_utc).total_seconds() >= w.purge_gap_seconds` (rejecting any overlap with `DATA_LEAKAGE_DETECTED`).
- Never selects, ranks, or re-optimizes strategy parameters using out-of-sample metrics.
- Reports both aggregate OOS totals and per-window dispersion (`min`, `median`, `max`, `iqr`, `pct_profitable_oos_windows`) so one lucky window cannot mask broad degradation.

---

## 8. Performance and Memory Constraints

- All database reads execute through `ReadOnlyDatabaseConnection` with parameterized SQL queries and existing indexes (`idx_orders_execution`, `idx_fills_execution`, `idx_ledger_portfolio_seq`).
- Per-execution and per-fill aggregations stream in single passes where practical; retained detailed samples (e.g., per-execution expected-vs-realized delta list) are explicitly bounded via a configurable `max_detail_records` (default `10_000`) with exact aggregate counts and `*_truncated` flags.
- Sensitivity/stress comparisons accept pre-computed `BacktestResult` summaries rather than holding all raw SQLite connections or full event streams open simultaneously.
- No new mandatory dependencies (`numpy`, `pandas`, `scipy` are **not** required; `Decimal.sqrt()` and pure-Python sorting handle all statistics deterministically).

---

## 9. Testing Strategy

1. **Pure metric unit tests (`tests/test_research_metrics.py`):**
   - Exact hand-verified `Decimal` results for expectancy, win/loss/flat rates, avg win/loss, payoff ratio, profit factor, drawdown & unrecovered drawdown duration, sample std dev, Sharpe, Sortino, turnover.
   - Edge cases: zero trades, all wins (profit factor `None`, Sortino `None`), all losses, zero variance, irregular sampling, missing intervals (never zero-filled), `NaN`/`Infinity`/`bool`/`float` rejection.
2. **Service & provenance tests (`tests/test_research_analytics_service.py`):**
   - Single-run research report from real `BacktestEngine` run against isolated `replay.db` via `ReadOnlyDatabaseConnection`.
   - Realized vs. expected profitability extracted from `executions.risk_assessment_json`.
   - Slippage explicitly reported as `"unavailable"` when no reference price exists.
   - Fee-currency breakdown reconciling with `fee_conversion_records` (including truncation propagation).
   - Holding duration on open vs. closed positions and untracked inventory.
3. **Validation & robustness tests (`tests/test_research_robustness.py`):**
   - Rejection of `test_period_isolated=False` and overlapping train/test windows (`DATA_LEAKAGE_DETECTED`).
   - Cross-window consistency, degradation dispersion, single-lucky-window detection.
   - Sensitivity sweep mismatch rejection (`INCOMPATIBLE_RESEARCH_INPUTS`).
4. **Determinism, renderer & adversarial tests (`tests/test_research_renderer.py`):**
   - Identical `report_sha256` across repeated runs with differing wall-clock timestamps.
   - JSON/Markdown round-trip preserving exact `Decimal` strings (no float rounding).
   - Read-only enforcement (zero write queries, zero schema modifications).
   - Bounded detail retention with exact counts and truncation flags.

---

## 10. Implementation Sequence (Independently Reviewable Sub-Milestones)

1. **10.5a — Models & Pure Metrics:** `app/analytics/research_models.py`, `app/analytics/research_metrics.py`, `tests/test_research_metrics.py`.
   - *Gate:* Exact `Decimal` math, explicit `SamplingAssumptions`, zero-trade/zero-variance/irregular-interval safeguards.
2. **10.5b — Research Service & Robustness:** `app/analytics/research_service.py`, additive exports in `app/analytics/__init__.py`, `tests/test_research_analytics_service.py`, `tests/test_research_robustness.py`.
   - *Gate:* Strictly reuses `AnalyticsService`, `ReadOnlyDatabaseConnection`, `BacktestResult`, and `ValidationReport`; enforces OOS isolation and truncation propagation; no Schema v1 changes.
3. **10.5c — Deterministic Renderers & End-to-End Integration:** `app/analytics/research_renderer.py`, `tests/test_research_renderer.py`.
   - *Gate:* Reproducible `report_sha256`, exact-`Decimal` JSON/Markdown output, full pytest suite passing, final ArbiX AI sign-off.

---

## 11. Unresolved Questions for Review Approval

1. **Default sample-size thresholds:** Proposed `min_sample_trades = 30` and `min_ratio_observations = 30`. Confirm whether stricter or configurable thresholds are preferred.
2. **Slippage reference price source:** Confirm whether Milestone 10.5 should strictly report slippage as `"unavailable"` (preserving Schema v1 unchanged) rather than introducing an optional external sidecar file for decision-time top-of-book prices.
3. **CLI / Analyst integration:** Should Milestone 10.5 expose a thin `python -m app.analytics.research` CLI or keep research report generation library-only in 10.5c?
4. **Regular-interval equity resampling:** `BacktestResult.equity_curve` is currently event-timestamped (irregular). Confirm that annualized Sharpe/Sortino should remain `None` unless the caller supplies a verified regular-interval return series.
