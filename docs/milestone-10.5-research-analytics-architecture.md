# Milestone 10.5 — Research Analytics Architecture (Revised)

> **Status:** Revised design-only architecture proposal awaiting independent review and explicit approval.
> **Baseline `HEAD`:** `09fba62a8e9f36925839fe59cb0926ab76853b00` (previous approved: `3d85f0de51651633ce22c7ad20501dc5ecfc6e90`)
> **Constraints:** Python 3.12 · Exact `Decimal` arithmetic · No new mandatory dependencies · No SQLite Schema v1 changes · Library-only (no CLI entry point) · Offline paper-trading research only · No live trading, exchange credentials, wallets, deposits, or withdrawals.

This document revises the architecture for **Milestone 10.5 (Research Analytics)** — the final milestone of ArbiX AI. It modifies **documentation only**; no production code, tests, dependencies, or database schemas are changed.

---

## Approved Architectural Decisions (Locked)

- Keep **SQLite Schema v1** unchanged (no migration).
- **Slippage / execution-price deviation** remains `status="unavailable"` without a persisted decision-time reference price. No external decision-price sidecar is added in this milestone.
- **No new mandatory dependencies** (`numpy`, `pandas`, `scipy` are not required).
- **Library-only** API for Milestone 10.5; no CLI entry point in this milestone.
- **Annualized Sharpe / Sortino** remain `status="unavailable"` (`None`) for irregular event-timestamped observations.
- Preserve the three independently reviewable implementation phases: **10.5a**, **10.5b**, and **10.5c**.

---

## 1. Existing Components and Reuse Assessment

All paths and interfaces below were inspected directly in source.

| Component | Verified Location & Interfaces | Reuse Verdict | Verified Gaps / Constraints |
|---|---|---|---|
| **SQLite Schema v1** | `app/database/schema.py` (`portfolios`, `portfolio_initial_balances`, `portfolio_balances`, `portfolio_positions`, `portfolio_reservations`, `portfolio_settled_fills`, `executions`, `orders`, `fills`, `ledger_entries`) | Reuse read-only, **no migration** | `executions` includes `risk_assessment_json`, **not** `strategy_kind`, decision-time top-of-book reference prices, equity curves, fee-conversion records, or walk-forward window metadata. |
| **Ledger Settlement Semantics** | `app/trading/portfolio.py:955-1005` (`realized_pnl_adjustment`) | Authoritative contract | Emitted **per sell fill that reduces tracked average-cost inventory**, NOT once per completed round-trip trade. A single execution may emit zero entries (buy-only or untracked-inventory sell), one entry, or multiple entries (partial fills / multi-leg). |
| **Read-Only DB Adapter** | `app/database/read_only_connection.py` (`ReadOnlyDatabaseConnection`: `mode=ro`, `PRAGMA query_only=ON`, WAL compatible, no write `transaction()`) | Reuse verbatim | Required boundary for all analytics queries over isolated `replay.db`. |
| **Core Analytics** | `app/analytics/service.py` (`AnalyticsService`), `app/analytics/metrics.py` | Reuse verbatim | Provides execution counts, fill ratios, duration stats, realized P&L, fees by currency, untracked inventory, and historical balance replay. Does not compute research-level distributions, capital efficiency, or robustness analytics. |
| **Replay & Backtesting** | `app/replay/engine.py` (`ReplayRunResult`), `app/backtesting/models.py` (`BacktestConfig`, `BacktestMetrics`, `BacktestResult`, `EquityPoint`, `FeeConversionRecord`), `app/backtesting/engine.py` | Reuse verbatim | `EquityPoint.open_exposure` defaults to `Decimal("0")` and is **not populated** by `BacktestEngine.run()`. Historical replay snapshots are **not** persisted into SQLite and must not be assumed available to `ResearchAnalyticsService`. |
| **Validation** | `app/validation/models.py` (`WalkForwardWindow`, `WindowEvaluation`, `ValidationReport`), `app/validation/validator.py` (`WalkForwardValidator`) | Reuse verbatim | `return_degradation_percent` is computed at `validator.py:73` as `train.net_return_percent - test.net_return_percent` (percentage-point difference, not a ratio). |
| **Output Pattern** | `app/analyst/output_writer.py`, `app/analyst/renderers.py` | Reuse pattern | Atomic, hard-link-safe exact-`Decimal` JSON and Markdown rendering conventions. |

**Core invariant:** Research analytics is a **pure, read-only, deterministic layer** over already-committed `AnalyticsService` reports (via `ReadOnlyDatabaseConnection`), `BacktestResult` objects, and `ValidationReport` objects. It never reconstructs balances, fill settlement, or cost basis with a separate accounting convention.

---

## 2. Financial Unit of Analysis (Correction 1)

This architecture **does not assume one execution equals one completed trade**.

Based on verified `PortfolioLedger` settlement semantics (`app/trading/portfolio.py:955-1005`), three distinct analytical units are separated and never conflated:

1. **Execution-level (`execution_id`):**
   - Represents one simulated arbitrage execution attempt (potentially multi-leg, multi-fill, partially filled, or rejected).
   - Valid execution-level metrics: `execution_status`, `outcome`, `has_residual_exposure`, `executions_persisted`, `executions_rejected`, `execution_duration_seconds`, and `sum(realized_pnl_adjustment)` scoped to that `execution_id`.
   - **Important:** A buy-only execution or a sell against pre-existing untracked inventory produces **zero** `realized_pnl_adjustment` entries; a cross-exchange execution can close tracked inventory on one venue while opening untracked or residual exposure on another.
2. **Realized-event / fill-level (`fill_id` with `realized_pnl_adjustment`):**
   - One ledger entry per sell fill that reduces tracked average-cost inventory (`closed_qty > 0`).
   - Captures exact realized P&L delta net of that sell fill's quote fee and removed average cost basis.
   - **Not** equivalent to a completed arbitrage round-trip trade.
3. **Position-level (`(exchange_id, symbol)`):**
   - Tracks spot average-cost inventory (`quantity`, `cost_basis`, `average_entry_price`, `gross_quantity_acquired`, `total_buy_fees_base`, `total_buy_fees_quote_equivalent`, `untracked_sold_quantity`, `realized_pnl`, `unrealized_pnl`).
   - Partial closes reduce `quantity` and `cost_basis` proportionally; open inventory retains `quantity > 0` and `unrealized_pnl=None` in Schema v1 without a contemporaneous mark price.
   - **Residual exposure:** Reported as a conservative boolean flag (`has_residual_exposure`) from incomplete executions — never treated as a numeric exposure total.
4. **Completed-trade-level (round-trip attribution):**
   - **Not natively recorded** in Schema v1 or `PortfolioLedger`.
   - Therefore:
     - **Realized-event statistics** (labeled strictly `basis="realized_pnl_adjustment_event"`, e.g., positive/negative/flat realized-event count and sum) may be reported with explicit caveats.
     - **Completed-trade win rate, loss rate, average win/loss, payoff ratio, trade expectancy, and profit factor** are reported as `status="unavailable"` (`value=None`) unless the caller explicitly provides a validated, deterministic `TradeOutcome` sequence representing closed round-trip trades (with documented attribution rules).
     - `ResearchAnalyticsService` **never** silently substitutes `realized_pnl_adjustment` entries or execution-level P&L sums as completed-trade win rate/expectancy/profit factor.

---

## 3. Proposed Module and Class Structure

Extend `app/analytics/` with four additive, library-only modules (no parallel package, no CLI):

```text
app/analytics/
├── __init__.py                   # Existing + additive Milestone 10.5 exports
├── exceptions.py                 # Existing AnalyticsError / AnalyticsDataError
├── metrics.py                    # Existing pure Decimal helpers (reused verbatim)
├── models.py                     # Existing Milestones 7.0–7.3 models (unchanged)
├── repository.py                 # Existing read-only SQLite queries (unchanged)
├── service.py                    # Existing AnalyticsService (unchanged)
├── research_models.py            # [NEW] Immutable Pydantic v2 models, AnnotatedMetric, provenance
├── research_metrics.py           # [NEW] Pure Decimal statistical & capital-efficiency functions
├── research_service.py           # [NEW] ResearchAnalyticsService orchestrating read-only reports
└── research_renderer.py          # [NEW] Deterministic canonical JSON & Markdown renderers
```

### Key Models
- `MetricStatus = Literal["available", "unavailable", "insufficient_sample"]`
- `AnnotatedMetric`: `value: Decimal | None`, `status: MetricStatus`, `unit: str`, `formula_id: str`, `source_refs: tuple[str, ...]`, `warning: str | None = None`.
- `SamplingAssumptions`: `basis: Literal["per_completed_trade", "regular_time_series", "irregular_event_series"]`, `period_seconds: int | None`, `annualization_factor: Decimal | None`, `risk_free_rate_per_period: Decimal`, `mar_per_period: Decimal`, `observation_count: int`, `missing_interval_count: int`.
- `CanonicalResearchPayload`: deterministic financial/research data covered by `report_sha256` (see §6).
- `OperationalProvenance`: explicitly separated nondeterministic runtime metadata **excluded** from `report_sha256` (see §6).
- `ResearchReport`: combines `payload: CanonicalResearchPayload`, `provenance: OperationalProvenance`, `report_sha256: str`, and `warnings: tuple[str, ...]`.

---

## 4. Metric Definitions, Formulas, Units, and Assumptions

All monetary math uses exact finite `Decimal` (rejecting `bool`, `float`, `NaN`, `Infinity`).

### 4.1 Performance Metrics

| Metric | Formula | Unit | Source Data | `None` / `insufficient_sample` / `unavailable` Rule |
|---|---|---|---|---|
| **Net P&L (mark-to-market)** | `final_equity - initial_equity` | `quote_currency` | `BacktestMetrics` | Separate from `realized_pnl`; `unavailable` if no `BacktestResult`. |
| **Realized P&L** | Sum of `realized_pnl_adjustment` per currency | native quote currency | `PortfolioProfitabilityReport` | Never sums distinct currencies. |
| **Gross P&L** | `net_pnl + total_fees_quote` | `quote_currency` | `BacktestMetrics` + `fee_conversion_records` | Only when all fees convert cleanly to `quote_currency`. |
| **Net Return %** | `(net_pnl / initial_equity) * 100` | `%` | `BacktestMetrics` | `None` if `initial_equity <= 0`. |
| **Win / Loss / Flat Rate** | `wins / n`, `losses / n`, `flats / n` | fraction `[0, 1]` | Caller-supplied `completed_trades` only | `unavailable` if no completed-trade attribution; `None` if `n == 0`. |
| **Average Win / Average Loss** | `sum(wins) / n_wins`, `abs(sum(losses)) / n_losses` | `quote_currency` | Caller-supplied `completed_trades` only | `unavailable` without trade attribution; `None` if denominator `== 0`. |
| **Payoff Ratio** | `avg_win / avg_loss` | ratio | Above | `None` if `avg_loss is None` or `== 0`. |
| **Profit Factor** | `sum(wins) / abs(sum(losses))` | ratio | Caller-supplied `completed_trades` only | `None` if gross losses `== 0` (never `Infinity`). |
| **Trade Expectancy** | `sum(trade_pnls) / n` | `quote_currency / trade` | Caller-supplied `completed_trades` only | `unavailable` without trade attribution; `None` if `n == 0`; `status="insufficient_sample"` (value **preserved**) if `0 < n < min_sample_trades`. |
| **Maximum Drawdown (abs / %)** | `max(peak_i - equity_i)` / `max((peak_i - equity_i) / peak_i * 100)` | `quote_currency` / `%` | `BacktestResult.equity_curve` | Computed on total mark-to-market equity; `unavailable` if curve empty. |
| **Max Drawdown Duration** | Longest contiguous `(t_end - t_start)` where `equity(t) < prior_peak` | `seconds` | `BacktestResult.equity_curve` | `None` if `< 2` points or zero drawdown; flags `is_unrecovered=True` if unrecovered at `end_utc`. |
| **Return Volatility** | Sample std dev: `sqrt(sum((r_i - mean_r)^2) / (n - 1))` | fraction | Verified return series | `None` if `n < 2`. Preserved with `status="insufficient_sample"` if `2 <= n < threshold`. |
| **Sharpe Ratio** | `(mean_r - rf_per_period) / std_dev_r` | dimensionless | See §4.6 | **Undefined (`None`)** if `n < 2` or `std_dev_r == 0`. Preserved with `status="insufficient_sample"` if mathematically defined but `n < threshold`. Annualized Sharpe is `unavailable` (`None`) on irregular event-timestamped series. |
| **Sortino Ratio** | `(mean_r - mar_per_period) / sqrt(sum(min(0, r_i - mar)^2) / n)` | dimensionless | See §4.6 | **Undefined (`None`)** if `n < 2`, no downside observations, or downside deviation `== 0`. Preserved with `status="insufficient_sample"` if mathematically defined but `n < threshold`. Annualized Sortino is `unavailable` (`None`) on irregular series. |

### 4.2 Execution Analytics

| Metric | Formula | Unit | Source Data | Status / Caveat |
|---|---|---|---|---|
| **Success / Rejection Rates** | `executions_persisted / executions_attempted`; `executions_rejected / executions_attempted` | fraction | `ReplayRunResult` | `None` when `executions_attempted == 0`. |
| **Realized vs. Expected Profitability** | — (not subtracted by default) | `RiskAssessment.currency` (separate display only) | `executions.risk_assessment_json` (`evaluated_net_profit`) + `ledger_entries` (`realized_pnl_adjustment`) | **Default:** `status="unavailable"`, `value=None` (`INCOMPARABLE_ACCOUNTING_BASIS`). See verified semantics below. |
| **Fee Impact (% of Gross / Notional)** | `total_fees_quote / gross_pnl * 100` (if `gross_pnl > 0`); `total_fees_quote / executed_notional * 100` | `%` | `fee_conversion_records` + `SymbolAnalyticsBreakdown` | Warns if `fee_conversion_records_truncated is True`. |
| **Fee-Currency Breakdown** | Native sum by `(exchange_id, fee_currency)` and quote sum by `source` | native & `quote_currency` | `PortfolioProfitabilityReport` + `fee_conversion_records` | Never sums distinct native currencies together. |
| **Slippage / Price Deviation** | — | — | Not in Schema v1 | Always `status="unavailable"`, `value=None` (approved decision; no sidecar). |
| **Order & Fill Statistics** | Reused verbatim from `ExecutionPerformanceReport` | counts / ratios / `seconds` | `AnalyticsService` | Zero duplicated calculation. |

**Verified `evaluated_net_profit` vs. `realized_pnl_adjustment` Semantics:**
1. **Exact persisted field & path:** Table `executions`, column `risk_assessment_json` (`app/database/schema.py:101`), serialized from `RiskAssessment.evaluated_net_profit: Decimal | None` (`app/risk/models.py:71`), deserialized via `RiskAssessment.model_validate_json()` (`app/database/repositories/execution_repository.py:252`), and read-only by `app/analyst/data_access.py:212-285`.
2. **Meaning, currency & fee semantics:** `RiskEngine.evaluate()` (`app/risk/engine.py:92, 189`) copies `opportunity.net_profit` verbatim into `evaluated_net_profit` (validated finite `Decimal` in `RiskPolicy.currency == opp_currency`). It represents the **whole-opportunity estimated profit, net of estimated taker fees**, at pre-trade risk-check time.
3. **Why subtraction is invalid in general:** `ledger_entries.realized_pnl_adjustment` (`app/trading/portfolio.py:955-1005`) is emitted **per sell fill that reduces tracked average-cost inventory** in that symbol's quote currency — NOT once per whole arbitrage execution:
   - Selling pre-existing **untracked** inventory emits zero `realized_pnl_adjustment` entries even when `evaluated_net_profit > 0`.
   - Partial fills, buy-only fills, or multi-leg cycles do not align with whole-opportunity `evaluated_net_profit`.
   - Accounting currency mismatch occurs whenever a ledger entry's quote currency differs from `RiskAssessment.currency`.
4. **Required behavior:** Report `realized_vs_expected_profitability` as `status="unavailable"`, `value=None` with reason `"INCOMPARABLE_ACCOUNTING_BASIS"`. `evaluated_net_profit` and `exec_realized_pnl` may be shown side-by-side in separate labeled fields (preserving their respective currencies), never subtracted unless the execution is proven to have matching currency, completed status, zero untracked inventory sold, zero residual exposure, and verified complete round-trip attribution.

### 4.3 Inventory Valuation (Correction 2)

- **Native inventory exposure (`status="available"`):** Always reported per `(exchange_id, currency)` from persisted `portfolio_balances` and per `(exchange_id, symbol)` from `portfolio_positions` (`quantity`, `cost_basis`, `untracked_sold_quantity`). Never mixes currencies.
- **Quote-equivalent inventory exposure:**
  - Requires an **explicitly supplied, contemporaneous, venue-specific valuation source** keyed by `(exchange_id, BASE/QUOTE)` with verified UTC timestamps matching the valuation point (within configured `max_book_age_seconds`).
  - `ResearchAnalyticsService` **must NOT** assume historical replay order-book snapshots remain accessible or reside in SQLite.
  - **Fee-conversion marks (`FeeConversionRecord.conversion_price`) must NEVER be reused as general inventory marks**, because they reflect fill-time fee conversion for specific executed fills rather than contemporaneous portfolio-wide venue quotes.
  - Whenever a valid contemporaneous venue-specific valuation source is absent or stale for any non-quote holding, quote-equivalent exposure is reported as `status="unavailable"`, `value=None` with an explicit warning identifying the missing `(exchange_id, currency)`.

### 4.4 Peak Capital Requirement & Efficiency (Correction 3)

Three distinct capital concepts are separated and **never conflated**:

1. **Allocated initial equity (`initial_equity`):** Total mark-to-market value of initial balances at `start_utc` (`quote_currency`). **Not** labeled as peak capital requirement.
2. **Cumulative executed notional & turnover:** `sum(filled_quantity * fill_price)` per symbol/quote currency, and `turnover = total_executed_notional / mean_equity`. **Not** labeled as peak capital requirement.
3. **Peak simultaneous capital deployed or reserved (`peak_capital_requirement`):**
   - Defined as `max_t(deployed_capital_t + reserved_capital_t)` across a **time-resolved exposure series**.
   - **Current codebase fact:** `EquityPoint.open_exposure` in `app/backtesting/models.py` defaults to `Decimal("0")` and is **not populated** by `BacktestEngine.run()`.
   - Therefore, unless the caller supplies a verified, time-resolved simultaneous exposure series, `peak_capital_requirement` and `capital_utilization` **must** return `status="unavailable"`, `value=None` with explanation `"TIME_RESOLVED_EXPOSURE_UNAVAILABLE"`.
4. **Holding duration:** Reported from paired position open (`0 -> > 0`) to close (`> 0 -> 0`) transitions in canonical fill replay; `status="unavailable"` for still-open positions or untracked initial inventory.

### 4.5 Research Breakdowns

- **By Strategy (`strategy_kind`):** from `BacktestConfig.strategy_kind` (never inferred from DB alone).
- **By Symbol / Exchange / Exchange Pair:** reused from `AnalyticsService` breakdowns; exchange pairs `(buy_exchange, sell_exchange)` derived from multi-leg orders.
- **By Market Conditions:** `status="unavailable"` unless caller supplies deterministic, zero-look-ahead regime labels.
- **By Time Period:** UTC calendar day or caller-defined non-overlapping UTC windows.
- **By Walk-Forward Window:** directly wraps `ValidationReport.windows`.

### 4.6 Statistical Metric Semantics (Correction 6)

- **Return series distinction (`SamplingAssumptions.basis`):**
  - `per_completed_trade`: dimensionless return per closed trade (`trade_pnl / capital_base_for_trade`). Irregularly spaced in calendar time; **never annualized**.
  - `regular_time_series`: mark-to-market return over verified uniform UTC intervals `period_seconds` (`(equity_t - equity_{t-1}) / equity_{t-1}`). Missing intervals are **never** forward-filled with `0`; `missing_interval_count` is reported explicitly and annualization is disabled if any interval is missing.
  - `irregular_event_series`: event-timestamped `BacktestResult.equity_curve`. **Annualized Sharpe and Sortino are strictly `status="unavailable"` (`None`)**.
- **Units & periodicity for `rf` and `mar`:**
  - `risk_free_rate_per_period` (`rf`, default `Decimal("0")`) and `mar_per_period` (`mar`, default `Decimal("0")`) are expressed in the **exact same per-period fractional unit** as the return series (e.g., `0.0001` for 1 bps per day on a daily series, not an unscaled annual rate).
  - Callers supplying an annual rate must explicitly convert it using the declared `annualization_factor` prior to evaluation.
- **Sample-size threshold vs. mathematical undefinedness:**
  - **Mathematically undefined** (`n < 2`, `std_dev == 0`, zero downside observations, `downside_deviation == 0`, `gross_losses == 0`, `initial_equity <= 0`) → `value=None`, `status="unavailable"`.
  - **Mathematically valid but small sample** (`2 <= n < min_ratio_observations`, default `30`) → **preserve the exact `Decimal` value** and mark `status="insufficient_sample"` with an explicit warning.
  - Default thresholds (`min_sample_trades = 30`, `min_ratio_observations = 30`) are configurable **exploratory heuristics**, **NOT** guarantees of statistical significance.

---

## 5. Walk-Forward Degradation Semantics (Correction 5)

Directly grounded in `app/validation/validator.py:73`:

- **Exact per-window degradation formula:**
  $$\text{degradation\_pp}_w = R^{\text{IS}}_w - R^{\text{OOS}}_w$$
  where $R^{\text{IS}}_w$ is `window.in_sample_metrics.net_return_percent` and $R^{\text{OOS}}_w$ is `window.out_of_sample_metrics.net_return_percent`.
  - **Units:** Percentage points (`pp`), not a relative ratio.
  - **Zero / negative in-sample return:** Because the formula is a difference (no $R^{\text{IS}}_w$ denominator), zero or negative IS returns do **not** cause division-by-zero or sign-inversion artifacts. A relative ratio (`(IS - OOS) / |IS|`) is **not** computed unless explicitly requested as a separate diagnostic (and returns `None` when $R^{\text{IS}}_w == 0$).
  - **Invalid IS return (`None` or non-finite):** `degradation_pp_w = None`, `status="unavailable"`; excluded from aggregate dispersion stats and counted in `unavailable_window_count`.
- **Differing window durations:**
  - Train and test windows commonly have different durations (e.g., 4h train vs. 2h test). Unannualized `net_return_percent` over unequal durations is **not directly rate-comparable**.
  - Every `WindowEvaluation` summary explicitly reports `train_duration_seconds`, `test_duration_seconds`, and `duration_mismatch_warning = (train_duration != test_duration)`.
  - For anchored walk-forward mode (where train duration grows each window), cross-window IS-vs-OOS comparisons are explicitly flagged `"ANCHORED_DURATION_GROWTH"`.
- **Aggregation weighting:**
  - Primary summary statistics (`mean_oos_return_percent`, `median_oos_return_percent`, `mean_degradation_pp`, `median_degradation_pp`, `iqr_degradation_pp`, `pct_profitable_oos_windows`) are **equally weighted across valid windows** (explicitly labeled `weighting="equal_window"`).
  - Capital- or execution-weighted aggregates are **separate optional fields** (never silently blended with equal-window means).
- **Missing or insufficient windows:**
  - Windows with `status="unavailable"` metrics are excluded from mean/median/IQR denominators and explicitly counted in `excluded_window_count`.
  - Windows with `sufficient_sample=False` remain visible in per-window results, are flagged `insufficient_sample`, and force `report.sufficient_sample=False` with an explicit warning when total valid OOS windows `< 3` or aggregate OOS trades `< min_sample_trades`.
- **Zero OOS leakage invariant:**
  - Verifies `report.test_period_isolated is True` and `(w.test.start_utc - w.train.end_utc).total_seconds() >= w.purge_gap_seconds` for every window; rejects violations with `AnalyticsDataError("DATA_LEAKAGE_DETECTED")`.
  - Research analytics never selects, ranks, or adjusts strategy parameters using out-of-sample metrics.

---

## 6. Report Determinism and Canonical Digest (Correction 4)

Full `ResearchReport` objects contain legitimate nondeterministic operational metadata, so this architecture **does not claim bit-for-bit identical full report files across runs**.

Instead, every `ResearchReport` is split cleanly into two top-level sections:

1. **`payload: CanonicalResearchPayload` (hashed by `report_sha256`):**
   - Strictly deterministic financial/research inputs and outputs needed to reproduce every metric: `replay_spec_id`, `dataset_manifest_sha256`, `financial_output_digest`, `backtest_input_summary` (canonical config digest/parameters when sourced from `BacktestResult`), `validation_input_summary` (`mode`, window boundaries, `purge_gap_seconds`, `test_period_isolated`, and parameter-grid summary when sourced from `ValidationReport`), `performance_summary`, `execution_summary`, `exposure_and_capital_summary`, `breakdowns`, `robustness_summary`, `data_availability_matrix`, and canonical `warnings` (sorted).
   - **Digest rule:** Canonical JSON (`sort_keys=True`, `separators=(",", ":")`, `allow_nan=False`), `Decimal` formatted without `-0` or exponent drift, `datetime` as UTC ISO-8601 `+00:00`, hashed with SHA-256.
   - **Reproducibility claim:** Identical `CanonicalResearchPayload` inputs produce **identical `report_sha256`**, even across different run times or host paths.
2. **`provenance: OperationalProvenance` (EXCLUDED from `report_sha256`):**
   - `generated_at_utc` (wall-clock report generation timestamp)
   - `section_retrieval_timestamps_utc` (per-query read timestamps)
   - `distinct_read_transactions` (operational SQLite read-transaction count)
   - `source_db_path` / host filesystem strings
   - `python_version`, `sqlite_version`, `pydantic_version`, `platform`, `engine_version` (preserved as audit provenance without introducing nondeterminism into financial calculations).

---

## 7. Performance, Memory, and Dependency Constraints

- All DB reads execute through `ReadOnlyDatabaseConnection` using parameterized SQL and existing Schema v1 indexes.
- Detailed per-execution / per-fill diagnostic lists are explicitly bounded by `max_detail_records` (default `10_000`) with exact aggregate counts and `*_truncated` flags.
- Sensitivity/stress comparisons operate over pre-computed `BacktestResult` summaries (no simultaneous open DB connections or full event streams).
- Zero new mandatory dependencies. Zero SQLite schema changes. Library-only API.

---

## 8. Testing Strategy

1. **Pure metrics (`tests/test_research_metrics.py`):** Hand-verified `Decimal` expectancy, win/loss/flat rates, avg win/loss, payoff ratio, profit factor, drawdown & unrecovered duration, volatility, Sharpe, Sortino, turnover. Edge cases: zero trades, all wins, zero variance, `2 <= n < 30` preserving exact value with `status="insufficient_sample"`, irregular sampling suppressing annualized ratios, missing intervals never zero-filled.
2. **Unit-of-analysis & valuation (`tests/test_research_analytics_service.py`):** Verifies `realized_pnl_adjustment` is never conflated with completed round-trip trades; native vs. unavailable quote-equivalent inventory exposure; fee-conversion marks never reused for inventory valuation; `peak_capital_requirement` returning `status="unavailable"` when `open_exposure` is unpopulated; slippage returning `status="unavailable"`; truncation flag propagation.
3. **Walk-forward & robustness (`tests/test_research_robustness.py`):** Percentage-point degradation formula, zero/negative IS return without division errors, unequal train/test duration warnings, anchored duration-growth flag, equal-window weighting, exclusion counts for unavailable windows, `DATA_LEAKAGE_DETECTED` and `INCOMPATIBLE_RESEARCH_INPUTS` rejections.
4. **Determinism & renderers (`tests/test_research_renderer.py`):** Identical `report_sha256` across different `generated_at_utc`, host paths, and `distinct_read_transactions`; JSON/Markdown exact-`Decimal` fidelity; strict read-only boundary.

---

## 9. Implementation Sequence (Locked)

1. **10.5a — Models & Pure Metrics:** `app/analytics/research_models.py`, `app/analytics/research_metrics.py`, `tests/test_research_metrics.py`.
2. **10.5b — Research Service & Robustness:** `app/analytics/research_service.py`, additive exports in `app/analytics/__init__.py`, `tests/test_research_analytics_service.py`, `tests/test_research_robustness.py`.
3. **10.5c — Deterministic Renderers & End-to-End Tests:** `app/analytics/research_renderer.py`, `tests/test_research_renderer.py`.
