# ArbiX AI

Cryptocurrency arbitrage research and **paper-trading only** platform built with Python, Pydantic, CCXT, SQLite, Streamlit, and Pytest.

> **Milestones 1–5.0 Complete** — Foundation, public market-data collector, triangular arbitrage detection engine, two-exchange spot cross-exchange arbitrage detection engine, and deterministic pre-trade risk policy/evaluator. Live trading, wallets, transfers, paper execution engine, database persistence, dashboard UI, AI analyst, and historical replay remain deferred to later milestones.

---

## Project Overview

- **Mode:** Paper trading only (`TRADING_MODE=paper`; live trading is rejected at startup)
- **Initial virtual portfolio:** ₹2,000 (`INITIAL_BALANCE_INR=2000`)
- **Primary strategy (detection only):** Single-exchange triangular arbitrage
- **Secondary strategy (planned):** Cross-exchange arbitrage
- **Storage:** Structured JSON snapshots (`data/snapshots/`); SQLite planned for later milestones (`sqlite:///data/arbix_ai.db`)
- **Dashboard (planned):** Streamlit
- **Exchange integration:** CCXT (public market data only, rate limiting enforced)
- **Testing:** Pytest (mocked exchange clients by default; optional opt-in public integration test)

### Security Guarantees

- No private wallet keys
- No withdrawal functionality
- No real order placement or trading execution
- No exchange API credentials requested or accepted
- `.env` files and collected runtime snapshots are excluded via `.gitignore`
- Structured logs automatically redact credential-like keys
- No hardcoded secrets

---

## Architecture Overview

1. **Configuration (`app/config.py`)**
   - Immutable, validated `Settings` model built with Pydantic v2.
   - Rejects any `TRADING_MODE` other than `paper`.
   - Uses `Decimal` for monetary and percentage thresholds.

2. **Market Data Models & Validation (`app/data/models.py`, `app/data/validator.py`)**
   - `MarketTicker`, `OrderBookLevel`, `OrderBookSnapshot`, `ExchangeStatus` using `Decimal` and UTC timestamps.
   - `MarketDataValidator` rejects missing bid/ask, invalid prices, stale/future data, empty/crossed/unsorted/duplicate books, and conflicting ticker batches.

3. **Exchange Layer (`app/exchanges/`)**
   - `ExchangeAdapter` abstract base class for public read-only market data.
   - `CCXTPublicExchangeAdapter` enforces `enableRateLimit=True`, rejects credential options, guards against malformed non-dict responses, classifies errors into typed subclasses (`ExchangeTimeoutError`, `ExchangeRateLimitError`, `ExchangeUnavailableError`, `UnsupportedSymbolError`), and exposes `get_supported_symbols()` for cached/optional spot-market filtering.
   - Prepared adapters: `BinanceAdapter`, `KrakenAdapter`. **India connectivity must be verified independently.**

4. **Market Data Collector & Storage (`app/data/collector.py`, `app/data/storage.py`)**
   - Synchronous collector with `DEFAULT_SYMBOLS` (`BTC/USDT`, `ETH/USDT`) and `DEFAULT_TRIANGULAR_SYMBOLS` (`BTC/USDT`, `ETH/USDT`, `ETH/BTC`, `BNB/USDT`, `BNB/BTC`).
   - Supports per-exchange market filtering (`filter_by_exchange_markets` / `--discover-markets`) to skip unsupported trading pairs without redundant API requests.
   - Atomic JSON snapshot storage under `data/snapshots/` preserving exact `Decimal` strings and UTC timestamps.

5. **Risk & Fees (`app/risk/fees.py`)**
   - Configurable per-exchange taker-fee registry (`FeeSchedule`). Never assumes trading is free and never hardcodes universal exchange fees.
   - Deducts taker fee from the output asset of each leg using `Decimal` arithmetic (`fee_amount = gross_output * fee_rate`, `net_output = gross_output - fee_amount`).

6. **Triangular Arbitrage Engine (`app/strategies/`)**
   - `cycle_finder.py`: Graph-based single-exchange 3-leg cycle discovery without hardcoded assets or duplicate cycles.
   - `opportunity.py`: Typed models including `MarketConstraints`, `ResidualBalance`, `ConversionLegResult`, and `TriangularOpportunity`.
   - `triangular.py`: Deterministic, depth-aware execution engine:
     - `sell_base` (`BASE → QUOTE`): walks **bids descending**.
     - `buy_base` (`QUOTE → BASE`): walks **asks ascending**.
     - Explicit precision modes: `decimal_places` (non-negative integer) and `tick_size` (positive `Decimal`); rejects ambiguous/unsupported modes.
     - **Depth-aware residual balance valuation**: tracks requested vs executed input/notional amounts. On buy-side precision rounding, re-walks asks for the exact rounded base quantity so leftover quote is retained as residual balance instead of discarded. Intermediate residuals are valued strictly using validated, same-exchange, full-depth order books (direct `ASSET/START` bids descending, or inverse `START/ASSET` asks ascending) with `residual_valuation_status` (`complete`, `partial`, or `unavailable`). Incomplete valuations clear `total_portfolio_value` and block profitability/eligibility.
     - **Execution verification statuses**:
       - `is_mathematically_profitable`: requires `residual_valuation_status == "complete"` and net return after fees and order-book depth meeting `min_profit_percent`.
       - `constraints_status`: `passed` (all 3 legs have complete `min_amount`, `min_cost`, and `amount_precision` metadata and pass), `failed` (violation or invalid precision), or `unavailable` (any required metadata missing).
       - `execution_eligibility`: `eligible` (mathematically profitable + constraints `passed`), `unverified` (mathematically profitable + constraints `unavailable`), or `rejected`.

7. **Structured Logging (`app/logging_config.py`)**
   - Single-line JSON logs with UTC timestamps and automatic redaction of secret/credential keys.

---

## Project Structure

```text
ArbiX-AI/
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── logging_config.py
│   ├── exchanges/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   └── factory.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── collector.py
│   │   ├── models.py
│   │   ├── storage.py
│   │   └── validator.py
│   ├── risk/
│   │   ├── __init__.py
│   │   └── fees.py
│   └── strategies/
│       ├── __init__.py
│       ├── cycle_finder.py
│       ├── opportunity.py
│       └── triangular.py
├── tests/
│   ├── test_config.py
│   ├── test_collector.py
│   ├── test_cycle_finder.py
│   ├── test_fee_calculations.py
│   ├── test_integration_public.py
│   ├── test_market_models.py
│   ├── test_milestone3_1.py
│   ├── test_milestone3_2.py
│   ├── test_triangular.py
│   └── test_validator.py
├── data/.gitkeep
├── logs/.gitkeep
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
├── README.md
└── run.py
```

---

## Windows Installation (PowerShell — Python 3.12.16)

```powershell
cd ArbiX-AI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

---

## CLI Commands

### Verify configuration
```powershell
python run.py
```

### Collect public market data (default universe: BTC/USDT, ETH/USDT)
```powershell
python run.py --collect
```

### Collect triangular market universe with per-exchange market discovery
```powershell
python run.py --collect --triangular-universe --discover-markets
```

### Collect custom symbols
```powershell
python run.py --collect --exchanges binance --symbols BTC/USDT ETH/BTC ETH/USDT
```

### Scan latest stored snapshot for triangular arbitrage opportunities
```powershell
python run.py --scan-triangular --start-asset USDT --investment 1000 --exchange-fee binance=0.001
```

### Scan latest stored snapshot for cross-exchange spot arbitrage
```powershell
python run.py --scan-cross-exchange --investment 9000 --exchange-fee binance=0.001 --exchange-fee kraken=0.002 --min-net-profit 0
```
`--fee-rate` is an explicit fallback only when an exchange has no `--exchange-fee` entry (omitting both rejects unconfigured exchanges with `MISSING_FEE_CONFIG`). Reports are saved atomically under `data/scans/cross_exchange_*.json`. Works fully offline with stored or synthetic snapshots (`--snapshot path\to\snapshot.json`).

### Run offline unit tests (default)
```powershell
pytest -v
```

### Run optional public integration test (requires internet)
```powershell
$env:ARBIX_RUN_INTEGRATION_TESTS="1"
pytest -m integration -v
```

---

## Cross-Exchange Arbitrage (Milestones 4.0–4.1)

- **Module:** `app/strategies/cross_exchange.py` (independent of the triangular strategy).
- **Model:** `CrossExchangeOpportunity` in `app/strategies/opportunity.py`.
- **Positive spot verification:** Multi-exchange collection enforces positive spot-market verification via `adapter.get_supported_symbols(load_if_needed=True)` and stores `verified_spot_markets` in `CollectionSnapshot`. Old snapshots without `verified_spot_markets` (or pairs missing positive spot verification on either exchange) are explicitly rejected.
- **Duplicate book rejection:** Duplicate normalized `(exchange, symbol)` books (including casing collisions) are rejected explicitly with `DUPLICATE_ORDER_BOOK` rather than overwritten.
- **Both directions evaluated:** For every positively verified common spot `BASE/QUOTE` symbol across distinct pairs of exchanges, evaluates both `Buy A / Sell B` and `Buy B / Sell A` using independent `_LiquidityLedger` instances (never mutating input snapshots and never sharing state across directions or opportunities).
- **Fee methodology vs. execution delta:**
  - `buy_fee` is deducted in `base_currency`; `buy_fee_quote_equivalent = buy_fee * buy_avg_price`.
  - `sell_fee` is deducted in `quote_currency`.
  - `total_fees_quote = buy_fee_quote_equivalent + sell_fee` (actual fees only).
  - `gross_to_net_execution_delta_quote = gross_profit - net_profit` (measured against the independent zero-fee reference simulation; includes both fees and depth/quantity differences).
- **Pre-funded inventory & capital validation:** Assumes pre-funded inventory on both exchanges (quote on `buy_exchange`, base on `sell_exchange`). Transfers are **not** assumed instantaneous. Missing balances report `"unverified"`; malformed, negative, `NaN`, or `Infinity` balances report `"unverified"` with `INVALID_CAPITAL_BALANCE` and never crash or approve eligibility.
- **Ranking:** Ranked by execution eligibility, mathematical profitability, and **net return percentage** (never by gross price spread).

---

## Risk Policy & Pre-Trade Evaluator (Milestones 5.0–5.1)

- **Modules:** `app/risk/policy.py` (`RiskPolicy`), `app/risk/models.py` (`RiskContext`, `RiskAssessment`), `app/risk/engine.py` (`RiskEngine`), `app/risk/integration.py` (`EvaluatedOpportunity`, `evaluate_opportunity`, `evaluate_opportunities`).
- **Separate approval gate (NOT trade execution):** Risk evaluation wraps each scanned `TriangularOpportunity` or `CrossExchangeOpportunity` alongside a separate `RiskAssessment` without modifying the original opportunity, recalculating profitability, altering `execution_eligibility`, or placing any orders. Failures fail closed (`approved=False`, `risk_status="rejected"`).
- **Explicit Decimal limits (no permissive defaults):** `currency`, `max_trade_notional`, `max_daily_loss`, `max_open_exposure`, `min_net_profit`, and `min_net_return_percent`. Negative, `NaN`, `Infinity`, and out-of-range percentage inputs are rejected.
- **Boundary rules:**
  - `notional <= max_trade_notional` (inclusive upper bound)
  - `open_exposure + notional <= max_open_exposure` (inclusive upper bound)
  - `daily_pnl <= -max_daily_loss` (hard stop; rejects at or beyond limit)
  - `net_profit >= min_net_profit` (inclusive lower bound)
  - `net_return_percent >= min_net_return_percent` (inclusive lower bound)
- **Strict rejection:** Collects all simultaneous violations, never treats missing values as zero, independently requires `constraints_status == "passed"`, `data_freshness_status == "fresh"` (cross-exchange), `residual_valuation_status == "complete"` (triangular), `capital_availability_status == "available"` (cross-exchange), `is_mathematically_profitable == True`, and `execution_eligibility == "eligible"`.
- **Risk-enabled CLI example** (all policy and context flags are required when enabled; existing scans remain unchanged when omitted):
  ```powershell
  python run.py --scan-cross-exchange --investment 9000 `
    --exchange-fee binance=0.001 --exchange-fee kraken=0.002 `
    --enable-risk-check --risk-currency USDT `
    --max-trade-notional 10000 --max-daily-loss 100 --max-open-exposure 15000 `
    --risk-min-net-profit 1 --risk-min-net-return-percent 0.30 `
    --daily-pnl 0 --open-exposure 0
  ```
  When enabled, JSON reports written to `data/scans/` contain `{"opportunity": ..., "risk_assessment": ...}` entries for every evaluated opportunity (including rejected ones).
- **Portfolio-level risk screening (Milestone 5.2 — `app/risk/portfolio_models.py`, `app/risk/portfolio.py`):**
  - Screens a collection of opportunities sequentially using `PortfolioRiskEngine`, tracking simulated aggregate exposure and hypothetical `projected_daily_pnl` while keeping individual `RiskAssessment` decisions separate and immutable.
  - **Realized vs. projected P&L:** `initial_daily_pnl` and `current_daily_pnl` represent realized/externally supplied P&L and are never altered by hypothetical approvals. `projected_daily_pnl` is strictly hypothetical and never masks an existing daily loss-limit breach. Exposure is simulated screening exposure, NOT reserved capital.
  - **Candidate ordering (`--candidate-ordering`):** Supports `input` (default), `net-profit-desc`, and `net-return-desc` (ties broken deterministically by original input index). Because aggregate capacity is finite, different orderings can produce different approved sets.
  - **Portfolio CLI example** (all risk policy and context flags are required; never enabled automatically):
    ```powershell
    python run.py --scan-cross-exchange --investment 9000 `
      --exchange-fee binance=0.001 --exchange-fee kraken=0.002 `
      --enable-portfolio-risk --candidate-ordering net-profit-desc `
      --risk-currency USDT --max-trade-notional 10000 --max-daily-loss 100 `
      --max-open-exposure 15000 --risk-min-net-profit 1 --risk-min-net-return-percent 0.30 `
      --daily-pnl 0 --open-exposure 0
    ```

---

## Paper Trading Architecture & Simulated Execution (Milestones 6.0–6.1)

- **Modules:** `app/trading/exceptions.py`, `app/trading/config.py` (`PaperTradingConfig`), `app/trading/models.py` (`PaperOrder`, `PaperFill`, `PaperExecution`, `ExecutionSummary`), `app/trading/fees.py` (`ExecutionFeeCalculator`), `app/trading/matcher.py` (`LiquidityLedger`, `OrderBookMatcher`, `OrderMatchResult`), `app/trading/engine.py` (`PaperExecutionRequest`, `PaperTradingEngine`).
- **Separation of concerns:** Opportunity detection (`app/strategies/`), pre-trade risk approval (`app/risk/`), and offline paper execution (`app/trading/`) are strictly decoupled. `PaperTradingEngine` requires both `PaperTradingConfig(enabled=True, starting_balance=...)` and an approved risk or portfolio screening decision before it can be initialized or execute orders.
- **Offline-only scope:** Uses finite `Decimal` arithmetic, timezone-aware UTC timestamps, and deeply immutable Pydantic v2 records (`MappingProxyType` for summary currency maps). No exchange credentials, API keys, wallets, deposits, withdrawals, transfers, or live order-placement calls are permitted.
- **Matching algorithm (`LiquidityLedger` + `OrderBookMatcher`):**
  - Validates order-book snapshots via `MarketDataValidator` (rejects stale, crossed, duplicate, empty, or mismatched-identity books).
  - Clones validated levels into an isolated in-memory `LiquidityLedger` per `execute()` run so input snapshots are never mutated and separate simulations never share liquidity. Multiple orders on the same `(exchange, symbol)` within one simulation share the same ledger.
  - Buy market orders consume asks lowest-to-highest; sell market orders consume bids highest-to-lowest. All validations (partial-fill policy, fee configuration, slippage limit) run before committing any liquidity decrement.
- **Partial-fill behavior:** Controlled by `PaperTradingConfig.allow_partial_fills`. When `True`, available liquidity fills partially (`partially_filled`) or completely (`filled`); zero liquidity rejects (`rejected`). When `False`, insufficient liquidity rejects the order without consuming any liquidity.
- **Fee conventions (`ExecutionFeeCalculator`):** Supports `fee_mode="exchange_configured"` (via `FeeSchedule`) and `fee_mode="fixed_rate"` (via explicit `fixed_fee_rate`). Never falls back to zero fees when missing or invalid. Applied exactly once per fill in the output asset (`BASE` for spot buys, `QUOTE` for spot sells).
- **Slippage convention:** Supports `slippage_mode="order_book_only"` and `slippage_mode="fixed_adverse_slippage"` (applied once adversely: buys higher, sells lower; prices must remain finite and positive). Slippage percentage is measured against top-of-book executable price (best ask for buys, best bid for sells) using volume-weighted average execution price (VWAP). Exceeding `max_execution_slippage_percent` rejects the order without consuming liquidity.
- **Scope boundary (Milestone 6.1):** `OrderBookMatcher` simulates execution only and never mutates portfolio balances.

---

## Portfolio Balance & Position Accounting (Milestone 6.2)

- **Module:** `app/trading/portfolio.py` (`PortfolioBalance`, `PortfolioLedgerEntry`, `Position`, `PortfolioState`, `PortfolioReconciliationReport`, `PortfolioSummary`, `PortfolioLedger`).
- **Exchange-specific isolation:** Initial balances are allocated explicitly per `(exchange_id, currency)` with duplicate normalized identifier detection. Funds are never silently duplicated across exchanges or assumed transferable.
- **Reservation behavior:**
  - Spot buy orders reserve `requested_quantity * estimated_price * (1 + slippage_buffer_percent / 100)` in `QUOTE` on `order.exchange_id`.
  - Spot sell orders reserve `requested_quantity` in `BASE` on `order.exchange_id`.
  - Insufficient available balance or duplicate reservation raises `ExecutionValidationError`; unused reservations are released after completion or failure.
- **Settlement formulas (exact `Decimal`):**
  - **Buy fill (`BASE/QUOTE`):** debit `QUOTE` by `filled_quantity * fill_price`, credit `BASE` by `filled_quantity`, debit `BASE` fee by `fee_amount`.
  - **Sell fill (`BASE/QUOTE`):** debit `BASE` by `filled_quantity`, credit `QUOTE` by `filled_quantity * fill_price`, debit `QUOTE` fee by `fee_amount`.
  - Multi-leg executions validate and apply changes on a working copy and commit atomically; any failure leaves prior balances, positions, and ledger entries untouched.
- **Average-cost P&L:** Positions are tracked independently per `(exchange_id, symbol)`. Realized P&L is computed in `quote_currency` when a long position is reduced or closed (`net_proceeds - closed_qty * average_entry_price`). Unrealized P&L uses fresh best-bid executable prices and rejects missing or stale valuation books (never treats missing prices as zero). Incomparable currencies are never summed into one arbitrary total.
- **Reconciliation:** `PortfolioLedger.reconcile()` replays all ledger entries from zero and verifies exact equality with current `(total, available, reserved)`, `total == available + reserved`, no negative balances, no duplicate ledger IDs, and no duplicate fill settlements.
- **Offline-only scope:** No live trading, wallets, deposits, withdrawals, transfers, dashboard, or AI integration.

---

## Durable Persistence & Recovery (Milestone 6.3)

- **Modules:** `app/database/connection.py`, `app/database/schema.py`, `app/database/migrations.py`, `app/database/repositories/` (`ExecutionRepository`, `PortfolioRepository`, `LedgerRepository`), and `app/database/persistence_service.py` (`PersistenceService`). Importing `app.database` never opens or creates a database.
- **Exact financial storage:** Uses Python's built-in `sqlite3` with `PRAGMA foreign_keys = ON`, `PRAGMA journal_mode = WAL` (file DBs), and `PRAGMA synchronous = FULL`. All financial values (`Decimal`) are stored losslessly as `TEXT` (never `REAL`/float), and all timestamps are stored as normalized UTC ISO-8601 `TEXT`.
- **Schema v1 tables:** `schema_migrations`, `portfolios`, `portfolio_initial_balances`, `portfolio_balances`, `portfolio_positions`, `portfolio_reservations`, `portfolio_settled_fills`, `executions`, `orders`, `fills`, `ledger_entries`.
- **Configuration:** Uses `Settings.DATABASE_URL` (default `sqlite:///data/arbix_ai.db`; override via `DATABASE_URL` env var). Runtime DB, `-journal`, `-wal`, and `-shm` files are excluded in `.gitignore`. Persistence is opt-in so isolated unit tests create no database.
- **Atomic prepare / validate / commit / publish:**
  1. `PersistenceService.execute_and_persist()` clones `live_ledger` into an isolated `candidate_ledger`.
  2. Simulation runs against `candidate_ledger`, and `candidate_ledger.reconcile()` must pass.
  3. Execution, orders, fills, ledger entries, settled fills, balances, positions, reservations, and metadata are written inside one `BEGIN IMMEDIATE` SQLite transaction.
  4. Only after `COMMIT` succeeds is `candidate_ledger` state published via `live_ledger.apply_internal_state()`. Any DB failure rolls back completely and leaves `live_ledger` untouched.
- **Idempotency:** Each execution stores a deterministic SHA-256 `payload_digest`. Replaying the same `(portfolio_id, execution_id)` with an identical payload returns the existing persisted execution with `replayed=True` and performs no portfolio movements. Replaying with a conflicting payload raises `IdempotencyConflictError`.
- **Restart recovery:** `PersistenceService.load_portfolio(portfolio_id)` restores metadata, initial balances, current balances, positions, active reservations, settled fill IDs, entry sequence, and full ledger history, then runs `reconcile()`. Missing portfolios or failed reconciliation raise `RecoveryError`.
- **Tests:** Run `pytest -q tests/test_database_persistence.py` (or the full offline suite). Durable SQLite persistence records simulated paper executions only and is completely separate from live exchange connectivity.

---

## Known Limitations

- Automatic fetching of exchange market constraints (`min_amount`, `min_cost`, `amount_precision`, `price_precision`) from CCXT into snapshots is not yet implemented; without supplied metadata, profitable opportunities are explicitly reported as `unverified` (`constraints_status="unavailable"`).
- Pre-funded exchange balances are not tracked yet (paper-trading engine deferred to a later milestone); cross-exchange scans without supplied balances report `capital_availability_status="unverified"`.
- Currency conversion between different quote currencies (e.g., `BTC/USDT` vs `BTC/USD`) and 3+ exchange routes are out of scope.
- Synthetic test data validates math and rejection logic only — it does **not** prove real-world arbitrage profitability.
- Exchange connectivity from India must be verified independently for each exchange.
