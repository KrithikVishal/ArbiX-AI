# ArbiX AI

Cryptocurrency arbitrage research and **paper-trading only** platform built with Python, Pydantic, CCXT, SQLite, Streamlit, and Pytest.

> **Milestones 1–4.0 Complete** — Foundation, public market-data collector, triangular arbitrage detection engine (with liquidity ledger, symbol validation, depth-aware and fee-aware residual valuation), and two-exchange spot cross-exchange arbitrage detection engine. Live trading, wallets, transfers, paper execution engine, dashboard UI, AI analyst, and historical replay remain deferred to later milestones.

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
python run.py --scan-triangular --start-asset USDT --investment 1000 --fee-rate 0.001
```

### Scan latest stored snapshot for cross-exchange spot arbitrage
```powershell
python run.py --scan-cross-exchange --investment 9000 --fee-rate 0.001 --min-net-profit 0
```
Reports are saved atomically under `data/scans/cross_exchange_*.json`. Works fully offline with stored or synthetic snapshots (`--snapshot path\to\snapshot.json`).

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

## Cross-Exchange Arbitrage (Milestone 4.0)

- **Module:** `app/strategies/cross_exchange.py` (independent of the triangular strategy).
- **Model:** `CrossExchangeOpportunity` in `app/strategies/opportunity.py`.
- **Both directions evaluated:** For every common spot `BASE/QUOTE` symbol across distinct pairs of exchanges, evaluates both `Buy A / Sell B` and `Buy B / Sell A` using independent `_LiquidityLedger` instances (never mutating input snapshots and never sharing state across directions or opportunities).
- **Fee methodology:** Independent per-exchange taker fees from `FeeSchedule` applied via `apply_output_fee()`:
  - Buy leg deducts the buy exchange's taker fee from the **base** output (`net_base_quantity`).
  - Sell leg sells only `net_base_quantity` and deducts the sell exchange's taker fee from the **quote** output (`net_quote_proceeds`).
  - Zero-fee reference profit (`gross_profit`) and `total_fees_quote` use separate independent ledgers.
- **Pre-funded inventory assumption:** Transfers between exchanges are **not** instantaneous due to withdrawal processing, blockchain confirmations, and network fees. This milestone assumes pre-funded inventory on both exchanges (quote currency on `buy_exchange`, base currency on `sell_exchange`) and explicitly reports `required_quote_balance` and `required_base_balance`. Without supplied balance metadata, `capital_availability_status` is `"unverified"` and `execution_eligibility` is never `"eligible"`.
- **Ranking:** Ranked by execution eligibility, mathematical profitability, and **net return percentage** (never by gross price spread).

---

## Known Limitations

- Automatic fetching of exchange market constraints (`min_amount`, `min_cost`, `amount_precision`, `price_precision`) from CCXT into snapshots is not yet implemented; without supplied metadata, profitable opportunities are explicitly reported as `unverified` (`constraints_status="unavailable"`).
- Pre-funded exchange balances are not tracked yet (paper-trading engine deferred to a later milestone); cross-exchange scans without supplied balances report `capital_availability_status="unverified"`.
- Currency conversion between different quote currencies (e.g., `BTC/USDT` vs `BTC/USD`) and 3+ exchange routes are out of scope.
- Synthetic test data validates math and rejection logic only — it does **not** prove real-world arbitrage profitability.
- Exchange connectivity from India must be verified independently for each exchange.
