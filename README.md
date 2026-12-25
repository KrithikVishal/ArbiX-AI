# ArbiX AI

Cryptocurrency arbitrage research and **paper-trading only** platform built with Python, Pydantic, CCXT, SQLite, Streamlit, and Pytest.

> **Milestone 2: Public Market Data Collector** — Builds on Milestone 1's foundation with a resilient public market-data collector, typed exchange error classification, structured JSON logging with secret redaction, and atomic JSON snapshot storage. Arbitrage strategies, paper-trade execution, dashboard UI, and AI analyst features remain deferred to later milestones.

---

## Project Overview

- **Mode:** Paper trading only (`TRADING_MODE=paper`; live trading is rejected at startup)
- **Initial virtual portfolio:** ₹2,000 (`INITIAL_BALANCE_INR=2000`)
- **Primary strategy (planned):** Triangular arbitrage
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
- Structured logs automatically redact credential-like keys (`apiKey`, `secret`, `password`, `token`, etc.)
- No hardcoded secrets

---

## Architecture Overview

1. **Configuration (`app/config.py`)**
   - Immutable, validated `Settings` model built with Pydantic v2.
   - Loads from defaults, `.env` file, and environment variables.
   - Rejects any `TRADING_MODE` other than `paper`.
   - Uses `Decimal` for monetary and percentage thresholds.

2. **Market Data Models (`app/data/models.py`)**
   - `MarketTicker`: Exchange, symbol, bid, ask, last, volume, UTC timestamp.
   - `OrderBookLevel`: Validated `(price, quantity)` level.
   - `OrderBookSnapshot`: Exchange, symbol, bids, asks, UTC timestamp.
   - `ExchangeStatus`: Connectivity, rate-limit status, latency, message, check timestamp.
   - Rejects negative/zero/non-finite prices, crossed books, and naive/invalid timestamps.

3. **Data Validator (`app/data/validator.py`)**
   - `MarketDataValidator` returns structured `ValidationResult` objects (or raises `MarketDataValidationError` via `assert_valid_*`).
   - Detects missing bid/ask, invalid prices, stale data, future timestamps, empty order books, duplicate levels, unsorted order books, and duplicate/conflicting ticker batches.

4. **Exchange Layer (`app/exchanges/`)**
   - `ExchangeAdapter` abstract base class for public read-only market data.
   - `CCXTPublicExchangeAdapter` enforces `enableRateLimit=True`, rejects credential options, guards against malformed non-dict responses, and classifies network/timeout/rate-limit/downtime/unsupported-symbol failures into typed subclasses of `ExchangeConnectionError`.
   - Prepared adapters: `BinanceAdapter`, `KrakenAdapter`.
   - **Important:** Neither Binance nor Kraken is assumed to be accessible from India; verify connectivity independently before using live feeds.
   - `ExchangeFactory` / `create_exchange()` initializes adapters and supports mock client injection for unit testing.

5. **Market Data Collector (`app/data/collector.py`)**
   - Fetches `BTC/USDT` and `ETH/USDT` tickers and order books from configured exchanges.
   - Uses **synchronous** collection over the existing `ExchangeAdapter` interface with CCXT rate limiting enabled — keeping execution deterministic, Python 3.11 compatible, and isolated per exchange/symbol without adding a parallel async CCXT dependency stack.
   - Validates every ticker and order book with `MarketDataValidator`.
   - Never returns invalid, stale, empty, malformed, or failed responses as valid data; records them explicitly in `CollectionSnapshot.errors`.

6. **Snapshot Storage (`app/data/storage.py`)**
   - Persists validated `CollectionSnapshot` objects atomically to JSON under `data/snapshots/` with UTC timestamps, exchange identifiers, and exact `Decimal` strings.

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
│   └── data/
│       ├── __init__.py
│       ├── collector.py
│       ├── models.py
│       ├── storage.py
│       └── validator.py
├── tests/
│   ├── test_config.py
│   ├── test_collector.py
│   ├── test_integration_public.py
│   ├── test_market_models.py
│   └── test_validator.py
├── data/
│   └── .gitkeep
├── logs/
│   └── .gitkeep
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
├── README.md
└── run.py
```

---

## Windows Installation (PowerShell)

1. **Install Python 3.11** from [python.org](https://www.python.org/downloads/windows/) (check *"Add python.exe to PATH"*).
2. **Open the project folder** in Antigravity or PowerShell:
   ```powershell
   cd ArbiX-AI
   ```
3. **Create a virtual environment:**
   ```powershell
   py -3.11 -m venv .venv
   ```
4. **Activate the virtual environment:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   *(If execution policy blocks activation, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once.)*
5. **Install dependencies:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
6. **Create local environment file:**
   ```powershell
   Copy-Item .env.example .env
   ```

---

## Running & Testing

### Check configuration
```powershell
python run.py
```

### Run the public market-data collector
Collects BTC/USDT and ETH/USDT tickers and order books from configured exchanges (public endpoints only), validates them, logs structured JSON events to `logs/arbix_ai.log`, and saves a snapshot under `data/snapshots/`:

```powershell
python run.py --collect
```

Optional flags:
```powershell
python run.py --collect --exchanges binance kraken --symbols BTC/USDT ETH/USDT --order-book-limit 20 --snapshot-dir data/snapshots
```

### Run unit tests (offline, default)
Integration tests are excluded by default via `pytest.ini`:

```powershell
pytest -v
```

### Run optional public integration test (requires internet)
```powershell
$env:ARBIX_RUN_INTEGRATION_TESTS="1"
pytest -m integration -v
```
