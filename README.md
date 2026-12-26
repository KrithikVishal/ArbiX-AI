# ArbiX AI

Cryptocurrency arbitrage research and **paper-trading only** platform built with Python 3.12, Pydantic v2, CCXT, SQLite, Streamlit, and Pytest.

> **Research & Paper-Trading Platform (Milestones 1–10.5 Completed)** — Includes public market-data collection, triangular and cross-exchange arbitrage detection, pre-trade and portfolio risk screening, offline paper execution with exact `Decimal` portfolio accounting, durable SQLite persistence and recovery, read-only analytics and Streamlit dashboard, external AI analyst reporting, offline historical dataset import/validation, deterministic replay with checkpoint recovery, cross-exchange backtesting, walk-forward validation, and deterministic research reporting.
>
> ArbiX AI is **not** a live-trading system, does **not** claim automated profitability, and is **not** production-ready for real capital.

---

## System Capabilities

- **Public market data collection (`app/exchanges`, `app/data`):** CCXT public-only adapters (`BinanceAdapter`, `KrakenAdapter`) with rate limiting enforced, credential rejection, strict `Decimal`/UTC validation, optional spot-market discovery, and atomic JSON snapshot storage under `data/snapshots/`.
- **Triangular arbitrage detection (`app/strategies/cycle_finder.py`, `app/strategies/triangular.py`):** Graph-based single-exchange 3-leg cycle discovery, depth-aware order-book walking, explicit precision handling, residual balance valuation, and eligibility verification.
- **Cross-exchange arbitrage detection (`app/strategies/cross_exchange.py`):** Two-exchange spot arbitrage scanning across positively verified common spot pairs using isolated liquidity ledgers, independent fee accounting, and pre-funded balance validation.
- **Risk evaluation & portfolio risk screening (`app/risk`):** Fail-closed `RiskEngine` enforcing explicit `Decimal` limits (`RiskPolicy`, `RiskContext`, `RiskAssessment`) and sequential `PortfolioRiskEngine` screening with deterministic candidate ordering.
- **Paper execution & portfolio accounting (`app/trading`):** Decoupled `OrderBookMatcher`, `ExecutionFeeCalculator`, `PaperTradingEngine`, `PortfolioLedger`, and factory-controlled `PersistentPaperTradingSession` supporting exchange-isolated balances, reservations, exact `Decimal` average-cost accounting, and full ledger reconciliation.
- **SQLite persistence & recovery (`app/database`):** Built-in `sqlite3` Schema v1 (WAL mode, `synchronous = FULL`, lossless `TEXT` `Decimal` storage, `BEGIN IMMEDIATE` atomic commits, idempotent `payload_digest`, optimistic concurrency checks, restart recovery validation) plus a dedicated read-only adapter (`ReadOnlyDatabaseConnection`: `mode=ro`, `PRAGMA query_only = ON`, no write methods).
- **Analytics & research reporting (`app/analytics`):** Read-only `AnalyticsService` (execution performance, profitability, historical balance replay) and Milestone 10.5 library-only research layer (`research_models.py`, `research_metrics.py`, `research_service.py`, `research_renderer.py`) producing immutable `ResearchReport` objects with canonical `report_sha256` digests, exact-`Decimal` JSON output, and 12-section escaped Markdown reports.
- **Read-only Streamlit dashboard (`app/dashboard`):** Localhost-only multi-page UI (Portfolio Overview, Profitability, Execution Analytics) backed strictly by `ReadOnlyDatabaseConnection` and existing `AnalyticsService` reports.
- **External AI analyst interface (`app/analyst`):** Read-only data-access, strict external scan JSON loader, and exact-`Decimal` JSON/Markdown report generator (`python -m app.analyst`) for external review without embedding LLM credentials in ArbiX AI.
- **Historical dataset importer & validator (`app/historical`):** Offline importer (`python -m app.historical`), strict validation, duplicate/conflict/sequence-gap detection, collision-free partitioned gzip JSONL storage, and SHA-256 manifest verification.
- **Deterministic replay & checkpoint recovery (`app/replay`):** Bounded streaming `EventScheduler`, simulation clock, arrival-time / exchange-time ordering, L2 snapshot and incremental L2 reconstruction, isolated workspace execution, deterministic financial output digests, and DB-first / checkpoint-second `resume()`.
- **Cross-exchange backtesting (`app/backtesting`):** Offline deterministic `BacktestEngine` with mark-to-market equity curves, venue-specific fee conversion provenance records, and exact P&L identities.
- **Walk-forward validation (`app/validation`):** Chronological splitting, rolling and anchored walk-forward windows, purge-gap isolation, leakage checks, and percentage-point degradation tracking (`R_IS - R_OOS`).

### Security Guarantees

- No private wallet keys, wallets, deposits, withdrawals, or transfer functionality.
- No real order placement or live trading execution (`TRADING_MODE=paper` only).
- No exchange API credentials requested or accepted.
- `.env` files, runtime snapshots/scans, historical datasets, replay workspaces, SQLite databases/sidecars, and logs are excluded via `.gitignore`.
- Structured JSON logs automatically redact credential-like keys.

---

## Project Structure

```text
ArbiX-AI/
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── logging_config.py
│   ├── exchanges/          # base.py, factory.py (public CCXT read-only adapters)
│   ├── data/               # models.py, validator.py, collector.py, storage.py
│   ├── strategies/         # cycle_finder.py, opportunity.py, triangular.py, cross_exchange.py
│   ├── risk/               # fees.py, policy.py, models.py, engine.py, integration.py,
│   │                       # portfolio_models.py, portfolio.py
│   ├── trading/            # exceptions.py, config.py, models.py, fees.py, matcher.py,
│   │                       # engine.py, portfolio.py, session.py
│   ├── database/           # connection.py, read_only_connection.py, schema.py, migrations.py,
│   │                       # persistence_service.py, repositories/
│   ├── analytics/          # exceptions.py, metrics.py, models.py, repository.py, service.py,
│   │                       # research_models.py, research_metrics.py, research_service.py,
│   │                       # research_renderer.py
│   ├── analyst/            # exceptions.py, models.py, data_access.py, builders.py,
│   │                       # scan_loader.py, renderers.py, output_writer.py,
│   │                       # instructions.py, cli.py, __main__.py
│   ├── dashboard/          # app.py, config.py, data_access.py, error_presenter.py,
│   │                       # formatting.py, periods.py, view_models.py,
│   │                       # profitability_view_models.py, execution_view_models.py,
│   │                       # components/, pages/
│   ├── historical/         # exceptions.py, models.py, validation.py, store.py,
│   │                       # importer.py, cli.py, __main__.py
│   ├── replay/             # exceptions.py, config.py, clock.py, source.py, scheduler.py,
│   │                       # isolation.py, market_state.py, sync.py, adapter.py,
│   │                       # digest.py, checkpoint.py, engine.py
│   ├── backtesting/        # models.py, metrics.py, engine.py
│   └── validation/         # models.py, splitter.py, validator.py
├── scripts/
│   └── benchmark_replay.py
├── docs/
│   ├── milestone-10.2-replay-architecture.md
│   └── milestone-10.5-research-analytics-architecture.md
├── tests/                  # Offline unit, integration, reliability, and stress tests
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

## Requirements & Installation

- **Supported Python version:** Python `3.12` (tested on `3.12.16`).
- **Declared dependencies (`requirements.txt`):**
  - Core validation & config: `pydantic>=2.6.0,<3.0.0`, `pydantic-settings>=2.2.0,<3.0.0`, `python-dotenv>=1.0.0,<2.0.0`
  - Public exchange market data (network/optional at runtime for offline scans): `ccxt>=4.2.0,<5.0.0`
  - Read-only dashboard UI: `streamlit>=1.32.0,<2.0.0`
  - Testing: `pytest>=8.0.0,<10.0.0`
- **No external DB server or ML/scientific packages required:** SQLite uses Python's built-in `sqlite3`; research analytics uses exact standard-library `Decimal`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env
```

*(Note: A fresh clean-environment install from PyPI was not executed as part of the Milestone 10.6 documentation check.)*

---

## Entry Points: CLI vs. Python API

| Workflow | Interface | Command / Class |
|---|---|---|
| Config check, market collection, arbitrage & risk scans | Main CLI | `python run.py` |
| Offline historical dataset import, validation, inspection | Historical CLI | `python -m app.historical` |
| Read-only external AI analyst reports | Analyst CLI | `python -m app.analyst` |
| Read-only portfolio/profitability/execution UI | Streamlit Dashboard | `streamlit run app/dashboard/app.py --server.address 127.0.0.1` |
| Deterministic replay & checkpoint recovery | **Python API only** (no CLI) | `app.replay.engine.ReplayEngine` |
| Cross-exchange backtesting | **Python API only** (no CLI) | `app.backtesting.engine.BacktestEngine` |
| Walk-forward validation | **Python API only** (no CLI) | `app.validation.validator.WalkForwardValidator` |
| Research metrics, reports & JSON/Markdown renderers | **Python API only** (no CLI) | `ResearchAnalyticsService`, `ResearchRenderer` |

### 1. Main CLI (`python run.py`)

```bash
# Verify configuration (paper trading only)
python run.py

# Collect public market data (default universe: BTC/USDT, ETH/USDT)
python run.py --collect

# Collect triangular market universe with spot-market discovery
python run.py --collect --triangular-universe --discover-markets

# Collect custom symbols
python run.py --collect --exchanges binance --symbols BTC/USDT ETH/BTC ETH/USDT

# Scan latest stored snapshot for triangular arbitrage
python run.py --scan-triangular --start-asset USDT --investment 1000 --exchange-fee binance=0.001

# Scan latest stored snapshot for cross-exchange spot arbitrage
python run.py --scan-cross-exchange --investment 9000 --exchange-fee binance=0.001 --exchange-fee kraken=0.002 --min-net-profit 0

# Cross-exchange scan with separate pre-trade RiskEngine evaluation
python run.py --scan-cross-exchange --investment 9000 \
  --exchange-fee binance=0.001 --exchange-fee kraken=0.002 \
  --enable-risk-check --risk-currency USDT \
  --max-trade-notional 10000 --max-daily-loss 100 --max-open-exposure 15000 \
  --risk-min-net-profit 1 --risk-min-net-return-percent 0.30 \
  --daily-pnl 0 --open-exposure 0

# Cross-exchange scan with sequential PortfolioRiskEngine screening
python run.py --scan-cross-exchange --investment 9000 \
  --exchange-fee binance=0.001 --exchange-fee kraken=0.002 \
  --enable-portfolio-risk --candidate-ordering net-profit-desc \
  --risk-currency USDT --max-trade-notional 10000 --max-daily-loss 100 \
  --max-open-exposure 15000 --risk-min-net-profit 1 --risk-min-net-return-percent 0.30 \
  --daily-pnl 0 --open-exposure 0
```

Reports from `run.py` scans are written atomically under `data/scans/`. Pass `--snapshot path/to/snapshot.json` to run offline against a specific snapshot.

### 2. Historical Dataset CLI (`python -m app.historical`)

Subcommands verified from `python -m app.historical --help`:

```bash
python -m app.historical import --help     # Import and validate local JSON/JSONL dataset files
python -m app.historical validate --help   # Verify manifest and partition SHA-256 checksums
python -m app.historical inspect --help    # Print validated dataset manifest as JSON
```

### 3. External Analyst CLI (`python -m app.analyst`)

Subcommands verified from `python -m app.analyst --help`:

```bash
python -m app.analyst list-portfolios --help   # List persisted portfolio IDs (read-only)
python -m app.analyst report --help            # Generate exact-Decimal JSON or Markdown report
```

### 4. Read-Only Dashboard (Streamlit)

```bash
streamlit run app/dashboard/app.py --server.address 127.0.0.1
```

Opens strictly read-only against the SQLite database using `ReadOnlyDatabaseConnection` (`mode=ro`, `PRAGMA query_only = ON`, no schema creation, no write paths).

### 5. Replay, Backtesting, Validation & Research Python APIs

These workflows are **library-only** (no CLI exists):

```python
from app.replay.engine import ReplayEngine
from app.backtesting.engine import BacktestEngine
from app.validation.validator import WalkForwardValidator
from app.analytics import ResearchAnalyticsService, ResearchRenderer

# Deterministic replay & checkpoint resume
engine = ReplayEngine(
    replay_config=replay_config,
    paper_config=paper_config,
    risk_engine=risk_engine,
    dataset_root="data/historical",
    replay_root="data/replays",
    initial_balances={"binance": {"USDT": "5000"}, "kraken": {"USDT": "5000"}},
)
run_result = engine.run(run_id="run-001", candidate_generator=candidate_generator)
resumed = engine.resume(
    run_id="run-001",
    checkpoint_path=run_result.checkpoint_path,
    candidate_generator=candidate_generator,
)

# Cross-exchange backtest
bt_engine = BacktestEngine(
    dataset_root="data/historical",
    replay_root="data/replays",
    fee_schedule=fee_schedule,
)
bt_result = bt_engine.run(backtest_config, run_id="bt-001")

# Walk-forward validation
validator = WalkForwardValidator(min_total_oos_trades=30)
val_report = validator.validate(
    start_utc=start_utc,
    end_utc=end_utc,
    config=walk_forward_config,
    param_grid=param_grid,
    evaluate_fn=evaluate_fn,
)

# Deterministic research report & rendering
research_report = ResearchAnalyticsService().build_report(
    backtest_result=bt_result,
    validation_report=val_report,
)
json_text = ResearchRenderer().render_json(research_report)
md_text = ResearchRenderer().render_markdown(research_report)
```

---

## Testing

```bash
# Default offline test suite (mocked exchanges, isolated SQLite)
pytest -q

# Optional live public integration test (requires internet)
ARBIX_RUN_INTEGRATION_TESTS=1 pytest -m integration -v
```

---

## Known Limitations

- **No live trading:** Real order placement, exchange authentication, and live execution are strictly out of scope and rejected.
- **No wallets or transfers:** Deposits, withdrawals, custody, and cross-exchange fund transfers are not implemented; cross-exchange execution assumes pre-funded inventory on each venue.
- **Replay fidelity:** Historical replay supports L2 order-book snapshot and incremental L2 delta fidelity only.
- **Backtesting strategy scope:** `BacktestEngine` currently supports `cross_exchange` strategy only.
- **Peak capital requirement:** `peak_capital_requirement` and `capital_utilization` require an explicitly supplied time-resolved exposure series; they are reported as `unavailable` when absent.
- **Slippage analytics:** Execution slippage requires persisted decision-time reference prices and is reported as `unavailable` without them.
- **Completed-trade metrics:** Win rate, loss rate, payoff ratio, profit factor, and expectancy require explicitly supplied, validated round-trip `TradeOutcome` attribution; fill-level `realized_pnl_adjustment` entries are never substituted.
- **Unavailable metric integrity:** Research reports preserve missing/undefined metrics explicitly as `unavailable` (`value=None`) with reasons rather than treating them as zero.
- **External verification required:** Historical dataset quality and exchange connectivity (including regional availability) must be independently verified.
- **No profitability claims:** Synthetic datasets and historical paper simulations validate correctness and accounting invariants only — they do not guarantee real-world arbitrage profitability.

---

## Architecture Documents

- [Milestone 10.2 — Deterministic Replay Architecture](docs/milestone-10.2-replay-architecture.md)
- [Milestone 10.5 — Research Analytics Architecture](docs/milestone-10.5-research-analytics-architecture.md)
