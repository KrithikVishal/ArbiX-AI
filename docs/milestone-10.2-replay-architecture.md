# Milestone 10.2 — Deterministic Replay Engine Architecture

> **Status:** Design-only proposal awaiting independent review and explicit approval.
> **Baseline `HEAD`:** `30f9f4187f1b671facd5d028ed0c06058c327ba0`
> **Constraints:** Python 3.12 · No new mandatory dependencies · No SQLite Schema v1 changes · Paper-trading only · Offline only · No live exchange access, credentials, wallets, deposits, or withdrawals.

This document specifies the architecture for **Milestone 10.2 (Deterministic Historical Replay Engine)**. It does **not** implement the replay engine, strategy backtesting, walk-forward validation, parameter optimization, stress testing, dashboard pages, or MCP integration.

---

## 1. Current-Codebase Inspection and Reuse Analysis

All paths and interfaces below were inspected directly at commit `30f9f4187f1b671facd5d028ed0c06058c327ba0`.

| Area | Verified File(s) & Interfaces | Reuse Verdict | Verified Compatibility / Conflicts |
|---|---|---|---|
| **Config** | `app/config.py` (`Settings`, `TRADING_MODE="paper"`, `DATABASE_URL="sqlite:///data/arbix_ai.db"`) | Reuse read-only | Used to discover the protected primary paper-trading DB path so replay isolation unconditionally rejects it. |
| **Historical Data** | `app/historical/models.py` (`DatasetManifest`, `PartitionManifestEntry`, `HistoricalOrderBookSnapshotEvent`, `IncrementalOrderBookDeltaEvent`, `TradeRecord`, `CandleRecord`, `AvailabilityMode`, `FidelityTier`, `validate_dataset_id`, `validate_partition_relative_path`), `app/historical/store.py` (`HistoricalDatasetStore.verify_integrity()`, `load_manifest()`, `stream_events()`, `sha256_file()`), `app/historical/validation.py` (`event_effective_timestamp()`, `event_sort_key()`, `validate_event_dict()`, `parse_strict_historical_json()`) | Reuse verbatim | Ordinary `.jsonl.gz` partitions are **sequentially readable only** (no constant-time gzip random seek). `stream_events()` revalidates symlinks and `Path.relative_to()` before opening each partition. |
| **Market Models & Validator** | `app/data/models.py` (`OrderBookSnapshot`, `OrderBookLevel`, `_normalize_utc_timestamp`), `app/data/validator.py` (`MarketDataValidator.validate_order_book(book, now=...)`) | Reuse verbatim | `HistoricalOrderBookSnapshotEvent.to_order_book_snapshot(timestamp_mode=...)` converts to `OrderBookSnapshot`. |
| **Strategies** | `app/strategies/triangular.py` (`TriangularArbitrageEngine.evaluate_cycle(cycle, order_books, initial_investment, *, constraints_by_symbol=None, now=None)`), `app/strategies/cross_exchange.py` (`CrossExchangeArbitrageEngine.evaluate_direction(*, symbol, buy_exchange, sell_exchange, buy_book, sell_book, quote_amount, buy_constraints=None, sell_constraints=None, available_balances=None, now=None)`) | Reuse verbatim via `ExecutionSynchronizer` | Both engines accept explicit `now=` for simulated time and return fresh immutable opportunity models with full fee, precision, residual-valuation, freshness, and eligibility recalculation. |
| **Risk** | `app/risk/engine.py` (`RiskEngine.evaluate(opportunity, context, now=...)`), `app/risk/integration.py` (`evaluate_opportunity(opportunity, risk_engine, context, *, now=None) -> EvaluatedOpportunity`), `app/risk/portfolio.py` (`PortfolioRiskEngine`) | Reuse verbatim | `RiskEngine.evaluate()` returns a bare `RiskAssessment` (no opportunity legs). Execution **must** use `evaluate_opportunity()`, which preserves fail-closed `RISK_EVALUATION_ERROR` rejection and returns `EvaluatedOpportunity`. `PortfolioRiskEngine` evaluates every candidate against `self._initial_context` (`app/risk/portfolio.py:180-185`); its output may be used **only to derive deterministic candidate ordering** and must **never** discard candidates or serve as final approval/rejection after portfolio state changes. |
| **Paper Trading** | `app/trading/engine.py` (`PaperTradingEngine`, `build_orders(request)`, `PaperExecutionRequest(opportunity_id, risk_decision, requested_at)`), `app/trading/matcher.py` (`OrderBookMatcher`, `LiquidityLedger(order_books, validator=..., now=...)`), `app/trading/portfolio.py` (`PortfolioLedger`), `app/trading/session.py` (`PersistentPaperTradingSession`) | Reuse via thin adapter | **Verified constraints:** (1) `PaperTradingEngine.build_orders()` (`app/trading/engine.py:242`) requires `request.risk_decision` to be an `EvaluatedOpportunity` or `PortfolioCandidateResult` containing concrete opportunity legs (a bare `RiskAssessment` or aggregate `PortfolioRiskResult` is rejected). (2) `PersistentPaperTradingSession` is guarded by private `_SESSION_FACTORY_TOKEN`; only `start_new()` and `recover()` are allowed. (3) `PersistentPaperTradingSession.execute_approved()` delegates directly to `PersistenceService.execute_and_persist()` and does **not** independently recalculate strategy profitability or substitute for the execution-time risk gate. (4) `LiquidityLedger` is created **fresh per execution** inside `PaperTradingEngine`; it does not carry consumed depth across separate executions sharing the same snapshot generation. |
| **Database** | `app/database/connection.py` (`DatabaseConnection`, `isolation_level=None`, `PRAGMA foreign_keys = ON`, `PRAGMA journal_mode = WAL`, `PRAGMA synchronous = FULL`), `app/database/persistence_service.py` (`PersistenceService.initialize()`, `save_initial_portfolio()`, `load_portfolio_snapshot()`, `execute_and_persist()`), `app/database/read_only_connection.py` (`ReadOnlyDatabaseConnection`, `mode=ro`, `PRAGMA query_only = ON`) | Reuse isolated DB only | **Verified conflict to document:** `DatabaseConnection.connect()` calls `Path(self._target).parent.mkdir(parents=True, exist_ok=True)` and opens SQLite with normal writable `sqlite3.connect(self._target)` (not `O_NOFOLLOW`). Therefore, `app/replay/isolation.py` must perform exclusive `O_CREAT | O_EXCL | O_NOFOLLOW` directory/file checks and immediate pre-open revalidation **before** passing the path to `DatabaseConnection`. SQLite Schema v1 remains unchanged. |
| **Analytics & Analyst** | `app/analytics/service.py` (`AnalyticsService`), `app/analyst/` | Reuse verbatim (post-replay read-only) | Attach via `ReadOnlyDatabaseConnection` against the isolated `replay.db` to generate reports without duplicating accounting math. |

**Existing conflicts documented (no existing files altered in 10.2 design):**
1. `app/database/__init__.py` eagerly imports write-path modules (`PersistenceService`, `DatabaseConnection`, repositories) into `sys.modules`; replay writers intentionally use `PersistenceService` only against isolated `replay.db`, while replay readers keep the `ReadOnlyDatabaseConnection` boundary.
2. `OrderBookMatcher` is the actual class name in `app/trading/matcher.py` (not `PaperExecutionMatcher`).
3. `app/data/storage.py` (`SnapshotStorage`) is for ad-hoc single snapshots only and is **not** a replay source.

---

## 2. Proposed Module and Package Structure (`app/replay/`)

```text
app/replay/
├── __init__.py          # Public exports for Milestone 10.2
├── exceptions.py        # ReplayError taxonomy (§11)
├── config.py            # ReplayConfig, ReplayLimits, ReplaySpec, RunManifest models
├── clock.py             # Deterministic SimulationClock (virtual UTC clock)
├── source.py            # Verified HistoricalDatasetSource wrapper over M10.1 store
├── scheduler.py         # Deterministic multi-session event scheduler & tie-breaker
├── market_state.py      # Snapshot + incremental L2 reconstruction state machine
├── sync.py              # Cross-exchange venue-skew gate & execution-time risk re-evaluator
├── isolation.py         # Exclusive replay workspace & TOCTOU-hardened DB isolation
├── adapter.py           # ReplayExecutionAdapter over PersistentPaperTradingSession
├── checkpoint.py        # Versioned atomic sibling JSON checkpoint & recovery protocol
├── digest.py            # Canonical financial-output digest (excludes nondeterministic metadata)
├── engine.py            # Deterministic ReplayEngine orchestration loop (start/pause/resume/stop)
├── cli.py               # Offline `python -m app.replay` CLI (optional minimal entry point)
└── __main__.py
```

**Explicit exclusions from `app/replay/`:**
- Zero imports from `app/exchanges/`, `app/dashboard/`, `streamlit`, or network libraries (enforced by AST test).
- Zero raw calls to `datetime.now()`, `datetime.utcnow()`, `time.time()`, or `uuid4()` inside replay decision/scheduling/digest paths (enforced by AST test; `run_id` generation lives strictly outside the deterministic financial core).

---

## 3. Component Responsibilities and Interface Contracts

| Component | Primary Contract | Key Invariants |
|---|---|---|
| `SimulationClock` (`clock.py`) | `now() -> datetime`, `advance_to(target_ts: datetime) -> None` | Timezone-aware UTC only. Strictly monotonic (`target_ts >= current`). Rejects naive datetimes, non-finite values, and backward jumps (`LookAheadViolationError`). Equal timestamps are valid no-ops. |
| `HistoricalDatasetSource` (`source.py`) | `open(dataset_root, dataset_id, expected_manifest_sha256=...)`, `verify_and_stream() -> Iterator[ScheduledEnvelope]` | Calls `HistoricalDatasetStore.verify_integrity()` before yielding any event. Rejects missing partitions, checksum mismatches, manifest tampering, and unsupported `fidelity_tier`. Never silently skips corrupt records. |
| `EventScheduler` (`scheduler.py`) | `push(envelope)`, `pop_ready(watermark_ts)`, `drain()`, `ambiguous_ordering_events() -> tuple[AmbiguityRecord, ...]` | Min-heap keyed by canonical sort tuple (§5). Enforces `max_reorder_buffer_events` and `max_reorder_window_ms`. Tracks and reports cross-session ties/overlaps explicitly. |
| `MarketStateReconstructor` (`market_state.py`) | `apply(event, clock_now) -> BookStateTransition`, `get_executable_book(exchange, symbol, now, max_age_s) -> OrderBookSnapshot | None`, `export_state()`, `restore_state()` | Implements explicit state machine (§6). Invalid/incomplete/stale/quarantined books return `None` (never executable). |
| `ExecutionSynchronizer` (`sync.py`) | `evaluate_intent(intent, market_state, risk_engine, risk_context, clock_now) -> SyncDecision` | Verifies per-venue timestamps, `max_venue_skew_ms`, staleness, exact `snapshot_event_hash` eligibility, and **re-evaluates risk at execution time** (§7). |
| `ReplayWorkspace` (`isolation.py`) | `create_fresh(replay_root, replay_spec_id, run_id, protected_db_paths) -> WorkspacePaths`, `open_for_resume(...)` | Exclusive `mkdir(mode=0o700, exist_ok=False)`, symlink-free walk, `O_NOFOLLOW` verification, `samefile` + resolved-path checks, and ownership marker validation (§9). |
| `ReplayExecutionAdapter` (`adapter.py`) | `start_new(...)`, `recover(...)`, `execute_if_eligible(...)`, `export_liquidity_consumption()`, `restore_liquidity_consumption()` | Uses `PersistentPaperTradingSession.start_new()` / `recover()` exclusively. Tracks remaining consumed depth per `(exchange, symbol, snapshot_event_hash)` until superseded. |
| `CheckpointManager` (`checkpoint.py`) | `save_atomic(checkpoint) -> Path`, `load_and_verify(path, expected_spec, recovered_db_state) -> ReplayCheckpoint` | Versioned JSON schema, SHA-256 checksum, atomic same-dir temp file + `fsync` + `os.replace`, crash-safe recovery (§8). |
| `compute_financial_digest()` (`digest.py`) | `(portfolio_state, ledger_entries, execution_summaries) -> str` | Canonical exact-Decimal SHA-256 excluding wall-clock runtime timestamps and diagnostic strings (§10). |
| `ReplayEngine` (`engine.py`) | `start()`, `pause()`, `resume(checkpoint_path)`, `stop()`, `step() -> ReplayStepResult` | Orchestrates deterministic loop `created -> running <-> paused -> completed | stopped | failed`. |

---

## 4. Event Lifecycle and Data-Flow Diagrams

### 4.1 Deterministic Replay Event Flow

```mermaid
flowchart TD
    DS["Validated M10.1 Dataset\n(.jsonl.gz + manifest.json + SHA-256)"] --> SRC["HistoricalDatasetSource\n(verify_integrity gate)"]
    SRC -->|"sequential stream\n(no random gzip seek)"| SCH["EventScheduler\n(bounded min-heap + tie-breaker\n+ ambiguity tracker)"]
    SCH -->|"pop next canonical event"| CLK["SimulationClock\n(advance_to effective_ts;\nstrictly monotonic UTC)"]
    CLK --> MS["MarketStateReconstructor\n(snapshot / incremental L2\nstate machine)"]
    MS -->|"VALID books only"| SYNC["ExecutionSynchronizer\n(per-venue freshness + skew\n+ snapshot identity check)"]
    SYNC -->|"per-candidate fresh\nre-evaluation\nnow=clock.now()"| RISK["evaluate_opportunity()\n(app/risk/integration.py)\n-> fresh EvaluatedOpportunity"]
    RISK -->|"approved only"| ADPT["ReplayExecutionAdapter\n(PaperExecutionRequest +\nconsumed-depth tracking\n+ PersistentPaperTradingSession)"]
    ADPT --> RDB[("Isolated replay.db\n(data/replays/<spec_id>/<run_id>/)")]
    CLK -.->|"periodic / pause"| CHK["CheckpointManager\n(atomic sibling JSON + SHA-256)"]
    RDB -.->|"post-replay read-only"| DIG["Financial Output Digest\n& AnalyticsService"]
```

### 4.2 Lifecycle State Machine (`ReplayEngine`)

```text
CREATED ──start()──> RUNNING ──pause()──> PAUSED
                        │  ▲                 │
                        │  └───resume()──────┤
                        ├──stop()──> STOPPED │
                        ├──EOF────> COMPLETED│
                        └──error──> FAILED   └──stop()──> STOPPED
```

---

## 5. Scheduler Ordering Rules and Deterministic Tie-Breaking

### 5.1 Availability Modes (No Universal `max(exchange_ts, ingestion_ts)`)

- **`arrival_time` (default when `ingestion_timestamp_utc` is present on all events):**
  - Authoritative timestamp: `ingestion_timestamp_utc`.
  - If any event lacks `ingestion_timestamp_utc`, fail explicitly with `MISSING_INGESTION_TIMESTAMP` (caller must opt into `exchange_time` explicitly).
- **`exchange_time` (explicit opt-in):**
  - Authoritative timestamp: `exchange_timestamp_utc`.
  - Events missing `exchange_timestamp_utc` fail explicitly with `MISSING_EXCHANGE_TIMESTAMP`.
  - Reports are watermarked noting that local network arrival latency is ignored.

### 5.2 Deterministic Ordering Contract & Contradiction Handling

- **Within a single `collector_session_id` (`arrival_time` mode):**
  - `capture_sequence` (and `capture_monotonic_ns` when present) is the **authoritative chronological order** across **all symbols and exchanges** captured by that session.
  - `(collector_session_id, capture_sequence)` **must** take precedence over `(exchange, symbol)` whenever comparing two events from the same recording session.
  - **Contradiction check:** If two events share the same `collector_session_id` and `e1.capture_sequence < e2.capture_sequence`, yet `e1.ingestion_timestamp_utc > e2.ingestion_timestamp_utc`, their timestamp order and sequence order **contradict** each other:
    - Reject immediately with `OrderingContradictionError` / `DatasetIntegrityError("TIMESTAMP_SEQUENCE_CONTRADICTION")` in strict replay mode.
    - Never silently reorder contradictory events into a misleading chronology.
  - **Canonical `arrival_time` ordering key (across potentially multiple sessions):**
    1. For two events sharing `ingestion_timestamp_utc` **and** `collector_session_id`: ordered strictly by `capture_sequence` (never by `exchange`/`symbol`).
    2. For two events sharing `ingestion_timestamp_utc` from **different** `collector_session_id`s: `capture_sequence` is **never** compared across sessions. Break ties deterministically by `(collector_session_id, payload_sha256)` and emit `AmbiguityRecord(reason="CROSS_SESSION_TIMESTAMP_TIE")`.
    3. For events with distinct `ingestion_timestamp_utc`: ordered by `ingestion_timestamp_utc`, after verifying intra-session `capture_sequence` order agrees (rejecting contradictions above).
- **`exchange_time` mode:**
  - Ordered by `(exchange_timestamp_utc, exchange, symbol, sequence_id if not None else -1, payload_sha256)`.
  - Ties across different venues or missing `sequence_id` are broken deterministically by `(exchange, symbol, payload_sha256)` and recorded as `AmbiguityRecord` when order could affect execution.
- **UUIDs prohibited:** `run_id`, `execution_id`, `order_id`, `collector_session_id` (if UUIDv4), or any random identifier must **never** be treated as chronological evidence.

### 5.3 Concrete Example — Ambiguous Multi-Session Event Ordering

Suppose two overlapping collector sessions capture events at the exact same `ingestion_timestamp_utc = 2026-09-01T12:00:00.500000Z`:
- Event 1: `session="sess-alpha"`, `capture_sequence=42`, `exchange="binance"`, `symbol="BTC/USDT"`, `bid="60000"`, `payload_sha256="aaa..."`
- Event 2: `session="sess-beta"`, `capture_sequence=3`, `exchange="kraken"`, `symbol="ETH/USDT"`, `bid="3000"`, `payload_sha256="bbb..."`

Because `capture_sequence=3 < 42` is meaningless across distinct sessions:
1. The scheduler breaks the cross-session tie deterministically by `(collector_session_id, payload_sha256)` → `sess-alpha` before `sess-beta` (100% repeatable across reruns).
2. It emits `AmbiguityRecord(reason="CROSS_SESSION_TIMESTAMP_TIE", effective_ts=..., sessions=("sess-alpha", "sess-beta"), tie_break_key="session_id_and_payload_sha256")`.
3. It never claims `sess-beta` occurred earlier merely because `3 < 42`.

Conversely, if `sess-alpha` records `(capture_sequence=1, symbol="ETH/USDT", exchange="kraken")` and `(capture_sequence=2, symbol="BTC/USDT", exchange="binance")` at the same `ingestion_timestamp_utc`, `capture_sequence=1` **always** precedes `capture_sequence=2` regardless of alphabetical exchange/symbol order.

---

## 6. Market-State Reconstruction State Machine & L2 Gap Policies

Tracked independently per `(exchange, symbol)`:

```mermaid
stateDiagram-v2
    [*] --> UNINITIALIZED
    UNINITIALIZED --> VALID_SNAPSHOT : verified snapshot\n(orderbook_l2_snapshot)
    UNINITIALIZED --> AWAITING_BASELINE : incremental delta\n(no snapshot yet)
    AWAITING_BASELINE --> VALID_INCREMENTAL : baseline snapshot\n+ contiguous delta
    AWAITING_BASELINE --> INVALID_GAP : gap before sync
    VALID_SNAPSHOT --> VALID_SNAPSHOT : newer valid snapshot
    VALID_SNAPSHOT --> STALE : age > max_book_age_seconds
    VALID_SNAPSHOT --> QUARANTINED : conflict / crossed book
    VALID_INCREMENTAL --> VALID_INCREMENTAL : contiguous delta\n(prev_final match & first == prev_final + 1)
    VALID_INCREMENTAL --> INVALID_GAP : gap / overlap / repeat /\nwrong predecessor / non-monotonic
    VALID_INCREMENTAL --> STALE : age > max_book_age_seconds
    VALID_INCREMENTAL --> QUARANTINED : conflict / crossed book
    INVALID_GAP --> AWAITING_BASELINE : resync_on_snapshot policy
    INVALID_GAP --> VALID_SNAPSHOT : fresh verified full snapshot\n(resync_on_snapshot only)
    STALE --> VALID_SNAPSHOT : fresh valid snapshot
    STALE --> VALID_INCREMENTAL : fresh valid delta\n(if previously contiguous)
    QUARANTINED --> VALID_SNAPSHOT : fresh verified full snapshot\n(resync_on_snapshot only)
```

### Explicit L2 Gap Recovery Policies (`l2_gap_policy`)

1. **`fail_on_gap` (default strict replay behavior):**
   - Any sequence gap, overlap, repeated interval, predecessor mismatch, non-monotonic update, conflict, or invalid reconstruction state **immediately fails** the replay run (`status="failed"`, raises `ReconstructionFailureError`).
   - All pending intents are marked `expired_run_failed`. No further events are processed or executed.
2. **`resync_on_snapshot` (explicit research/quarantine opt-in):**
   - The affected `(exchange, symbol)` transitions to `INVALID_GAP` (or `QUARANTINED`) and becomes **strictly non-executable** (`get_executable_book()` returns `None`).
   - Pending execution intents requiring that `(exchange, symbol)` are immediately expired with `reason="BOOK_INVALID_GAP"` (or `"BOOK_QUARANTINED"`).
   - Incremental deltas arriving while in `INVALID_GAP` are discarded and counted in `diagnostics.dropped_unsynced_deltas`.
   - The book remains non-executable until a **fresh, verified full snapshot** arrives, resetting state to `VALID_SNAPSHOT` / `AWAITING_BASELINE` and re-establishing continuity (logged as `ReconstructionResyncRecord`).
- **Universal invariant:** Neither policy may **ever** permit execution using an invalid, stale, quarantined, or partially reconstructed book.

### Concrete Example — L2 Sequence Gap

For `orderbook_l2_incremental` on `binance BTC/USDT`:
- Book is `VALID_INCREMENTAL` after applying `[10, 12]`.
- Next delta arrives with `prev_final_update_id=12`, `first_update_id=14`, `final_update_id=16`.
- Even though `prev_final_update_id == 12` matches, `14 != 12 + 1` (update `13` is missing).
- Transition: `VALID_INCREMENTAL -> INVALID_GAP`, emitting `ReconstructionFailure(code="L2_SEQUENCE_GAP", expected_first=13, actual_first=14)`.
- Under `fail_on_gap` (default): replay run halts immediately with `status="failed"`.
- Under `resync_on_snapshot`: pending intents touching `binance BTC/USDT` expire (`BOOK_INVALID_GAP`), subsequent deltas are dropped until a verified baseline snapshot arrives, and no orders can execute on that pair meanwhile.

---

## 7. Execution Synchronization, Explicit Limits & Execution-Time Opportunity Reconstruction

### 7.1 Explicit Validated Synchronization Limits (`SyncConfig`)

No arbitrary universal defaults are hard-coded:

| Parameter | Unit & Valid Range | Cross-Exchange Replay | Single-Exchange Replay | Invalid / Absent Behavior |
|---|---|---|---|---|
| `max_book_age_seconds` | `Decimal` (finite, `> 0`) | **Mandatory** | **Mandatory** | Fails pre-replay validation (`ReplayConfigError("MISSING_OR_INVALID_MAX_BOOK_AGE")`). |
| `max_venue_skew_ms` | `int` (`>= 0`) | **Mandatory** | Optional (`None` permitted) | Fails pre-replay validation on cross-exchange runs (`ReplayConfigError("MISSING_OR_INVALID_MAX_VENUE_SKEW")`). |

### 7.2 Mandatory Execution-Time Opportunity Reconstruction Sequence

The original decision-time opportunity or risk approval must **never** be reused as execution-time authorization. Because `RiskEngine.evaluate()` returns a bare `RiskAssessment` (no opportunity legs) and `PaperTradingEngine.build_orders()` (`app/trading/engine.py:242`) requires an `EvaluatedOpportunity` or `PortfolioCandidateResult`, execution **must** follow this exact sequence when a pending intent matures at `clock_now`:

1. **Retrieve currently eligible synchronized books** from `MarketStateReconstructor.get_executable_book(exchange, symbol, now=clock_now, max_age_seconds=sync_config.max_book_age_seconds)` for every required leg (verifying freshness, cross-exchange `max_venue_skew_ms`, and snapshot identity / consumed-depth-decremented copy).
2. **Recalculate the strategy opportunity** using those synchronized books and verified existing strategy APIs:
   - Triangular: `TriangularArbitrageEngine.evaluate_cycle(cycle, exec_order_books, initial_investment, constraints_by_symbol=..., now=clock_now)` (`app/strategies/triangular.py:745`).
   - Cross-exchange: `CrossExchangeArbitrageEngine.evaluate_direction(symbol=..., buy_exchange=..., sell_exchange=..., buy_book=..., sell_book=..., quote_amount=..., buy_constraints=..., sell_constraints=..., available_balances=current_balances, now=clock_now)` (`app/strategies/cross_exchange.py:355`).
3. **Construct a fresh `RiskContext`** from the current `PortfolioLedger` balances, open exposure, and daily P&L at `clock_now`.
4. **Call `evaluate_opportunity(recalculated_opportunity, risk_engine, current_risk_context, now=clock_now)`** (`app/risk/integration.py:61`), which returns an `EvaluatedOpportunity` pairing the concrete recalculated opportunity with its `RiskAssessment`. This preserves the existing fail-closed behavior: any unexpected error inside `RiskEngine.evaluate()` yields a rejected `RiskAssessment` with `RISK_EVALUATION_ERROR`.
5. **Inspect `evaluated.risk_assessment`:** Reject execution unless `evaluated.risk_assessment.approved is True` and `evaluated.risk_assessment.risk_status == "approved"`.
6. **Construct `PaperExecutionRequest`** using the fresh **`EvaluatedOpportunity`** — never a bare `RiskAssessment` and never an aggregate `PortfolioRiskResult`.
7. **Execute using `PersistentPaperTradingSession.execute_approved(..., executed_at=clock_now)`** (`app/trading/session.py:214`) with a deterministic `execution_id`.

#### Portfolio Candidate Ordering & Sequential Re-Authorization

When multiple pending intents mature at the same `clock_now`:

1. **Ordering only:** Preliminary `PortfolioRiskEngine` (`app/risk/portfolio.py`) output may be used **only to derive deterministic candidate ordering**. Because `PortfolioRiskEngine` evaluates every candidate's individual risk assessment against `self._initial_context` (`app/risk/portfolio.py:180-185`), its results do **not** reflect balance, exposure, or daily P&L changes caused by actual executions.
2. **Preserve the complete candidate set:** Retain **every** candidate from the original batch — including candidates whose preliminary `risk_assessment.approved` or `portfolio_approved` is `False`. **Never** filter candidates out or discard them based on preliminary approval or rejection fields.
3. **No preliminary approval/rejection authority:** A preliminary `PortfolioCandidateResult`'s approval or rejection fields are **neither** final authorization **nor** final rejection. Only the fresh execution-time risk assessment determines individual risk eligibility.
4. **Iterate the complete ordered candidate set:** Immediately before each candidate executes, repeat steps 1–7 from scratch:
   - Retrieve fresh, currently eligible synchronized books (reflecting any consumed depth from earlier executions on the same snapshot generation).
   - Recalculate the opportunity using the existing strategy API (`evaluate_cycle()` / `evaluate_direction()`) and `now=clock_now`.
   - Construct a fresh `RiskContext` from the **latest committed** persisted portfolio balances, open exposure, and daily P&L.
   - Call `evaluate_opportunity(recalculated_opportunity, risk_engine, current_risk_context, now=clock_now)`.
   - Reject the candidate unless the newly returned `EvaluatedOpportunity.risk_assessment` is approved.
   - Construct `PaperExecutionRequest` using the fresh `EvaluatedOpportunity` (never a bare `RiskAssessment` and never an aggregate `PortfolioRiskResult`).
   - Execute and persist via `PersistentPaperTradingSession.execute_approved(..., executed_at=clock_now)`.
5. **Progression rules between candidates:**
   - *Fresh risk rejection (before execution):* If a candidate fails its fresh execution-time risk assessment before execution, record the rejection and **continue to the next candidate**. No persistence commit is required because no execution or portfolio mutation occurred. The next candidate is evaluated against the latest committed portfolio state (the unchanged state after a risk rejection).
   - *Successful execution (commit-before-next gate):* If a candidate passes fresh risk evaluation and executes successfully, the persistence transaction (`COMMIT`) **must** succeed before evaluating the next candidate. The next candidate must use the updated persisted balances, exposure, and daily P&L.
   - *Fail-closed on execution failure:* If execution, persistence, validation, or reconciliation fails (or raises an unexpected exception), **abort the remaining batch immediately**. Do not continue using potentially inconsistent state or approvals derived from a previous portfolio state.
6. **Aggregate result prohibition:** Never pass an aggregate `PortfolioRiskResult` to `PaperTradingEngine.build_orders()` (`app/trading/engine.py:242`).

> **Important contract note:** `PersistentPaperTradingSession.execute_approved()` delegates directly to `PersistenceService.execute_and_persist()` (`app/database/persistence_service.py:256`). It does **not** independently recalculate strategy profitability or provide a substitute for the execution-time risk gate in steps 2–5.

### Concrete Example — Stale Cross-Exchange Books

At `clock_now = 12:00:05.000Z` with configured `max_book_age_seconds = Decimal("2.0")`, `max_venue_skew_ms = 500`:
- `binance BTC/USDT` book timestamp: `12:00:04.800Z` (age `0.2s` — fresh).
- `kraken BTC/USDT` book timestamp: `12:00:01.900Z` (age `3.1s` — stale; venue skew `2900ms > 500ms`).
- Result: Step 1 fails; intent expires with `STALE_EXECUTION_BOOK` and `VENUE_SKEW_EXCEEDED`. Steps 2–7 are **not** executed.

---

## 8. Checkpoint and Database Recovery Protocol

### 8.1 Versioned Checkpoint Contract (`ReplayCheckpoint`, `schema_version="1.0.0"`)

Stored as atomic sibling JSON files (`<run_dir>/checkpoints/ckpt_<seq:08d>.json`):
- **Compatibility header:** `schema_version`, `engine_version`, `python_version`, `sqlite_version`, `replay_spec_id`, `dataset_manifest_sha256`, `availability_mode`, `fidelity_tier`.
- **Logical cursor (NOT a byte-seek offset):** `partition_index`, `partition_relative_path`, `partition_sha256`, `logical_line_index` (decompressed JSONL line ordinal within that partition), `emitted_event_count`, `last_event_hash`.
- **Clock & scheduler:** `clock_now_utc`, serialized bounded reorder-buffer heap entries, `ambiguity_count`, `late_dropped_events`.
- **Market state:** Per-`(exchange, symbol)` reconstruction state, active snapshot/delta metadata, `consumed_liquidity` map keyed by `(exchange, symbol, snapshot_event_hash, side, price_level)`.
- **Pending intents & deterministic ordinals:** Serialized `pending_execution_intents`, `next_execution_ordinal`, `next_order_ordinal`.
- **Deterministic persistence anchor (verified against recovered `replay.db`):** `replay_db_entry_seq`, `last_persisted_execution_id`, `persisted_execution_count`, `portfolio_state_digest` (SHA-256 of canonical `PortfolioLedger.export_internal_state()`).
- **Integrity:** `checkpoint_sha256` computed over canonical JSON body excluding `checkpoint_sha256`.

### 8.2 Gzip Resume Semantics (No Constant-Time Seek Claims)

Ordinary `.jsonl.gz` partitions are **sequentially readable only**. A `logical_line_index` is a **logical cursor**, never a random-access seek offset. On resume:
1. Open the checkpoint's `partition_relative_path` from byte 0 (after verifying partition SHA-256).
2. Stream and discard `0 .. logical_line_index - 1` sequentially, asserting the hash of the last skipped line matches `last_event_hash`.
3. Resume emitting events at `logical_line_index`.
*(Constant-time seeking would require explicitly designed chunked/block-indexed compression, which is deferred.)*

### 8.3 Exact Persistence Order & Crash Recovery Matrix

**Normal commit order (always DB-first, checkpoint-second):**
1. Execute and `COMMIT` execution atomically in `replay.db` via `PersistentPaperTradingSession.execute_approved()` (using deterministic `execution_id = f"{replay_spec_id[:16]}-exec-{next_execution_ordinal:08d}"`, protected by `PersistenceService` idempotency digest).
2. Only **after** SQLite `COMMIT` succeeds, write `ckpt_<seq>.json` atomically: temp file in `<run_dir>/checkpoints/` → `flush()` → `os.fsync()` → `os.replace(tmp, ckpt_<seq>.json)` → `fsync` parent dir.

| Failure / Divergence Scenario | Verification Check | Required Recovery Action |
|---|---|---|
| **Crash during checkpoint temp-file write (partial `.tmp_*`)** | Temp file ignored; latest committed `ckpt_<seq-1>.json` SHA-256 valid; anchor matches `replay.db`. | Resume cleanly from `ckpt_<seq-1>.json`. Orphan `.tmp_*` logged and left/cleaned explicitly. |
| **DB commit succeeded, checkpoint write failed or crashed before `os.replace()`** | On recovery, `recovered_db_entry_seq > checkpoint.replay_db_entry_seq` (or `persisted_execution_count` exceeds checkpoint). | **Database is ahead of checkpoint.** Safe automatic resume is **impossible** because the cursor/in-memory scheduler state at the committed execution is unknown. **Halt explicitly** with `CheckpointIntegrityError("DB_AHEAD_OF_CHECKPOINT_OPERATOR_REQUIRED")`. Never silently replay or skip financial events. |
| **Checkpoint ahead of persisted DB state** | On recovery, `recovered_db_entry_seq < checkpoint.replay_db_entry_seq` or `last_persisted_execution_id` missing from `replay.db`. | **Halt explicitly** with `CheckpointIntegrityError("CHECKPOINT_AHEAD_OF_DB_OPERATOR_REQUIRED")`. Indicates rolled-back, truncated, or mismatched DB file. |
| **Same `entry_seq`, mismatched `portfolio_state_digest` or `last_persisted_execution_id`** | Anchor equality check fails. | **Halt explicitly** with `CheckpointIntegrityError("PERSISTENCE_ANCHOR_MISMATCH")`. |
| **Duplicate execution retry inside same run** | Deterministic `execution_id` + `PersistenceService` payload digest check. | Identical payload is idempotently recognized; conflicting payload raises `IdempotencyConflictError`. |
| **Corrupted checkpoint JSON / SHA-256 mismatch** | Hash verification fails. | **Halt explicitly** with `CheckpointIntegrityError("CHECKPOINT_CHECKSUM_MISMATCH")`. |
| **Changed dataset, config, or incompatible `schema_version` / `engine_version`** | Header compatibility check fails. | **Halt explicitly** with `CheckpointCompatibilityError`. |

---

## 9. Replay Database and Filesystem Isolation Model (Threat Model & Preconditions)

Workspace layout: `<replay_root>/<replay_spec_id>/<run_id>/{run_manifest.json, replay.db, checkpoints/}`.

### Security Precondition & Residual Limitation (Explicit)

Because `DatabaseConnection.connect()` (`app/database/connection.py:109`) calls `sqlite3.connect(self._target)` by filesystem path without `O_NOFOLLOW`, **pre-open path revalidation alone cannot completely eliminate TOCTOU races** if an untrusted user or process has write permission to `replay_root` or `<run_dir>`.

**Explicit security precondition:** Complete isolation relies on running replay inside a **private workspace owned by the current user (`uid == os.getuid()` on POSIX) that untrusted users/processes cannot modify**.

### Defense-in-Depth Checks in `app/replay/isolation.py`

1. **Ownership & permission verification:** Require `replay_root` and `<run_dir>` to be owned by the current user (where supported), mode `0o700` for newly created directories, and **reject** any existing ancestor/workspace directory that is group- or world-writable (`st_mode & 0o022 != 0`) unless owned and restricted properly.
2. **Strict identifier validation:** Validate `replay_spec_id` and `run_id` with `validate_dataset_id()` rules (no separators, `..`, whitespace, or control chars).
3. **Exclusive workspace creation:** Create `<run_dir>` via `os.mkdir(run_dir, mode=0o700)` (`FileExistsError` fails immediately with `RUN_DIRECTORY_EXISTS`).
4. **Symlink & hard-link rejection:** Walk every component from `replay_root` to `replay.db`, rejecting any symlink (`is_symlink()`), and use `os.open(..., os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL)` where supported for `run_manifest.json`. Reject existing target files whose `st_nlink > 1` (hard links) or that match `os.path.samefile()` against any protected file.
5. **Directory identity & containment:** Record `(st_dev, st_ino)` of `<run_dir>` on creation; verify `Path.relative_to()` keeps every path strictly inside `replay_root`; reject any path matching the primary `DATABASE_URL` DB (and `-wal`, `-shm`, `-journal` sidecars) or historical dataset root.
6. **Immediate pre-open revalidation:** Immediately before instantiating `DatabaseConnection(replay_db_path)`, re-verify `<run_dir>` `(st_dev, st_ino)`, symlink absence, permissions, and containment.
7. **Run-ownership marker:** `run_manifest.json` records `workspace_kind="arbix_replay_v1"`, `replay_spec_id`, `run_id`, and `created_at_utc`. Resume refuses any DB without a matching ownership manifest.
8. **Source immutability:** Replay reads historical datasets strictly via `HistoricalDatasetStore.stream_events()` and never writes inside `data/historical/`.

### Concrete Example — Corrupted Manifest

Before creating any replay workspace, `HistoricalDatasetSource` calls `HistoricalDatasetStore.verify_integrity(dataset_id)`:
- If `manifest.json` has been altered, `MANIFEST_CHECKSUM_MISMATCH` is raised immediately.
- If a `.jsonl.gz` partition file has been modified or truncated, `PARTITION_SIZE_MISMATCH` or `PARTITION_CHECKSUM_MISMATCH` is raised immediately.
- No replay workspace directory or `replay.db` is created.

---

## 10. Canonical Financial-Output Digest Specification

Compare **financial outputs and reconciliation digests** — **never** SQLite binary file hashes (SQLite embeds header change counters, WAL frame layout, and page padding that vary across identical runs).

- **Canonical serialization:**
  - `Decimal` → exact base-10 string (normalized to avoid `-0`; trailing-zero convention fixed across runs).
  - `datetime` → UTC ISO-8601 string with explicit `+00:00`.
  - Dictionaries → sorted keys recursively, compact JSON `separators=(",", ":")`, `allow_nan=False`.
  - Database query results → explicit canonical order (`executions.rowid ASC`, `fills.rowid ASC`, balances sorted by `(exchange_id, currency)`, positions sorted by `(exchange_id, symbol)`).
- **Included in `financial_output_digest`:**
  - `replay_spec_id`
  - Final `PortfolioLedger` balances (`total`, `available`, `reserved`), positions (`quantity`, `cost_basis`, `average_entry_price`, `realized_pnl`, `untracked_sold_quantity`), settled fill IDs, and `reconciliation.is_reconciled`.
  - Ordered execution records, orders, fills, prices, quantities, fees, and statuses.
- **Excluded from `financial_output_digest` (recorded separately in `run_manifest.json`):**
  - `run_id`, wall-clock start/end times, elapsed duration, peak RSS, `retrieved_at_utc`, host path strings, and runtime-only diagnostic messages.
- **Reproducibility metadata recorded in `run_manifest.json`:** `python_version`, `sqlite_version`, `pydantic_version`, `platform`, `engine_version`, `dataset_manifest_sha256`, `replay_spec_id`, and `financial_output_digest`.
- **Deterministic replay mismatch:** Two runs sharing the same `replay_spec_id` whose `financial_output_digest` differs represent a **critical determinism failure** (`DETERMINISM_MISMATCH`).

---

## 11. Failure Semantics and Error Taxonomy

| Exception (`app/replay/exceptions.py`) | Trigger Examples | State Safety |
|---|---|---|
| `ReplayConfigError` | Invalid limits, missing `max_book_age_seconds` / `max_venue_skew_ms` (cross-exchange), missing required timestamp mode, unsupported `fidelity_tier`. | Fails before workspace creation. |
| `ReplayIsolationError` | Primary DB collision, group/world-writable dir, symlink/hard-link escape, existing `run_dir`, unowned DB. | Refuses to open/modify target path. |
| `OrderingContradictionError` | Within-session `capture_sequence` contradicts `ingestion_timestamp_utc`. | Halts run; marks `failed`. |
| `ReconstructionFailureError` | L2 gap/overlap/repeat/predecessor mismatch under `fail_on_gap`. | Halts run; expires pending intents; marks `failed`. |
| `LookAheadViolationError` | Backward `SimulationClock` jump, execution against pre-target book. | Halts run; marks `failed`. |
| `DatasetIntegrityError` *(reused M10.1)* | Corrupted manifest/partition, missing partition, crossed book. | Fails closed; never skips corrupt data. |
| `CheckpointIntegrityError` | Bad checkpoint SHA-256, `DB_AHEAD_OF_CHECKPOINT_OPERATOR_REQUIRED`, `CHECKPOINT_AHEAD_OF_DB_OPERATOR_REQUIRED`, `PERSISTENCE_ANCHOR_MISMATCH`, oversized checkpoint. | Halts and requires operator intervention. |
| `CheckpointCompatibilityError` | Mismatched `replay_spec_id`, `dataset_manifest_sha256`, or `schema_version`. | Refuses cross-spec resume. |
| `ReplayLimitExceededError` | Buffer, event-size, memory, processing-time, or checkpoint-size cap hit. | Transitions to `failed`/`stopped` with intact prior checkpoint. |
| `DeterminismMismatchError` | Same `replay_spec_id` produces different `financial_output_digest`. | Fails verification gate loudly. |

---

## 12. Resource-Limit Configuration Proposal

| Setting (`ReplayLimits`) | Proposed Default | Fail-Safe Behavior |
|---|---|---|
| `max_event_bytes` | `1 MiB` | Fail before decoding (`ReplayLimitExceededError`). |
| `max_reorder_buffer_events` | `10,000` | Halt cleanly without silent dropping. |
| `max_reorder_window_ms` | `30,000` | Emit watermark; late events explicitly counted/rejected per policy. |
| `max_active_symbols` | `200` | Fail on adding pair #201. |
| `max_pending_intents` | `1,000` | Reject new intents with explicit limit diagnostic. |
| `max_checkpoint_bytes` | `50 MiB` | Refuse to write/load oversized checkpoint; preserve prior valid checkpoint. |
| `max_processing_seconds` | `None` (optional wall-clock budget) | Pause cleanly at checkpoint boundary if exceeded. |
| **Memory target** | `256 MiB` RSS *(benchmark target, NOT a universal hard guarantee)* | Measured in CI/benchmarks; platform/Python allocator variance documented. |

---

## 13. Test Strategy (For Future Implementation)

- **Deterministic fixtures:** Small seeded synthetic datasets (valid `orderbook_l2_snapshot`, valid `orderbook_l2_incremental` with baseline, cross-exchange pair with skew, overlapping dual-session fixture, same-session cross-symbol/cross-exchange fixture).
- **Scheduler & clock tests:** Same-session events across different symbols and exchanges ordered strictly by `capture_sequence`; contradiction between timestamp order and within-session `capture_sequence` rejected; cross-session ties never compare sequence numbers and emit `AmbiguityRecord`; rejection of UUID ordering; backward clock jump rejection; missing ingestion timestamp requires explicit `exchange_time`.
- **Reconstruction & L2 policy tests:** Snapshot init, contiguous delta apply, missing interval with matching predecessor; `fail_on_gap` halts immediately; `resync_on_snapshot` keeps affected book non-executable until fresh verified full snapshot arrives and expires pending intents; stale/quarantined books block execution.
- **Sync, limits & execution-time reconstruction tests:** Missing/invalid `max_book_age_seconds` fails pre-replay; missing/invalid `max_venue_skew_ms` fails cross-exchange pre-replay while allowed on single-exchange replay; stale cross-exchange leg expires intent; venue skew exceeding limit blocks execution; execution-time opportunity recalculated via `TriangularArbitrageEngine.evaluate_cycle()` / `CrossExchangeArbitrageEngine.evaluate_direction()`; decision-time approval never bypasses execution-time risk rejection; consumed liquidity carried across two intents on one snapshot generation.
- **Checkpoint & crash tests:** Pause/resume yields identical `financial_output_digest` to uninterrupted run; interrupted `.tmp_*` ignored cleanly; DB-ahead-of-checkpoint halts with `DB_AHEAD_OF_CHECKPOINT_OPERATOR_REQUIRED`; checkpoint-ahead-of-DB halts with `CHECKPOINT_AHEAD_OF_DB_OPERATOR_REQUIRED`; mismatched `portfolio_state_digest` / `last_persisted_execution_id` halts; duplicate execution ID idempotency verified; changed dataset/spec rejected; gzip logical-cursor resume verifies `last_event_hash`.
- **Isolation & adversarial tests:** Primary DB rejection, group/world-writable replay root rejection, symlink/hard-link (`st_nlink > 1`) rejection, directory inode `(st_dev, st_ino)` revalidation, existing `run_dir` collision, unowned SQLite file rejection, historical dataset byte-unchanged after replay.
- **Repeatability & AST tests:** Two fresh `run_id`s with identical `ReplaySpec` produce identical `financial_output_digest`; AST test forbids `app.exchanges`, `app.dashboard`, `streamlit`, and raw `datetime.now()` inside `app/replay/`.

---

## 14. Milestone 10.2 Implementation Breakdown & Acceptance Criteria

1. **10.2a — Core clock, source, scheduler, config & isolation:** `exceptions.py`, `config.py`, `clock.py`, `source.py`, `scheduler.py`, `isolation.py` + unit/adversarial tests (including same-session cross-symbol/cross-exchange ordering, timestamp/sequence contradictions, and workspace ownership/permission checks).
   - *Acceptance:* Verified SHA-256 gating, monotonic clock, intra-session sequence precedence & cross-session ambiguity reporting, explicit `SyncConfig` validation, hardened workspace isolation documenting SQLite path-based open precondition.
2. **10.2b — Market-state reconstructor & execution synchronizer:** `market_state.py`, `sync.py`, `adapter.py` + state-machine, `fail_on_gap` / `resync_on_snapshot`, and execution-time opportunity reconstruction tests.
   - *Acceptance:* Invalid L2 state blocks execution under both policies; cross-exchange skew/staleness enforced; opportunities & risk freshly recalculated at execution time; consumed snapshot-gen liquidity tracked across executions.
3. **10.2c — Checkpoint, digest, engine & CLI:** `checkpoint.py`, `digest.py`, `engine.py`, `cli.py`, `__main__.py` + crash-recovery, DB/checkpoint divergence, repeatability, and AST tests.
   - *Acceptance:* Uninterrupted vs. resumed runs produce identical `financial_output_digest`; all divergence cases halt requiring operator intervention; zero regressions across full pytest suite; no schema/dependency changes.

---

## 15. Explicit Boundaries for Future Milestones (10.3–10.5)

- **10.3 — Strategy Backtesting & Validation:** Connects triangular/cross-exchange strategies to `ReplayEngine`, adds IS/OOS splits with purge gaps, walk-forward validation, and sensitivity sweeps.
- **10.4 — Reliability & Stress Testing:** Seeded fault injection (drops, duplicates, outages, spikes), large-dataset throughput/RSS benchmarks (10k / 100k / 500k events).
- **10.5 — Research Analytics & Dashboard Integration:** Read-only multi-run comparison in `app/analytics/research.py`, optional `app/analyst/` and `app/dashboard/` views.
