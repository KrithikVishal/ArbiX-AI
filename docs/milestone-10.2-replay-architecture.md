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
| **Risk** | `app/risk/engine.py` (`RiskEngine.evaluate(opportunity, context, now=...)`), `app/risk/portfolio.py` (`PortfolioRiskEngine`) | Reuse verbatim | `RiskEngine.evaluate()` already accepts an explicit timezone-aware `now=` parameter for simulated time. |
| **Paper Trading** | `app/trading/engine.py` (`PaperTradingEngine`, `PaperExecutionRequest(opportunity_id, risk_decision, requested_at)`), `app/trading/matcher.py` (`OrderBookMatcher`, `LiquidityLedger(order_books, validator=..., now=...)`), `app/trading/portfolio.py` (`PortfolioLedger`), `app/trading/session.py` (`PersistentPaperTradingSession`) | Reuse via thin adapter | **Verified constraints:** (1) `PersistentPaperTradingSession` is guarded by private `_SESSION_FACTORY_TOKEN`; only `start_new()` and `recover()` are allowed. (2) `PersistentPaperTradingSession` exposes no mutable public `PortfolioLedger` and has no pending-latency queue or cursor awareness. (3) `LiquidityLedger` is created **fresh per execution** inside `PaperTradingEngine`; it does not carry consumed depth across separate executions sharing the same snapshot generation. |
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
    SYNC -->|"re-evaluate risk\nnow=clock.now()"| RISK["RiskEngine / PortfolioRiskEngine\n(execution-time state)"]
    RISK -->|"approved"| ADPT["ReplayExecutionAdapter\n(consumed-depth tracking\n+ PersistentPaperTradingSession)"]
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

### 5.2 Canonical Sort Tuple

- **`arrival_time` mode:**
  `(ingestion_timestamp_utc, exchange, symbol, collector_session_id or "", capture_sequence_if_same_session, payload_sha256)`
  - *Important rule:* `capture_sequence` establishes order **only within its own `collector_session_id`**. When two events come from **different** collector sessions and share the same `ingestion_timestamp_utc`, the scheduler **must not** compare `session_A.capture_sequence` against `session_B.capture_sequence` as chronological evidence.
  - Instead, cross-session ties are broken deterministically by `(collector_session_id, payload_sha256)` — and recorded as an explicit `AmbiguityRecord(reason="CROSS_SESSION_TIMESTAMP_TIE")`.
- **`exchange_time` mode:**
  `(exchange_timestamp_utc, exchange, symbol, sequence_id if not None else -1, payload_sha256)`
  - Ties across different venues or missing `sequence_id` are broken deterministically by `(exchange, symbol, payload_sha256)` and recorded as `AmbiguityRecord` when order could affect execution.
- **UUIDs prohibited:** `run_id`, `execution_id`, `order_id`, `collector_session_id` (if UUIDv4), or any random identifier must **never** be treated as chronological evidence.

### 5.3 Concrete Example — Ambiguous Multi-Session Event Ordering

Suppose two overlapping collector sessions capture BTC/USDT snapshots at the exact same `ingestion_timestamp_utc = 2026-09-01T12:00:00.500000Z`:
- Event 1: `session="sess-alpha"`, `capture_sequence=42`, `exchange="binance"`, `bid="60000"`, `payload_sha256="aaa..."`
- Event 2: `session="sess-beta"`, `capture_sequence=3`, `exchange="binance"`, `bid="60005"`, `payload_sha256="bbb..."`

Because `capture_sequence=3 < 42` is meaningless across distinct sessions:
1. The scheduler orders canonically by `(ingestion_ts, exchange, symbol, session_id, payload_sha256)` → `sess-alpha` before `sess-beta` (100% repeatable across reruns).
2. It emits `AmbiguityRecord(reason="CROSS_SESSION_TIMESTAMP_TIE", effective_ts=..., sessions=("sess-alpha", "sess-beta"), tie_break_key="session_id_and_payload_sha256")` into the replay diagnostics.
3. It never claims `sess-beta` occurred earlier merely because `3 < 42`.

---

## 6. Market-State Reconstruction State Machine

Tracked independently per `(exchange, symbol)`:

```mermaid
stateDiagram-v2
    [*] --> UNINITIALIZED
    UNINITIALIZED --> VALID_SNAPSHOT : verified snapshot\n(orderbook_l2_snapshot)
    UNINITIALIZED --> AWAITING_BASELINE : incremental delta\n(no snapshot yet)
    AWAITING_BASELINE --> VALID_INCREMENTAL : baseline snapshot\n+ contiguous delta
    AWAITING_BASELINE --> INVALID_GAP : gap before sync
    VALID_SNAPSHOT --> VALID_SNAPSHOT : newer valid snapshot
    VALID_SNAPSHOT --> STALE : age > max_book_age_s
    VALID_SNAPSHOT --> QUARANTINED : conflict / crossed book
    VALID_INCREMENTAL --> VALID_INCREMENTAL : contiguous delta\n(prev_final match & first == prev_final + 1)
    VALID_INCREMENTAL --> INVALID_GAP : gap / overlap / repeat /\nwrong predecessor / non-monotonic
    VALID_INCREMENTAL --> STALE : age > max_book_age_s
    VALID_INCREMENTAL --> QUARANTINED : conflict / crossed book
    INVALID_GAP --> AWAITING_BASELINE : explicit reset policy
    STALE --> VALID_SNAPSHOT : fresh valid snapshot
    STALE --> VALID_INCREMENTAL : fresh valid delta\n(if previously contiguous)
    QUARANTINED --> VALID_SNAPSHOT : fresh valid snapshot\n(only if policy='resync_on_snapshot')
```

- **Execution gate:** `get_executable_book()` returns an `OrderBookSnapshot` **only** when state is `VALID_SNAPSHOT` or `VALID_INCREMENTAL`. All other states (`UNINITIALIZED`, `AWAITING_BASELINE`, `INVALID_GAP`, `STALE`, `QUARANTINED`) return `None` and **block execution**.
- **Duplicate / conflict / crossed books:** Reuses M10.1 rules — crossed books (`best_bid >= best_ask`) always transition to `QUARANTINED`; conflicting updates quarantine the book until a fresh valid snapshot resynchronizes it (no synthetic repair).

### Concrete Example — L2 Sequence Gap

For `orderbook_l2_incremental` on `binance BTC/USDT`:
- Book is `VALID_INCREMENTAL` after applying `[10, 12]`.
- Next delta arrives with `prev_final_update_id=12`, `first_update_id=14`, `final_update_id=16`.
- Even though `prev_final_update_id == 12` matches, `14 != 12 + 1` (update `13` is missing).
- Transition: `VALID_INCREMENTAL -> INVALID_GAP`.
- Emit `ReconstructionFailure(code="L2_SEQUENCE_GAP", expected_first=13, actual_first=14)`.
- Any pending execution intent requiring `binance BTC/USDT` is expired with `reason="BOOK_INVALID_GAP"`.
- The book remains non-executable until a fresh verified baseline snapshot arrives and re-establishes continuity.

---

## 7. Execution Synchronization and Risk Re-Evaluation Sequence

For any pending intent targeting one or more venues (e.g., cross-exchange buy on `binance`, sell on `kraken`):

1. **Per-venue timestamp tracking:** Maintain `book_effective_ts[exchange, symbol]` independently for every venue.
2. **Freshness check:** Require `0 <= (clock_now - book_effective_ts) <= max_book_age_seconds` for **every** required leg.
3. **Cross-exchange skew check:** Require `max(leg_ts) - min(leg_ts) <= max_venue_skew_ms` (configured in `ReplayConfig`).
4. **Snapshot identity check:** Pending intents retain the exact `decision_snapshot_hashes: Mapping[tuple[str, str], str]`. When execution fires:
   - If a newer snapshot has superseded the decision snapshot, the old snapshot's liquidity **cannot** be reused; evaluate against the current eligible snapshot (or expire if policy is `exact_snapshot_only`).
   - If the same snapshot remains eligible under explicit freshness and latency rules, `ReplayExecutionAdapter` supplies the snapshot with **already-consumed depth decremented** so liquidity is never reused across executions.
5. **Mandatory execution-time risk re-evaluation:**
   - Re-construct `RiskContext` from the **current** `PortfolioLedger` balances/positions/daily P&L at `clock_now`.
   - Call `RiskEngine.evaluate(opportunity_at_exec_books, current_risk_context, now=clock_now)` (and `PortfolioRiskEngine` when multiple intents mature together).
   - A decision-time risk approval **never** authorizes execution against materially changed, stale, or unsynchronized market state.
6. **Commit:** Only if synchronization, freshness, skew, liquidity, and execution-time risk checks **all** pass does `ReplayExecutionAdapter` call `PersistentPaperTradingSession.execute_approved(..., executed_at=clock_now)`.

### Concrete Example — Stale Cross-Exchange Books

At `clock_now = 12:00:05.000Z` with `max_book_age_seconds = 2.0`, `max_venue_skew_ms = 500`:
- `binance BTC/USDT` book timestamp: `12:00:04.800Z` (age `0.2s` — fresh).
- `kraken BTC/USDT` book timestamp: `12:00:01.900Z` (age `3.1s` — stale; venue skew `2900ms > 500ms`).
- Result: `ExecutionSynchronizer` rejects/expires the intent with `STALE_EXECUTION_BOOK` and `VENUE_SKEW_EXCEEDED`. `RiskEngine` and `PaperTradingEngine` are **not** invoked.

---

## 8. Checkpoint and Resume Protocol

### 8.1 Versioned Checkpoint Contract (`ReplayCheckpoint`, `schema_version="1.0.0"`)

Stored as atomic sibling JSON files (`<run_dir>/checkpoints/ckpt_<seq:08d>.json`):
- **Compatibility header:** `schema_version`, `engine_version`, `python_version`, `sqlite_version`, `replay_spec_id`, `dataset_manifest_sha256`, `availability_mode`, `fidelity_tier`.
- **Logical cursor (NOT a byte-seek offset):** `partition_index`, `partition_relative_path`, `partition_sha256`, `logical_line_index` (decompressed JSONL line ordinal within that partition), `emitted_event_count`, `last_event_hash`.
- **Clock & scheduler:** `clock_now_utc`, serialized bounded reorder-buffer heap entries, `ambiguity_count`, `late_dropped_events`.
- **Market state:** Per-`(exchange, symbol)` reconstruction state, active snapshot/delta metadata, `consumed_liquidity` map keyed by `(exchange, symbol, snapshot_event_hash, side, price_level)`.
- **Pending intents & counters:** Serialized `pending_execution_intents`, `next_execution_ordinal`, `next_order_ordinal`.
- **Persistence verification anchor:** `replay_db_entry_seq`, `last_persisted_execution_id`, `persisted_execution_count`, `portfolio_state_digest`.
- **Integrity:** `checkpoint_sha256` computed over canonical JSON body excluding `checkpoint_sha256`.

### 8.2 Gzip Resume Semantics (No Constant-Time Seek Claims)

Ordinary `.jsonl.gz` partitions are **sequentially readable only**. A `logical_line_index` is a **logical cursor**, never a random-access seek offset. On resume:
1. Open the checkpoint's `partition_relative_path` from byte 0 (after verifying partition SHA-256).
2. Stream and discard `0 .. logical_line_index - 1` sequentially, asserting the hash of the last skipped line matches `last_event_hash`.
3. Resume emitting events at `logical_line_index`.
*(Constant-time seeking would require explicitly designed chunked/block-indexed compression, which is deferred.)*

### 8.3 Atomic Write & Crash Scenarios

Write sequence: create temp file inside `<run_dir>/checkpoints/` → write UTF-8 canonical JSON → `flush()` → `os.fsync()` → `os.replace(tmp, ckpt_<seq>.json)` → `fsync` parent dir.

| Crash Scenario | Recovery Behavior |
|---|---|
| **Interrupted checkpoint write (partial `.tmp_*` file)** | Previous committed `ckpt_<seq-1>.json` remains intact and valid. Orphans matching `.tmp_*` are ignored (and reported/cleaned explicitly). Resume replays deterministically from `ckpt_<seq-1>.json` with zero lost or duplicated events. |
| **Crash after `replay.db` COMMIT, before checkpoint write** | On resume from `ckpt_<seq-1>.json`, `recovered_entry_seq > checkpoint.replay_db_entry_seq`. Resume detects the mismatch and **halts** with `CheckpointIntegrityError("DB_CHECKPOINT_DIVERGENCE")` rather than silently re-executing or skipping. |
| **Corrupted checkpoint JSON or SHA-256 mismatch** | Fails immediately with `CheckpointIntegrityError("CHECKPOINT_CHECKSUM_MISMATCH")`. |
| **Changed dataset, config, or incompatible `schema_version` / `engine_version`** | Rejected immediately with `CheckpointCompatibilityError`. Never resumes across mismatched specs. |

---

## 9. Replay Database and Filesystem Isolation Model

Workspace layout: `<replay_root>/<replay_spec_id>/<run_id>/{run_manifest.json, replay.db, checkpoints/}`.

Hardened TOCTOU defenses in `app/replay/isolation.py` (**`samefile()` alone is insufficient**):
1. **Strict identifier validation:** Reuse `validate_dataset_id()` pattern for `replay_spec_id` and `run_id`.
2. **Exclusive directory creation:** Create `<run_dir>` via `os.mkdir(run_dir, mode=0o700)` (`FileExistsError` fails immediately with `RUN_DIRECTORY_EXISTS`).
3. **No-follow creation & traversal:** Walk every component from `replay_root` down to `replay.db`, rejecting any symlink (`is_symlink()`) and using `os.open(..., os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL)` where supported for marker/manifest files.
4. **Resolved-path containment:** Verify `Path.relative_to()` keeps every path strictly inside `replay_root`.
5. **Protected-file checks:** Reject if `replay.db` matches or shares file identity (`os.path.samefile`) with the primary `DATABASE_URL` DB (or its `-wal`, `-shm`, `-journal` sidecars) or any file inside the historical dataset root.
6. **Pre-open revalidation:** Because `DatabaseConnection.connect()` opens SQLite by path string without `O_NOFOLLOW`, revalidate directory inode, symlink absence, and containment **immediately before** instantiating `DatabaseConnection(replay_db_path)`.
7. **Run-ownership marker:** `run_manifest.json` records `workspace_kind="arbix_replay_v1"`, `replay_spec_id`, `run_id`, and `created_at_utc`. Resume refuses to open any SQLite DB lacking a matching ownership manifest.
8. **Source immutability:** Replay opens historical datasets strictly via `HistoricalDatasetStore.stream_events()` (read-only) and never writes inside `data/historical/`.

### Concrete Example — Corrupted Manifest

Before opening the replay loop, `HistoricalDatasetSource` calls `HistoricalDatasetStore.verify_integrity(dataset_id)`:
- If `manifest.json` has been altered (even one byte in `total_records` or a partition hash), `MANIFEST_CHECKSUM_MISMATCH` is raised immediately.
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
| `ReplayConfigError` | Invalid limits, missing required timestamp mode, unsupported `fidelity_tier`. | Fails before workspace creation. |
| `ReplayIsolationError` | Primary DB collision, symlink/hard-link escape, existing `run_dir`, unowned DB. | Refuses to open/modify target path. |
| `LookAheadViolationError` | Backward `SimulationClock` jump, execution against pre-target book. | Halts run; marks `failed`. |
| `DatasetIntegrityError` *(reused M10.1)* | Corrupted manifest/partition, missing partition, crossed book. | Fails closed; never skips corrupt data. |
| `CheckpointIntegrityError` | Bad checkpoint SHA-256, `DB_CHECKPOINT_DIVERGENCE`, oversized checkpoint. | Refuses unsafe resume. |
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

- **Deterministic fixtures:** Small seeded synthetic datasets (valid `orderbook_l2_snapshot`, valid `orderbook_l2_incremental` with baseline, cross-exchange pair with skew, overlapping dual-session fixture).
- **Scheduler & clock tests:** Equal-timestamp tie-breaking, cross-session ambiguity reporting, rejection of UUID ordering, backward clock jump rejection, missing ingestion timestamp requires explicit `exchange_time`.
- **Reconstruction tests:** Snapshot init, contiguous delta apply, missing interval with matching predecessor, stale/quarantined books blocking execution, reset policy.
- **Sync & risk tests:** Stale cross-exchange leg expires intent, venue skew exceeding limit blocks execution, execution-time risk re-evaluation rejects after price moves against decision-time approval, consumed liquidity carried across two intents on one snapshot generation.
- **Checkpoint & crash tests:** Pause/resume yields identical `financial_output_digest` to uninterrupted run; interrupted `.tmp_*` ignored cleanly; `DB_CHECKPOINT_DIVERGENCE` rejected; changed dataset/spec rejected; gzip logical-cursor resume verifies `last_event_hash`.
- **Isolation & adversarial tests:** Primary DB rejection, symlink/hard-link rejection, existing `run_dir` collision, unowned SQLite file rejection, historical dataset byte-unchanged after replay.
- **Repeatability & AST tests:** Two fresh `run_id`s with identical `ReplaySpec` produce identical `financial_output_digest`; AST test forbids `app.exchanges`, `app.dashboard`, `streamlit`, and raw `datetime.now()` inside `app/replay/`.

---

## 14. Milestone 10.2 Implementation Breakdown & Acceptance Criteria

1. **10.2a — Core clock, source, scheduler, config & isolation:** `exceptions.py`, `config.py`, `clock.py`, `source.py`, `scheduler.py`, `isolation.py` + unit/adversarial tests.
   - *Acceptance:* Verified SHA-256 gating, monotonic clock, deterministic cross-session ambiguity reporting, TOCTOU-hardened workspace isolation.
2. **10.2b — Market-state reconstructor & execution synchronizer:** `market_state.py`, `sync.py`, `adapter.py` + state-machine and risk-re-evaluation tests.
   - *Acceptance:* Invalid L2 state blocks execution; cross-exchange skew/staleness enforced; consumed snapshot-gen liquidity tracked across executions.
3. **10.2c — Checkpoint, digest, engine & CLI:** `checkpoint.py`, `digest.py`, `engine.py`, `cli.py`, `__main__.py` + crash-recovery, repeatability, and AST tests.
   - *Acceptance:* Uninterrupted vs. resumed runs produce identical `financial_output_digest`; zero regressions across full pytest suite; no schema/dependency changes.

---

## 15. Explicit Boundaries for Future Milestones (10.3–10.5)

- **10.3 — Strategy Backtesting & Validation:** Connects triangular/cross-exchange strategies to `ReplayEngine`, adds IS/OOS splits with purge gaps, walk-forward validation, and sensitivity sweeps.
- **10.4 — Reliability & Stress Testing:** Seeded fault injection (drops, duplicates, outages, spikes), large-dataset throughput/RSS benchmarks (10k / 100k / 500k events).
- **10.5 — Research Analytics & Dashboard Integration:** Read-only multi-run comparison in `app/analytics/research.py`, optional `app/analyst/` and `app/dashboard/` views.
