"""Deterministic ReplayEngine orchestration loop with bounded streaming & resume (Milestone 10.2b/c).

Guarantees:
- Streams historical events incrementally through ``EventScheduler`` using the
  configured sliding reorder window (``max_reorder_window_ms``) and buffer cap
  (``max_reorder_buffer_events``). NEVER accumulates the entire dataset into a
  single list via ``scheduler.drain()``.
- Preserves same-session ``capture_sequence`` precedence, deterministic cross-session
  tie-breaking, and watermark / late-event semantics.
- Full safe ``resume()`` path:
  - Opens only the owned workspace matching ``(replay_spec_id, run_id)``.
  - Revalidates workspace isolation immediately before opening SQLite.
  - Recovers via ``PersistentPaperTradingSession.recover()``.
  - Verifies checkpoint checksum, compatibility, and DB persistence anchor.
  - Restores clock, reconstructed market state, consumed liquidity, and ordinals.
  - Resumes ordinary gzip JSONL sequentially from partition start, skipping already
    emitted logical records and verifying ``last_event_hash`` (no constant-time seek claims).
- DB-first, checkpoint-second persistence order.
- Bounds retained ``rejection_reasons`` with an explicit ``rejection_reasons_truncated`` flag.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.database.connection import DatabaseConnection
from app.database.persistence_service import PersistenceService
from app.replay.adapter import ReplayExecutionAdapter
from app.replay.checkpoint import CheckpointManager, ReplayCheckpoint
from app.replay.clock import SimulationClock
from app.replay.config import ReplayConfig, ReplaySpec, RunManifest
from app.replay.digest import compute_financial_digest, compute_portfolio_state_digest
from app.replay.exceptions import CheckpointIntegrityError
from app.replay.isolation import ReplayWorkspace, WorkspacePaths
from app.replay.market_state import DEFAULT_MAX_RESYNC_RECORDS, MarketStateReconstructor
from app.replay.scheduler import EventScheduler
from app.replay.source import HistoricalDatasetSource, ScheduledEnvelope
from app.replay.sync import ExecutionSynchronizer, RecalculateFn
from app.risk.engine import RiskEngine
from app.risk.fees import FeeSchedule
from app.trading.config import PaperTradingConfig

DEFAULT_MAX_RETAINED_REJECTION_REASONS = 1_000

ReplayStatus = Literal["completed", "paused", "stopped", "failed"]


class CandidateSpec(BaseModel):
    """Lightweight descriptor of a candidate opportunity to reauthorize at ``clock_now``."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    required_legs: tuple[tuple[str, str], ...]
    recalculate: RecalculateFn


CandidateGeneratorFn = Callable[
    [ScheduledEnvelope, MarketStateReconstructor, datetime],
    Sequence[CandidateSpec],
]

OnEventFn = Callable[
    [ScheduledEnvelope, MarketStateReconstructor, ReplayExecutionAdapter, datetime],
    None,
]


class ReplayRunResult(BaseModel):
    """Immutable summary of a completed, paused, or stopped replay run."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    status: ReplayStatus
    replay_spec_id: str
    run_id: str
    events_processed: int
    executions_attempted: int
    executions_persisted: int
    executions_rejected: int
    ambiguity_count: int
    late_dropped_events: int
    dropped_unsynced_deltas: int
    total_resync_count: int = 0
    resync_records_truncated: bool = False
    peak_scheduler_buffer: int = 0
    financial_output_digest: str
    db_path: Path
    checkpoint_path: Path | None = None
    last_checkpoint_sequence: int = 0
    rejection_reasons: tuple[str, ...] = ()
    rejection_reasons_truncated: bool = False


class ReplayEngine:
    """Deterministic historical replay engine backed by isolated SQLite paper trading."""

    def __init__(
        self,
        *,
        replay_config: ReplayConfig,
        paper_config: PaperTradingConfig,
        risk_engine: RiskEngine,
        dataset_root: str | Path,
        replay_root: str | Path,
        initial_balances: Mapping[str, Mapping[str, object]],
        portfolio_id: str | None = None,
        protected_db_paths: Sequence[str | Path] = (),
        fee_schedule: FeeSchedule | None = None,
        fixed_fee_rate: Decimal | None = None,
        fixed_adverse_slippage_percent: Decimal | None = None,
        max_resync_records: int = DEFAULT_MAX_RESYNC_RECORDS,
        max_retained_rejection_reasons: int = DEFAULT_MAX_RETAINED_REJECTION_REASONS,
    ) -> None:
        if max_retained_rejection_reasons < 0:
            raise ValueError("max_retained_rejection_reasons must be >= 0.")
        self._config = replay_config
        self._spec: ReplaySpec = replay_config.to_replay_spec()
        self._paper_config = paper_config
        self._risk_engine = risk_engine
        self._dataset_root = Path(dataset_root)
        self._replay_root = Path(replay_root)
        self._initial_balances = initial_balances
        self._portfolio_id = portfolio_id or f"replay-{self._spec.replay_spec_id[:16]}"
        self._protected_db_paths = tuple(protected_db_paths)
        self._fee_schedule = fee_schedule
        self._fixed_fee_rate = fixed_fee_rate
        self._fixed_adverse_slippage_percent = fixed_adverse_slippage_percent
        self._max_resync_records = max_resync_records
        self._max_retained_rejection_reasons = max_retained_rejection_reasons

    @property
    def spec(self) -> ReplaySpec:
        return self._spec

    def _matches_filter(
        self,
        env: ScheduledEnvelope,
        *,
        start_utc: datetime | None,
        end_utc: datetime | None,
    ) -> bool:
        if start_utc is not None and env.effective_ts < start_utc:
            return False
        if end_utc is not None and env.effective_ts > end_utc:
            return False
        if self._config.exchanges and env.event.exchange not in self._config.exchanges:
            return False
        if self._config.symbols and env.event.symbol not in self._config.symbols:
            return False
        return True

    def _build_source(self) -> HistoricalDatasetSource:
        return HistoricalDatasetSource(
            self._dataset_root,
            self._config.dataset_id,
            expected_manifest_sha256=self._config.dataset_manifest_sha256,
            availability_mode=self._config.availability_mode,
            limits=self._config.limits,
        )

    def _run_loop(
        self,
        *,
        run_id: str,
        paths: WorkspacePaths,
        source: HistoricalDatasetSource,
        manifest_sha256: str,
        adapter: ReplayExecutionAdapter,
        clock: SimulationClock,
        market_state: MarketStateReconstructor,
        candidate_generator: CandidateGeneratorFn,
        created_at: datetime,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        checkpoint_every_events: int | None = None,
        pause_after_events: int | None = None,
        skip_events: int = 0,
        expected_last_hash: str | None = None,
        initial_checkpoint_sequence: int = 0,
        initial_ambiguity_count: int = 0,
        initial_late_count: int = 0,
        on_event: OnEventFn | None = None,
    ) -> ReplayRunResult:
        scheduler = EventScheduler(
            availability_mode=self._config.availability_mode,
            max_reorder_buffer_events=self._config.limits.max_reorder_buffer_events,
            max_reorder_window_ms=self._config.limits.max_reorder_window_ms,
        )
        synchronizer = ExecutionSynchronizer(self._config.sync)
        ckpt_mgr = CheckpointManager(
            paths.checkpoints_dir,
            max_checkpoint_bytes=self._config.limits.max_checkpoint_bytes,
        )

        emitted_ordinal = 0
        events_processed = skip_events
        executions_attempted = 0
        executions_persisted = 0
        executions_rejected = 0
        rejection_reasons: list[str] = []
        rejection_reasons_truncated = False
        peak_scheduler_buffer = 0
        last_ckpt_path: Path | None = None
        last_ckpt_seq = initial_checkpoint_sequence
        status: ReplayStatus = "completed"
        cursor_verified = skip_events == 0
        max_seen_ts: datetime | None = None

        def _record_rejection(reasons: Sequence[str]) -> None:
            nonlocal rejection_reasons_truncated
            for r in reasons:
                if len(rejection_reasons) < self._max_retained_rejection_reasons:
                    rejection_reasons.append(r)
                else:
                    rejection_reasons_truncated = True

        def _handle_envelope(env: ScheduledEnvelope) -> bool:
            """Process one envelope; returns True if replay should pause now."""
            nonlocal emitted_ordinal, events_processed
            nonlocal executions_attempted, executions_persisted, executions_rejected
            nonlocal last_ckpt_path, last_ckpt_seq, status, cursor_verified

            emitted_ordinal += 1
            if emitted_ordinal <= skip_events:
                if emitted_ordinal == skip_events:
                    if expected_last_hash is not None and env.payload_sha256 != expected_last_hash:
                        raise CheckpointIntegrityError(
                            f"CHECKPOINT_CURSOR_HASH_MISMATCH: expected '{expected_last_hash}' "
                            f"at logical event #{emitted_ordinal}, got '{env.payload_sha256}'."
                        )
                    cursor_verified = True
                return False

            clock_now = clock.advance_to(env.effective_ts)
            market_state.apply(
                env.event,
                effective_ts=env.effective_ts,
                payload_sha256=env.payload_sha256,
            )
            events_processed += 1

            candidates = candidate_generator(env, market_state, clock_now)
            for candidate in candidates:
                executions_attempted += 1
                fresh_ctx = adapter.build_risk_context(
                    currency=self._risk_engine.policy.currency,
                    now=clock_now,
                )
                decision, exec_books = synchronizer.evaluate_candidate(
                    required_legs=candidate.required_legs,
                    market_state=market_state,
                    recalculate=candidate.recalculate,
                    risk_engine=self._risk_engine,
                    risk_context=fresh_ctx,
                    clock_now=clock_now,
                    transform_book=adapter.apply_liquidity_consumption,
                )
                if not decision.approved:
                    executions_rejected += 1
                    _record_rejection(decision.rejection_reasons)
                    continue
                # DB-first commit before advancing consumption or writing checkpoint.
                adapter.execute_if_eligible(
                    decision,
                    order_books=exec_books,
                    clock_now=clock_now,
                )
                executions_persisted += 1

            if on_event is not None:
                on_event(env, market_state, adapter, clock_now)

            should_ckpt = (
                checkpoint_every_events is not None
                and checkpoint_every_events > 0
                and events_processed % checkpoint_every_events == 0
            )
            should_pause = (
                pause_after_events is not None and events_processed >= pause_after_events
            )
            if should_ckpt or should_pause:
                last_ckpt_seq += 1
                ckpt = ReplayCheckpoint(
                    replay_spec_id=self._spec.replay_spec_id,
                    dataset_manifest_sha256=manifest_sha256,
                    availability_mode=self._config.availability_mode,
                    fidelity_tier=self._config.fidelity_tier,
                    partition_relative_path=env.partition_relative_path,
                    logical_line_index=env.logical_line_index,
                    emitted_event_count=events_processed,
                    last_event_hash=env.payload_sha256,
                    clock_now_utc=clock_now,
                    ambiguity_count=(
                        scheduler.total_ambiguity_events
                        if skip_events == 0
                        else max(scheduler.total_ambiguity_events, initial_ambiguity_count)
                    ),
                    late_dropped_events=(
                        scheduler.late_dropped_events
                        if skip_events == 0
                        else max(scheduler.late_dropped_events, initial_late_count)
                    ),
                    market_state_snapshot=market_state.export_state(),
                    consumed_liquidity=adapter.export_liquidity_consumption(),
                    next_execution_ordinal=adapter.next_execution_ordinal,
                    replay_db_entry_seq=adapter.current_entry_seq(),
                    last_persisted_execution_id=adapter.last_execution_id(),
                    persisted_execution_count=len(adapter.execution_history),
                    portfolio_state_digest=compute_portfolio_state_digest(
                        adapter.export_portfolio_state()
                    ),
                )
                last_ckpt_path = ckpt_mgr.save_atomic(ckpt, sequence=last_ckpt_seq)
                if should_pause:
                    status = "paused"
                    return True
            return False

        # Bounded incremental streaming via k-way partition merge + sliding reorder window.
        paused = False
        for env in source.verify_and_stream_merged(
            exchanges=self._config.exchanges,
            symbols=self._config.symbols,
        ):
            if not self._matches_filter(env, start_utc=start_utc, end_utc=end_utc):
                continue
            scheduler.push(env)
            if scheduler.pending_count > peak_scheduler_buffer:
                peak_scheduler_buffer = scheduler.pending_count
            if max_seen_ts is None or env.effective_ts > max_seen_ts:
                max_seen_ts = env.effective_ts

            ready = scheduler.pop_ready(max_seen_ts)
            for ready_env in ready:
                if _handle_envelope(ready_env):
                    paused = True
                    break
            if paused:
                break

        # Flush remaining tail window (strictly <= max_reorder_buffer_events) unless paused.
        if not paused:
            for tail_env in scheduler.drain():
                if _handle_envelope(tail_env):
                    paused = True
                    break

        if not cursor_verified:
            raise CheckpointIntegrityError(
                f"CHECKPOINT_CURSOR_EXCEEDED_STREAM: could not reach logical event "
                f"#{skip_events} (stream emitted {emitted_ordinal})."
            )

        final_now = clock.now() if clock.is_initialized else created_at
        final_state = adapter.snapshot(now=final_now)
        exported_state = adapter.export_portfolio_state()
        reconciled = adapter.session.reconcile().is_reconciled
        digest = compute_financial_digest(
            replay_spec_id=self._spec.replay_spec_id,
            portfolio_state=final_state,
            executions=adapter.execution_history,
            exported_state=exported_state,
            is_reconciled=reconciled,
        )

        return ReplayRunResult(
            status=status,
            replay_spec_id=self._spec.replay_spec_id,
            run_id=run_id,
            events_processed=events_processed,
            executions_attempted=executions_attempted,
            executions_persisted=executions_persisted,
            executions_rejected=executions_rejected,
            ambiguity_count=(
                scheduler.total_ambiguity_events
                if skip_events == 0
                else max(scheduler.total_ambiguity_events, initial_ambiguity_count)
            ),
            late_dropped_events=(
                scheduler.late_dropped_events
                if skip_events == 0
                else max(scheduler.late_dropped_events, initial_late_count)
            ),
            dropped_unsynced_deltas=market_state.dropped_unsynced_deltas,
            total_resync_count=market_state.total_resync_count,
            resync_records_truncated=market_state.resync_records_truncated,
            peak_scheduler_buffer=peak_scheduler_buffer,
            financial_output_digest=digest,
            db_path=paths.db_path,
            checkpoint_path=last_ckpt_path,
            last_checkpoint_sequence=last_ckpt_seq,
            rejection_reasons=tuple(rejection_reasons),
            rejection_reasons_truncated=rejection_reasons_truncated,
        )

    def run(
        self,
        *,
        run_id: str,
        candidate_generator: CandidateGeneratorFn,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        checkpoint_every_events: int | None = None,
        pause_after_events: int | None = None,
        on_event: OnEventFn | None = None,
    ) -> ReplayRunResult:
        """Execute a deterministic fresh replay run inside an isolated workspace."""
        source = self._build_source()
        verified_manifest = source.verify()

        manifest = RunManifest(
            run_id=run_id,
            replay_spec_id=self._spec.replay_spec_id,
            dataset_id=self._config.dataset_id,
            dataset_manifest_sha256=verified_manifest.manifest_sha256,
            availability_mode=self._config.availability_mode,
            fidelity_tier=self._config.fidelity_tier,
            created_at_utc=datetime.now(timezone.utc),
        )
        paths: WorkspacePaths = ReplayWorkspace.create_fresh(
            self._replay_root,
            self._spec.replay_spec_id,
            run_id,
            protected_db_paths=self._protected_db_paths,
            historical_root=self._dataset_root,
            manifest=manifest,
        )
        ReplayWorkspace.revalidate(
            paths,
            protected_db_paths=self._protected_db_paths,
            historical_root=self._dataset_root,
        )

        with DatabaseConnection(paths.db_path) as db:
            persistence = PersistenceService(db)
            created_at = start_utc or verified_manifest.start_timestamp_utc
            adapter = ReplayExecutionAdapter.start_new(
                replay_spec_id=self._spec.replay_spec_id,
                config=self._paper_config,
                persistence=persistence,
                portfolio_id=self._portfolio_id,
                initial_balances=self._initial_balances,
                created_at=created_at,
                fee_schedule=self._fee_schedule,
                fixed_fee_rate=self._fixed_fee_rate,
                fixed_adverse_slippage_percent=self._fixed_adverse_slippage_percent,
            )
            clock = SimulationClock()
            market_state = MarketStateReconstructor(
                availability_mode=self._config.availability_mode,
                l2_gap_policy=self._config.l2_gap_policy,
                max_active_symbols=self._config.limits.max_active_symbols,
                max_resync_records=self._max_resync_records,
            )
            return self._run_loop(
                run_id=run_id,
                paths=paths,
                source=source,
                manifest_sha256=verified_manifest.manifest_sha256,
                adapter=adapter,
                clock=clock,
                market_state=market_state,
                candidate_generator=candidate_generator,
                created_at=created_at,
                start_utc=start_utc,
                end_utc=end_utc,
                checkpoint_every_events=checkpoint_every_events,
                pause_after_events=pause_after_events,
                on_event=on_event,
            )

    def resume(
        self,
        *,
        run_id: str,
        checkpoint_path: str | Path,
        candidate_generator: CandidateGeneratorFn,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        checkpoint_every_events: int | None = None,
        pause_after_events: int | None = None,
        on_event: OnEventFn | None = None,
    ) -> ReplayRunResult:
        """Safely resume a paused replay run from a verified checkpoint and DB snapshot."""
        paths, _run_manifest = ReplayWorkspace.open_for_resume(
            self._replay_root,
            self._spec.replay_spec_id,
            run_id,
            protected_db_paths=self._protected_db_paths,
            historical_root=self._dataset_root,
        )
        source = self._build_source()
        verified_manifest = source.verify()
        ReplayWorkspace.revalidate(
            paths,
            protected_db_paths=self._protected_db_paths,
            historical_root=self._dataset_root,
        )

        # Recover DB first via PersistentPaperTradingSession.recover()
        with DatabaseConnection(paths.db_path) as db:
            persistence = PersistenceService(db)
            adapter = ReplayExecutionAdapter.recover(
                replay_spec_id=self._spec.replay_spec_id,
                config=self._paper_config,
                persistence=persistence,
                portfolio_id=self._portfolio_id,
                next_execution_ordinal=1,
                fee_schedule=self._fee_schedule,
                fixed_fee_rate=self._fixed_fee_rate,
                fixed_adverse_slippage_percent=self._fixed_adverse_slippage_percent,
            )
            recovered_state_digest = compute_portfolio_state_digest(adapter.export_portfolio_state())

            ckpt_mgr = CheckpointManager(
                paths.checkpoints_dir,
                max_checkpoint_bytes=self._config.limits.max_checkpoint_bytes,
            )
            ckpt: ReplayCheckpoint = ckpt_mgr.load_and_verify(
                checkpoint_path,
                expected_spec=self._spec,
                recovered_entry_seq=adapter.current_entry_seq(),
                recovered_last_execution_id=adapter.last_execution_id(),
                recovered_execution_count=len(adapter.execution_history),
                recovered_portfolio_state_digest=recovered_state_digest,
            )

            # Restore verified runtime state.
            adapter._next_execution_ordinal = ckpt.next_execution_ordinal
            adapter.restore_liquidity_consumption(ckpt.consumed_liquidity)
            clock = SimulationClock(initial_time=ckpt.clock_now_utc)
            market_state = MarketStateReconstructor(
                availability_mode=self._config.availability_mode,
                l2_gap_policy=self._config.l2_gap_policy,
                max_active_symbols=self._config.limits.max_active_symbols,
                max_resync_records=self._max_resync_records,
            )
            market_state.restore_state(ckpt.market_state_snapshot)

            # Determine checkpoint sequence number from filename if present.
            ckpt_stem = Path(checkpoint_path).stem
            ckpt_seq = 0
            if ckpt_stem.startswith("ckpt_"):
                try:
                    ckpt_seq = int(ckpt_stem[5:])
                except ValueError:
                    ckpt_seq = 0

            created_at = start_utc or verified_manifest.start_timestamp_utc
            return self._run_loop(
                run_id=run_id,
                paths=paths,
                source=source,
                manifest_sha256=verified_manifest.manifest_sha256,
                adapter=adapter,
                clock=clock,
                market_state=market_state,
                candidate_generator=candidate_generator,
                created_at=created_at,
                start_utc=start_utc,
                end_utc=end_utc,
                checkpoint_every_events=checkpoint_every_events,
                pause_after_events=pause_after_events,
                skip_events=ckpt.emitted_event_count,
                expected_last_hash=ckpt.last_event_hash,
                initial_checkpoint_sequence=ckpt_seq,
                initial_ambiguity_count=ckpt.ambiguity_count,
                initial_late_count=ckpt.late_dropped_events,
                on_event=on_event,
            )


__all__ = [
    "DEFAULT_MAX_RETAINED_REJECTION_REASONS",
    "CandidateGeneratorFn",
    "CandidateSpec",
    "OnEventFn",
    "ReplayEngine",
    "ReplayRunResult",
    "ReplayStatus",
]
