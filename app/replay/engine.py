"""Deterministic ReplayEngine orchestration loop (Milestone 10.2c).

Orchestrates:
- ``HistoricalDatasetSource`` (verified sequential gzip JSONL streaming)
- ``EventScheduler`` (deterministic multi-session ordering & bounded diagnostics)
- ``SimulationClock`` (strictly monotonic virtual UTC clock)
- ``MarketStateReconstructor`` (L2 book state machine & gap policy)
- ``ExecutionSynchronizer`` (freshness, venue-skew, execution-time risk reauthorization)
- ``ReplayExecutionAdapter`` (``PersistentPaperTradingSession`` + consumed depth)
- ``CheckpointManager`` (DB-first, checkpoint-second atomic JSON persistence)
- ``compute_financial_digest`` (canonical exact-Decimal SHA-256)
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
from app.replay.isolation import ReplayWorkspace, WorkspacePaths
from app.replay.market_state import MarketStateReconstructor
from app.replay.scheduler import EventScheduler
from app.replay.source import HistoricalDatasetSource, ScheduledEnvelope
from app.replay.sync import ExecutionSynchronizer, RecalculateFn
from app.risk.engine import RiskEngine
from app.risk.fees import FeeSchedule
from app.trading.config import PaperTradingConfig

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
    financial_output_digest: str
    db_path: Path
    checkpoint_path: Path | None = None
    last_checkpoint_sequence: int = 0
    rejection_reasons: tuple[str, ...] = ()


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
    ) -> None:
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

    @property
    def spec(self) -> ReplaySpec:
        return self._spec

    def run(
        self,
        *,
        run_id: str,
        candidate_generator: CandidateGeneratorFn,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        checkpoint_every_events: int | None = None,
        pause_after_events: int | None = None,
    ) -> ReplayRunResult:
        """Execute a deterministic fresh replay run inside an isolated workspace."""
        source = HistoricalDatasetSource(
            self._dataset_root,
            self._config.dataset_id,
            expected_manifest_sha256=self._config.dataset_manifest_sha256,
            availability_mode=self._config.availability_mode,
            limits=self._config.limits,
        )
        # Verify dataset integrity BEFORE creating any workspace or DB file.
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
        # Immediate pre-open revalidation before passing path to DatabaseConnection.
        ReplayWorkspace.revalidate(
            paths,
            protected_db_paths=self._protected_db_paths,
            historical_root=self._dataset_root,
        )

        db_conn = DatabaseConnection(paths.db_path)
        persistence = PersistenceService(db_conn)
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

        scheduler = EventScheduler(
            availability_mode=self._config.availability_mode,
            max_reorder_buffer_events=self._config.limits.max_reorder_buffer_events,
            max_reorder_window_ms=self._config.limits.max_reorder_window_ms,
        )
        clock = SimulationClock()
        market_state = MarketStateReconstructor(
            availability_mode=self._config.availability_mode,
            l2_gap_policy=self._config.l2_gap_policy,
            max_active_symbols=self._config.limits.max_active_symbols,
        )
        synchronizer = ExecutionSynchronizer(self._config.sync)
        ckpt_mgr = CheckpointManager(
            paths.checkpoints_dir,
            max_checkpoint_bytes=self._config.limits.max_checkpoint_bytes,
        )

        # Load & deterministically schedule all events within optional time window.
        for env in source.verify_and_stream():
            if start_utc is not None and env.effective_ts < start_utc:
                continue
            if end_utc is not None and env.effective_ts > end_utc:
                continue
            if self._config.exchanges and env.event.exchange not in self._config.exchanges:
                continue
            if self._config.symbols and env.event.symbol not in self._config.symbols:
                continue
            scheduler.push(env)

        ordered_envelopes = scheduler.drain()

        events_processed = 0
        executions_attempted = 0
        executions_persisted = 0
        executions_rejected = 0
        rejection_reasons: list[str] = []
        last_ckpt_path: Path | None = None
        last_ckpt_seq = 0
        status: ReplayStatus = "completed"

        for env in ordered_envelopes:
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
                    rejection_reasons.extend(decision.rejection_reasons)
                    # Fresh risk rejection: no DB mutation; continue to next candidate.
                    continue
                # DB-first commit before advancing consumption or writing checkpoint.
                adapter.execute_if_eligible(
                    decision,
                    order_books=exec_books,
                    clock_now=clock_now,
                )
                executions_persisted += 1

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
                    dataset_manifest_sha256=verified_manifest.manifest_sha256,
                    availability_mode=self._config.availability_mode,
                    fidelity_tier=self._config.fidelity_tier,
                    partition_relative_path=env.partition_relative_path,
                    logical_line_index=env.logical_line_index,
                    emitted_event_count=events_processed,
                    last_event_hash=env.payload_sha256,
                    clock_now_utc=clock_now,
                    ambiguity_count=scheduler.total_ambiguity_events,
                    late_dropped_events=scheduler.late_dropped_events,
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
                    break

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
            ambiguity_count=scheduler.total_ambiguity_events,
            late_dropped_events=scheduler.late_dropped_events,
            dropped_unsynced_deltas=market_state.dropped_unsynced_deltas,
            financial_output_digest=digest,
            db_path=paths.db_path,
            checkpoint_path=last_ckpt_path,
            last_checkpoint_sequence=last_ckpt_seq,
            rejection_reasons=tuple(rejection_reasons),
        )


__all__ = [
    "CandidateGeneratorFn",
    "CandidateSpec",
    "ReplayEngine",
    "ReplayRunResult",
    "ReplayStatus",
]
