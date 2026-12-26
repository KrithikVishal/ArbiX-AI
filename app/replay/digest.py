"""Canonical financial-output digest for deterministic replay verification (Milestone 10.2c).

Never hashes binary SQLite files (whose change counters, WAL frames, and page padding
vary across identical runs). Excludes ``run_id``, wall-clock runtime timestamps, host
paths, RSS, and diagnostic strings.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from decimal import Decimal

from app.replay.exceptions import DeterminismMismatchError
from app.trading.models import PaperExecution
from app.trading.portfolio import PortfolioState


def _canonicalize(value: object) -> object:
    if hasattr(value, "model_dump"):
        return _canonicalize(value.model_dump(mode="json"))
    if isinstance(value, Decimal):
        normalized = value.normalize()
        return "0" if normalized == Decimal("0") else format(normalized, "f")
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, dict):
        return {str(k): _canonicalize(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (set, frozenset)):
        return sorted((_canonicalize(item) for item in value), key=str)
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    return value


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        _canonicalize(payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_portfolio_state_digest(exported_state: dict[str, object]) -> str:
    """Compute canonical SHA-256 over ``PortfolioLedger.export_internal_state()``."""
    return _canonical_sha256(exported_state)


def compute_financial_digest(
    *,
    replay_spec_id: str,
    portfolio_state: PortfolioState,
    executions: Sequence[PaperExecution] = (),
    exported_state: dict[str, object] | None = None,
    is_reconciled: bool = True,
) -> str:
    """Compute canonical exact-Decimal SHA-256 over replay financial outputs."""
    balances = [
        {
            "exchange_id": b.exchange_id,
            "currency": b.currency,
            "total": b.total,
            "available": b.available,
            "reserved": b.reserved,
        }
        for b in sorted(portfolio_state.balances.values(), key=lambda x: (x.exchange_id, x.currency))
    ]
    total_equity = {
        k: portfolio_state.total_equity[k] for k in sorted(portfolio_state.total_equity)
    }
    realized_pnl = {
        k: portfolio_state.realized_pnl[k] for k in sorted(portfolio_state.realized_pnl)
    }
    exec_records = [
        {
            "execution_id": ex.execution_id,
            "opportunity_id": ex.opportunity_id,
            "status": ex.status,
            "orders": [
                {
                    "order_id": o.order_id,
                    "exchange_id": o.exchange_id,
                    "symbol": o.symbol,
                    "side": o.side,
                    "requested_quantity": o.requested_quantity,
                    "status": o.status,
                }
                for o in ex.orders
            ],
            "fills": [
                {
                    "fill_id": f.fill_id,
                    "order_id": f.order_id,
                    "exchange_id": f.exchange_id,
                    "symbol": f.symbol,
                    "side": f.side,
                    "filled_quantity": f.filled_quantity,
                    "fill_price": f.fill_price,
                    "fee_amount": f.fee_amount,
                    "fee_currency": f.fee_currency,
                }
                for f in ex.fills
            ],
        }
        for ex in executions
    ]
    payload: dict[str, object] = {
        "replay_spec_id": replay_spec_id,
        "balances": balances,
        "total_equity": total_equity,
        "realized_pnl": realized_pnl,
        "is_reconciled": is_reconciled,
        "executions": exec_records,
    }
    if exported_state is not None:
        payload["settled_fill_ids"] = sorted(
            str(fid) for fid in (exported_state.get("settled_fill_ids") or ())  # type: ignore[union-attr]
        )
    return _canonical_sha256(payload)


def verify_determinism(
    digest_a: str,
    digest_b: str,
    *,
    replay_spec_id: str,
) -> None:
    """Raise ``DeterminismMismatchError`` if two runs with one spec diverge."""
    if digest_a != digest_b:
        raise DeterminismMismatchError(
            f"DETERMINISM_MISMATCH: replay_spec_id '{replay_spec_id}' produced "
            f"divergent digests: '{digest_a}' vs '{digest_b}'."
        )


__all__ = [
    "compute_financial_digest",
    "compute_portfolio_state_digest",
    "verify_determinism",
]
