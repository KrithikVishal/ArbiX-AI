"""Repository for persisting and loading paper executions, orders, and fills."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone

from app.database.connection import (
    IdempotencyConflictError,
    PersistenceError,
    datetime_to_utc_text,
    decimal_to_text,
    text_to_decimal,
    text_to_utc_datetime,
)
from app.risk.models import RiskAssessment
from app.trading.models import PaperExecution, PaperFill, PaperOrder


def compute_execution_payload_digest(execution: PaperExecution) -> str:
    """Compute a deterministic SHA-256 digest over an execution's canonical payload."""
    canonical = {
        "execution_id": execution.execution_id,
        "opportunity_id": execution.opportunity_id,
        "status": execution.status,
        "started_at": datetime_to_utc_text(execution.started_at),
        "completed_at": (
            datetime_to_utc_text(execution.completed_at)
            if execution.completed_at is not None
            else None
        ),
        "failure_reasons": list(execution.failure_reasons),
        "risk_assessment": json.loads(execution.risk_assessment.model_dump_json()),
        "orders": [
            {
                "order_id": o.order_id,
                "opportunity_id": o.opportunity_id,
                "exchange_id": o.exchange_id,
                "symbol": o.symbol,
                "side": o.side,
                "order_type": o.order_type,
                "requested_quantity": decimal_to_text(o.requested_quantity),
                "status": o.status,
                "created_at": datetime_to_utc_text(o.created_at),
                "updated_at": datetime_to_utc_text(o.updated_at),
            }
            for o in execution.orders
        ],
        "fills": [
            {
                "fill_id": f.fill_id,
                "order_id": f.order_id,
                "exchange_id": f.exchange_id,
                "symbol": f.symbol,
                "side": f.side,
                "filled_quantity": decimal_to_text(f.filled_quantity),
                "fill_price": decimal_to_text(f.fill_price),
                "fee_amount": decimal_to_text(f.fee_amount),
                "fee_currency": f.fee_currency,
                "filled_at": datetime_to_utc_text(f.filled_at),
            }
            for f in execution.fills
        ],
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ExecutionRepository:
    """SQLite repository for ``executions``, ``orders``, and ``fills``."""

    def get_payload_digest(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
        execution_id: str,
    ) -> str | None:
        row = conn.execute(
            """
            SELECT payload_digest FROM executions
            WHERE portfolio_id = ? AND execution_id = ?;
            """,
            (portfolio_id, execution_id),
        ).fetchone()
        return str(row["payload_digest"]) if row is not None else None

    def insert_execution(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
        execution: PaperExecution,
        *,
        payload_digest: str | None = None,
        created_at: datetime | None = None,
    ) -> None:
        digest = payload_digest or compute_execution_payload_digest(execution)
        existing = self.get_payload_digest(conn, portfolio_id, execution.execution_id)
        if existing is not None:
            if existing != digest:
                raise IdempotencyConflictError(
                    f"IDEMPOTENCY_CONFLICT: execution_id '{execution.execution_id}' already "
                    f"exists in portfolio '{portfolio_id}' with a different payload."
                )
            return

        created_ts = datetime_to_utc_text(created_at or execution.started_at or datetime.now(timezone.utc))
        try:
            conn.execute(
                """
                INSERT INTO executions (
                    portfolio_id, execution_id, opportunity_id, status, outcome,
                    has_residual_exposure, started_at, completed_at,
                    failure_reasons_json, risk_assessment_json, payload_digest, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    portfolio_id,
                    execution.execution_id,
                    execution.opportunity_id,
                    execution.status,
                    execution.execution_outcome,
                    1 if execution.has_residual_exposure else 0,
                    datetime_to_utc_text(execution.started_at),
                    (
                        datetime_to_utc_text(execution.completed_at)
                        if execution.completed_at is not None
                        else None
                    ),
                    json.dumps(list(execution.failure_reasons)),
                    execution.risk_assessment.model_dump_json(),
                    digest,
                    created_ts,
                ),
            )
            for order in execution.orders:
                conn.execute(
                    """
                    INSERT INTO orders (
                        order_id, portfolio_id, execution_id, opportunity_id,
                        exchange_id, symbol, side, order_type, requested_quantity,
                        status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        order.order_id,
                        portfolio_id,
                        execution.execution_id,
                        order.opportunity_id,
                        order.exchange_id,
                        order.symbol,
                        order.side,
                        order.order_type,
                        decimal_to_text(order.requested_quantity),
                        order.status,
                        datetime_to_utc_text(order.created_at),
                        datetime_to_utc_text(order.updated_at),
                    ),
                )
            for fill in execution.fills:
                conn.execute(
                    """
                    INSERT INTO fills (
                        portfolio_id, fill_id, order_id, execution_id,
                        exchange_id, symbol, side, filled_quantity, fill_price,
                        fee_amount, fee_currency, filled_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        portfolio_id,
                        fill.fill_id,
                        fill.order_id,
                        execution.execution_id,
                        fill.exchange_id,
                        fill.symbol,
                        fill.side,
                        decimal_to_text(fill.filled_quantity),
                        decimal_to_text(fill.fill_price),
                        decimal_to_text(fill.fee_amount),
                        fill.fee_currency,
                        datetime_to_utc_text(fill.filled_at),
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise PersistenceError(
                f"Database integrity error persisting execution '{execution.execution_id}': {exc}"
            ) from exc

    def _row_to_execution(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
        row: sqlite3.Row,
    ) -> PaperExecution:
        execution_id = str(row["execution_id"])
        order_rows = conn.execute(
            """
            SELECT * FROM orders
            WHERE portfolio_id = ? AND execution_id = ?
            ORDER BY rowid ASC;
            """,
            (portfolio_id, execution_id),
        ).fetchall()
        fill_rows = conn.execute(
            """
            SELECT * FROM fills
            WHERE portfolio_id = ? AND execution_id = ?
            ORDER BY rowid ASC;
            """,
            (portfolio_id, execution_id),
        ).fetchall()

        orders = tuple(
            PaperOrder(
                order_id=str(o["order_id"]),
                opportunity_id=str(o["opportunity_id"]),
                exchange_id=str(o["exchange_id"]),
                symbol=str(o["symbol"]),
                side=str(o["side"]),  # type: ignore[arg-type]
                order_type=str(o["order_type"]),  # type: ignore[arg-type]
                requested_quantity=text_to_decimal(o["requested_quantity"], "requested_quantity"),
                status=str(o["status"]),  # type: ignore[arg-type]
                created_at=text_to_utc_datetime(o["created_at"], "created_at"),
                updated_at=text_to_utc_datetime(o["updated_at"], "updated_at"),
            )
            for o in order_rows
        )
        fills = tuple(
            PaperFill(
                fill_id=str(f["fill_id"]),
                order_id=str(f["order_id"]),
                exchange_id=str(f["exchange_id"]),
                symbol=str(f["symbol"]),
                side=str(f["side"]),  # type: ignore[arg-type]
                filled_quantity=text_to_decimal(f["filled_quantity"], "filled_quantity"),
                fill_price=text_to_decimal(f["fill_price"], "fill_price"),
                fee_amount=text_to_decimal(f["fee_amount"], "fee_amount"),
                fee_currency=str(f["fee_currency"]),
                filled_at=text_to_utc_datetime(f["filled_at"], "filled_at"),
            )
            for f in fill_rows
        )
        completed_at = (
            text_to_utc_datetime(row["completed_at"], "completed_at")
            if row["completed_at"] is not None
            else None
        )
        return PaperExecution(
            execution_id=execution_id,
            opportunity_id=str(row["opportunity_id"]),
            risk_assessment=RiskAssessment.model_validate_json(str(row["risk_assessment_json"])),
            orders=orders,
            fills=fills,
            status=str(row["status"]),  # type: ignore[arg-type]
            started_at=text_to_utc_datetime(row["started_at"], "started_at"),
            completed_at=completed_at,
            failure_reasons=tuple(json.loads(str(row["failure_reasons_json"]))),
        )

    def get_execution(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
        execution_id: str,
    ) -> PaperExecution | None:
        row = conn.execute(
            """
            SELECT * FROM executions
            WHERE portfolio_id = ? AND execution_id = ?;
            """,
            (portfolio_id, execution_id),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_execution(conn, portfolio_id, row)

    def list_executions(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> list[PaperExecution]:
        rows = conn.execute(
            """
            SELECT * FROM executions
            WHERE portfolio_id = ?
            ORDER BY rowid ASC;
            """,
            (portfolio_id,),
        ).fetchall()
        return [self._row_to_execution(conn, portfolio_id, row) for row in rows]
