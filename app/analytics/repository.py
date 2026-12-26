"""Read-only parameterized SQLite queries for ArbiX AI analytics (Milestone 7.0).

Reuses ``DatabaseConnection.read_transaction()`` so analytical queries never
acquire write locks, create tables, or modify persisted records. All numeric
values are parsed losslessly from SQLite ``TEXT`` into ``Decimal``.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from decimal import Decimal
from typing import Mapping

from app.analytics.exceptions import AnalyticsDataError
from app.analytics.metrics import compute_execution_duration_seconds
from app.analytics.models import (
    ExecutionCounts,
    ExecutionTimingRecord,
    HistoricalBalanceRecord,
    HistoricalLedgerEntryRecord,
    HistoricalPositionRecord,
)
from app.database.connection import (
    DatabaseConnection,
    PersistenceError,
    datetime_to_utc_text,
    text_to_decimal,
    text_to_utc_datetime,
)
from app.database.migrations import get_current_schema_version


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?;",
        (table_name,),
    ).fetchone()
    return row is not None


class AnalyticsRepository:
    """Read-only SQLite repository backing ``AnalyticsService``."""

    def __init__(self, db: DatabaseConnection) -> None:
        self._db = db

    def get_schema_version(self, conn: sqlite3.Connection) -> int:
        return get_current_schema_version(conn)

    def portfolio_exists(self, conn: sqlite3.Connection, portfolio_id: str) -> bool:
        if not _table_exists(conn, "portfolios"):
            return False
        row = conn.execute(
            "SELECT 1 FROM portfolios WHERE portfolio_id = ?;",
            (portfolio_id,),
        ).fetchone()
        return row is not None

    def list_portfolio_ids(self) -> list[str]:
        """Return all persisted portfolio IDs (empty list if DB is uninitialized)."""
        with self._db.read_transaction() as conn:
            if not _table_exists(conn, "portfolios"):
                return []
            rows = conn.execute(
                "SELECT portfolio_id FROM portfolios ORDER BY created_at ASC, portfolio_id ASC;"
            ).fetchall()
            return [str(r["portfolio_id"]) for r in rows]

    def get_execution_counts(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> ExecutionCounts:
        if not _table_exists(conn, "executions"):
            return ExecutionCounts()
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_executions,
                COALESCE(SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END), 0) AS completed_executions,
                COALESCE(SUM(CASE WHEN status = 'partially_executed' THEN 1 ELSE 0 END), 0) AS partially_executed_executions,
                COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_executions,
                COALESCE(SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END), 0) AS cancelled_executions,
                COALESCE(SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END), 0) AS pending_executions,
                COALESCE(SUM(CASE WHEN has_residual_exposure = 1 THEN 1 ELSE 0 END), 0) AS executions_with_residual_exposure
            FROM executions
            WHERE portfolio_id = ?;
            """,
            (portfolio_id,),
        ).fetchone()
        if row is None:
            return ExecutionCounts()
        return ExecutionCounts(
            total_executions=int(row["total_executions"]),
            completed_executions=int(row["completed_executions"]),
            partially_executed_executions=int(row["partially_executed_executions"]),
            failed_executions=int(row["failed_executions"]),
            cancelled_executions=int(row["cancelled_executions"]),
            pending_executions=int(row["pending_executions"]),
            executions_with_residual_exposure=int(row["executions_with_residual_exposure"]),
        )

    def get_order_count(self, conn: sqlite3.Connection, portfolio_id: str) -> int:
        if not _table_exists(conn, "orders"):
            return 0
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM orders WHERE portfolio_id = ?;",
            (portfolio_id,),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def get_fill_count(self, conn: sqlite3.Connection, portfolio_id: str) -> int:
        if not _table_exists(conn, "fills"):
            return 0
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM fills WHERE portfolio_id = ?;",
            (portfolio_id,),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def get_ledger_entry_count(self, conn: sqlite3.Connection, portfolio_id: str) -> int:
        if not _table_exists(conn, "ledger_entries"):
            return 0
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM ledger_entries WHERE portfolio_id = ?;",
            (portfolio_id,),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def list_execution_timings(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> list[ExecutionTimingRecord]:
        if not _table_exists(conn, "executions"):
            return []
        rows = conn.execute(
            """
            SELECT execution_id, opportunity_id, status, outcome,
                   has_residual_exposure, started_at, completed_at
            FROM executions
            WHERE portfolio_id = ?
            ORDER BY started_at ASC, execution_id ASC;
            """,
            (portfolio_id,),
        ).fetchall()
        results: list[ExecutionTimingRecord] = []
        for r in rows:
            try:
                started = text_to_utc_datetime(r["started_at"], "started_at")
                completed = (
                    text_to_utc_datetime(r["completed_at"], "completed_at")
                    if r["completed_at"] is not None
                    else None
                )
            except PersistenceError as exc:
                raise AnalyticsDataError(str(exc)) from exc
            results.append(
                ExecutionTimingRecord(
                    execution_id=str(r["execution_id"]),
                    opportunity_id=str(r["opportunity_id"]),
                    status=str(r["status"]),
                    outcome=str(r["outcome"]),
                    has_residual_exposure=bool(r["has_residual_exposure"]),
                    started_at=started,
                    completed_at=completed,
                    duration_seconds=compute_execution_duration_seconds(started, completed),
                )
            )
        return results

    def list_orders_for_analytics(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> list[dict[str, object]]:
        if not _table_exists(conn, "orders"):
            return []
        rows = conn.execute(
            """
            SELECT order_id, execution_id, exchange_id, symbol, side, requested_quantity, status
            FROM orders
            WHERE portfolio_id = ?
            ORDER BY created_at ASC, order_id ASC;
            """,
            (portfolio_id,),
        ).fetchall()
        out: list[dict[str, object]] = []
        for r in rows:
            try:
                qty = text_to_decimal(r["requested_quantity"], "requested_quantity")
            except PersistenceError as exc:
                raise AnalyticsDataError(str(exc)) from exc
            out.append(
                {
                    "order_id": str(r["order_id"]),
                    "execution_id": str(r["execution_id"]),
                    "exchange_id": str(r["exchange_id"]),
                    "symbol": str(r["symbol"]),
                    "side": str(r["side"]),
                    "requested_quantity": qty,
                    "status": str(r["status"]),
                }
            )
        return out

    def list_fills_for_analytics(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> list[dict[str, object]]:
        if not _table_exists(conn, "fills"):
            return []
        rows = conn.execute(
            """
            SELECT fill_id, order_id, execution_id, exchange_id, symbol, side,
                   filled_quantity, fill_price, fee_amount, fee_currency, filled_at
            FROM fills
            WHERE portfolio_id = ?
            ORDER BY filled_at ASC, fill_id ASC;
            """,
            (portfolio_id,),
        ).fetchall()
        out: list[dict[str, object]] = []
        for r in rows:
            try:
                filled_qty = text_to_decimal(r["filled_quantity"], "filled_quantity")
                fill_price = text_to_decimal(r["fill_price"], "fill_price")
                fee_amount = text_to_decimal(r["fee_amount"], "fee_amount")
                filled_at = text_to_utc_datetime(r["filled_at"], "filled_at")
            except PersistenceError as exc:
                raise AnalyticsDataError(str(exc)) from exc
            out.append(
                {
                    "fill_id": str(r["fill_id"]),
                    "order_id": str(r["order_id"]),
                    "execution_id": str(r["execution_id"]),
                    "exchange_id": str(r["exchange_id"]),
                    "symbol": str(r["symbol"]),
                    "side": str(r["side"]),
                    "filled_quantity": filled_qty,
                    "fill_price": fill_price,
                    "fee_amount": fee_amount,
                    "fee_currency": str(r["fee_currency"]),
                    "filled_at": filled_at,
                }
            )
        return out

    def get_initial_balances(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> dict[str, Decimal]:
        if not _table_exists(conn, "portfolio_initial_balances"):
            return {}
        rows = conn.execute(
            """
            SELECT exchange_id, currency, amount
            FROM portfolio_initial_balances
            WHERE portfolio_id = ?
            ORDER BY exchange_id ASC, currency ASC;
            """,
            (portfolio_id,),
        ).fetchall()
        out: dict[str, Decimal] = {}
        for r in rows:
            try:
                amt = text_to_decimal(r["amount"], "amount")
            except PersistenceError as exc:
                raise AnalyticsDataError(str(exc)) from exc
            out[f"{str(r['exchange_id']).lower()}:{str(r['currency']).upper()}"] = amt
        return out

    def get_current_balances(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> list[HistoricalBalanceRecord]:
        if not _table_exists(conn, "portfolio_balances"):
            return []
        rows = conn.execute(
            """
            SELECT exchange_id, currency, total, available, reserved, updated_at
            FROM portfolio_balances
            WHERE portfolio_id = ?
            ORDER BY exchange_id ASC, currency ASC;
            """,
            (portfolio_id,),
        ).fetchall()
        out: list[HistoricalBalanceRecord] = []
        for r in rows:
            try:
                out.append(
                    HistoricalBalanceRecord(
                        exchange_id=str(r["exchange_id"]),
                        currency=str(r["currency"]),
                        total=text_to_decimal(r["total"], "total"),
                        available=text_to_decimal(r["available"], "available"),
                        reserved=text_to_decimal(r["reserved"], "reserved"),
                        updated_at=text_to_utc_datetime(r["updated_at"], "updated_at"),
                    )
                )
            except PersistenceError as exc:
                raise AnalyticsDataError(str(exc)) from exc
        return out

    def get_positions(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> list[HistoricalPositionRecord]:
        if not _table_exists(conn, "portfolio_positions"):
            return []
        rows = conn.execute(
            """
            SELECT * FROM portfolio_positions
            WHERE portfolio_id = ?
            ORDER BY exchange_id ASC, symbol ASC;
            """,
            (portfolio_id,),
        ).fetchall()
        out: list[HistoricalPositionRecord] = []
        for r in rows:
            try:
                out.append(
                    HistoricalPositionRecord(
                        exchange_id=str(r["exchange_id"]),
                        symbol=str(r["symbol"]),
                        base_currency=str(r["base_currency"]),
                        quote_currency=str(r["quote_currency"]),
                        quantity=text_to_decimal(r["quantity"], "quantity"),
                        average_entry_price=text_to_decimal(r["average_entry_price"], "average_entry_price"),
                        cost_basis=text_to_decimal(r["cost_basis"], "cost_basis"),
                        gross_quantity_acquired=text_to_decimal(r["gross_quantity_acquired"], "gross_quantity_acquired"),
                        total_buy_fees_base=text_to_decimal(r["total_buy_fees_base"], "total_buy_fees_base"),
                        total_buy_fees_quote_equivalent=text_to_decimal(
                            r["total_buy_fees_quote_equivalent"], "total_buy_fees_quote_equivalent"
                        ),
                        untracked_sold_quantity=text_to_decimal(r["untracked_sold_quantity"], "untracked_sold_quantity"),
                        realized_pnl=text_to_decimal(r["realized_pnl"], "realized_pnl"),
                        unrealized_pnl=(
                            text_to_decimal(r["unrealized_pnl"], "unrealized_pnl")
                            if r["unrealized_pnl"] is not None
                            else None
                        ),
                        updated_at=text_to_utc_datetime(r["updated_at"], "updated_at"),
                    )
                )
            except PersistenceError as exc:
                raise AnalyticsDataError(str(exc)) from exc
        return out

    def get_ledger_entries(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
        *,
        entry_type: str | None = None,
        exchange_id: str | None = None,
        currency: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = None,
    ) -> list[HistoricalLedgerEntryRecord]:
        if not _table_exists(conn, "ledger_entries"):
            return []
        clauses = ["portfolio_id = ?"]
        params: list[object] = [portfolio_id]

        if entry_type is not None:
            clauses.append("entry_type = ?")
            params.append(entry_type.strip())
        if exchange_id is not None:
            clauses.append("exchange_id = ?")
            params.append(exchange_id.strip().lower())
        if currency is not None:
            clauses.append("currency = ?")
            params.append(currency.strip().upper())
        if since is not None:
            clauses.append("timestamp >= ?")
            params.append(datetime_to_utc_text(since))
        if until is not None:
            clauses.append("timestamp <= ?")
            params.append(datetime_to_utc_text(until))

        sql = f"SELECT * FROM ledger_entries WHERE {' AND '.join(clauses)} ORDER BY seq_index ASC"
        if limit is not None:
            if limit < 0:
                raise AnalyticsDataError(f"limit cannot be negative, got {limit}.")
            sql += " LIMIT ?"
            params.append(int(limit))
        sql += ";"

        rows = conn.execute(sql, tuple(params)).fetchall()
        out: list[HistoricalLedgerEntryRecord] = []
        for r in rows:
            try:
                out.append(
                    HistoricalLedgerEntryRecord(
                        entry_id=str(r["entry_id"]),
                        seq_index=int(r["seq_index"]),
                        execution_id=r["execution_id"],
                        order_id=r["order_id"],
                        fill_id=r["fill_id"],
                        exchange_id=str(r["exchange_id"]),
                        currency=str(r["currency"]),
                        entry_type=str(r["entry_type"]),
                        amount=text_to_decimal(r["amount"], "amount"),
                        timestamp=text_to_utc_datetime(r["timestamp"], "timestamp"),
                        description=str(r["description"]),
                    )
                )
            except PersistenceError as exc:
                raise AnalyticsDataError(str(exc)) from exc
        return out

    # ------------------------------------------------------------------
    # Milestone 7.3 raw read-only readers (no silent dict overwriting)
    # ------------------------------------------------------------------

    def get_portfolio_metadata(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> dict[str, object] | None:
        if not _table_exists(conn, "portfolios"):
            return None
        row = conn.execute(
            """
            SELECT portfolio_id, created_at, updated_at, entry_seq
            FROM portfolios
            WHERE portfolio_id = ?;
            """,
            (portfolio_id,),
        ).fetchone()
        if row is None:
            return None
        try:
            created_at = text_to_utc_datetime(row["created_at"], "created_at")
            updated_at = text_to_utc_datetime(row["updated_at"], "updated_at")
        except PersistenceError as exc:
            raise AnalyticsDataError(str(exc)) from exc
        return {
            "portfolio_id": str(row["portfolio_id"]),
            "created_at": created_at,
            "updated_at": updated_at,
            "entry_seq": int(row["entry_seq"]),
        }

    def list_raw_initial_balances(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> list[dict[str, object]]:
        if not _table_exists(conn, "portfolio_initial_balances"):
            return []
        rows = conn.execute(
            """
            SELECT rowid, exchange_id, currency, amount
            FROM portfolio_initial_balances
            WHERE portfolio_id = ?
            ORDER BY rowid ASC;
            """,
            (portfolio_id,),
        ).fetchall()
        out: list[dict[str, object]] = []
        for r in rows:
            try:
                amount = text_to_decimal(r["amount"], "amount")
            except PersistenceError as exc:
                raise AnalyticsDataError(
                    f"INVALID_INITIAL_BALANCE: {exc}",
                    details={"exchange_id": str(r["exchange_id"]), "currency": str(r["currency"])},
                ) from exc
            out.append(
                {
                    "rowid": int(r["rowid"]),
                    "exchange_id": str(r["exchange_id"]),
                    "currency": str(r["currency"]),
                    "amount": amount,
                }
            )
        return out

    def list_raw_current_balances(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> list[dict[str, object]]:
        if not _table_exists(conn, "portfolio_balances"):
            return []
        rows = conn.execute(
            """
            SELECT rowid, exchange_id, currency, total, available, reserved, updated_at
            FROM portfolio_balances
            WHERE portfolio_id = ?
            ORDER BY rowid ASC;
            """,
            (portfolio_id,),
        ).fetchall()
        out: list[dict[str, object]] = []
        for r in rows:
            try:
                total = text_to_decimal(r["total"], "total")
                available = text_to_decimal(r["available"], "available")
                reserved = text_to_decimal(r["reserved"], "reserved")
                updated_at = text_to_utc_datetime(r["updated_at"], "updated_at")
            except PersistenceError as exc:
                raise AnalyticsDataError(
                    f"INVALID_BALANCE_RECORD: {exc}",
                    details={"exchange_id": str(r["exchange_id"]), "currency": str(r["currency"])},
                ) from exc
            out.append(
                {
                    "rowid": int(r["rowid"]),
                    "exchange_id": str(r["exchange_id"]),
                    "currency": str(r["currency"]),
                    "total": total,
                    "available": available,
                    "reserved": reserved,
                    "updated_at": updated_at,
                }
            )
        return out

    def list_raw_reservations(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> list[dict[str, object]]:
        if not _table_exists(conn, "portfolio_reservations"):
            return []
        rows = conn.execute(
            """
            SELECT rowid, order_id, exchange_id, currency, amount
            FROM portfolio_reservations
            WHERE portfolio_id = ?
            ORDER BY rowid ASC;
            """,
            (portfolio_id,),
        ).fetchall()
        out: list[dict[str, object]] = []
        for r in rows:
            try:
                amount = text_to_decimal(r["amount"], "amount")
            except PersistenceError as exc:
                raise AnalyticsDataError(
                    f"RESERVATION_RECONCILIATION_FAILED: {exc}",
                    details={"order_ids": (str(r["order_id"]),)},
                ) from exc
            out.append(
                {
                    "rowid": int(r["rowid"]),
                    "order_id": str(r["order_id"]),
                    "exchange_id": str(r["exchange_id"]),
                    "currency": str(r["currency"]),
                    "amount": amount,
                }
            )
        return out

    def list_raw_settled_fill_ids(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> list[str]:
        if not _table_exists(conn, "portfolio_settled_fills"):
            return []
        rows = conn.execute(
            """
            SELECT fill_id
            FROM portfolio_settled_fills
            WHERE portfolio_id = ?
            ORDER BY rowid ASC;
            """,
            (portfolio_id,),
        ).fetchall()
        return [str(r["fill_id"]) for r in rows]

    def list_orders_metadata(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> list[dict[str, str]]:
        if not _table_exists(conn, "orders"):
            return []
        rows = conn.execute(
            """
            SELECT order_id, execution_id, exchange_id, symbol, side
            FROM orders
            WHERE portfolio_id = ?
            ORDER BY rowid ASC;
            """,
            (portfolio_id,),
        ).fetchall()
        return [
            {
                "order_id": str(r["order_id"]),
                "execution_id": str(r["execution_id"]),
                "exchange_id": str(r["exchange_id"]),
                "symbol": str(r["symbol"]),
                "side": str(r["side"]),
            }
            for r in rows
        ]

    def list_executions_rowid_order(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> list[tuple[int, str]]:
        if not _table_exists(conn, "executions"):
            return []
        rows = conn.execute(
            """
            SELECT rowid, execution_id
            FROM executions
            WHERE portfolio_id = ?
            ORDER BY rowid ASC;
            """,
            (portfolio_id,),
        ).fetchall()
        return [(int(r["rowid"]), str(r["execution_id"])) for r in rows]

    def list_raw_fills(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> list[dict[str, object]]:
        """Read every persisted fill independently of executions (no INNER JOIN)."""
        if not _table_exists(conn, "fills"):
            return []
        rows = conn.execute(
            """
            SELECT rowid, fill_id, order_id, execution_id, exchange_id, symbol, side,
                   filled_quantity, fill_price, fee_amount, fee_currency, filled_at
            FROM fills
            WHERE portfolio_id = ?
            ORDER BY rowid ASC;
            """,
            (portfolio_id,),
        ).fetchall()
        out: list[dict[str, object]] = []
        for r in rows:
            try:
                filled_qty = text_to_decimal(r["filled_quantity"], "filled_quantity")
                fill_price = text_to_decimal(r["fill_price"], "fill_price")
                fee_amount = text_to_decimal(r["fee_amount"], "fee_amount")
                filled_at = text_to_utc_datetime(r["filled_at"], "filled_at")
            except PersistenceError as exc:
                raise AnalyticsDataError(
                    f"INVALID_FILL: {exc}",
                    details={"fill_id": str(r["fill_id"])},
                ) from exc
            out.append(
                {
                    "rowid": int(r["rowid"]),
                    "fill_id": str(r["fill_id"]),
                    "order_id": str(r["order_id"]),
                    "execution_id": str(r["execution_id"]),
                    "exchange_id": str(r["exchange_id"]),
                    "symbol": str(r["symbol"]),
                    "side": str(r["side"]),
                    "filled_quantity": filled_qty,
                    "fill_price": fill_price,
                    "fee_amount": fee_amount,
                    "fee_currency": str(r["fee_currency"]),
                    "filled_at": filled_at,
                }
            )
        return out

