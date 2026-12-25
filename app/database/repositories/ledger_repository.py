"""Repository for persisting and loading immutable portfolio ledger entries."""

from __future__ import annotations

import sqlite3
from typing import Sequence

from app.database.connection import (
    PersistenceError,
    datetime_to_utc_text,
    decimal_to_text,
    text_to_decimal,
    text_to_utc_datetime,
)
from app.trading.portfolio import PortfolioLedgerEntry


class LedgerRepository:
    """SQLite repository for ``ledger_entries``."""

    def insert_entries(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
        entries: Sequence[PortfolioLedgerEntry],
        *,
        start_seq_index: int = 0,
    ) -> None:
        try:
            for offset, entry in enumerate(entries):
                conn.execute(
                    """
                    INSERT INTO ledger_entries (
                        entry_id, portfolio_id, seq_index, execution_id, order_id,
                        fill_id, exchange_id, currency, entry_type, amount,
                        timestamp, description
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        entry.entry_id,
                        portfolio_id,
                        start_seq_index + offset,
                        entry.execution_id,
                        entry.order_id,
                        entry.fill_id,
                        entry.exchange_id,
                        entry.currency,
                        entry.entry_type,
                        decimal_to_text(entry.amount),
                        datetime_to_utc_text(entry.timestamp),
                        entry.description,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise PersistenceError(
                f"Database integrity error inserting ledger entries for '{portfolio_id}': {exc}"
            ) from exc

    def list_entries(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> list[PortfolioLedgerEntry]:
        rows = conn.execute(
            """
            SELECT * FROM ledger_entries
            WHERE portfolio_id = ?
            ORDER BY seq_index ASC;
            """,
            (portfolio_id,),
        ).fetchall()
        return [
            PortfolioLedgerEntry(
                entry_id=str(row["entry_id"]),
                execution_id=row["execution_id"],
                order_id=row["order_id"],
                fill_id=row["fill_id"],
                exchange_id=str(row["exchange_id"]),
                currency=str(row["currency"]),
                entry_type=str(row["entry_type"]),  # type: ignore[arg-type]
                amount=text_to_decimal(row["amount"], "amount"),
                timestamp=text_to_utc_datetime(row["timestamp"], "timestamp"),
                description=str(row["description"]),
            )
            for row in rows
        ]
