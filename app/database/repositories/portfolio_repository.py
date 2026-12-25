"""Repository for persisting and restoring portfolio metadata, balances, positions, and reservations."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from decimal import Decimal
from typing import Mapping

from app.database.connection import (
    PersistenceError,
    datetime_to_utc_text,
    decimal_to_text,
    text_to_decimal,
    text_to_utc_datetime,
)
from app.trading.portfolio import PortfolioBalance, Position


class PortfolioRepository:
    """SQLite repository for portfolio state tables."""

    def portfolio_exists(self, conn: sqlite3.Connection, portfolio_id: str) -> bool:
        row = conn.execute(
            "SELECT 1 FROM portfolios WHERE portfolio_id = ?;",
            (portfolio_id,),
        ).fetchone()
        return row is not None

    def upsert_portfolio_metadata(
        self,
        conn: sqlite3.Connection,
        *,
        portfolio_id: str,
        created_at: datetime,
        updated_at: datetime,
        entry_seq: int,
    ) -> None:
        conn.execute(
            """
            INSERT INTO portfolios (portfolio_id, created_at, updated_at, entry_seq)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(portfolio_id) DO UPDATE SET
                updated_at = excluded.updated_at,
                entry_seq = excluded.entry_seq;
            """,
            (
                portfolio_id,
                datetime_to_utc_text(created_at),
                datetime_to_utc_text(updated_at),
                int(entry_seq),
            ),
        )

    def insert_initial_balances(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
        initial_balances: Mapping[tuple[str, str], Decimal],
    ) -> None:
        try:
            for (ex, ccy), amount in initial_balances.items():
                conn.execute(
                    """
                    INSERT INTO portfolio_initial_balances (
                        portfolio_id, exchange_id, currency, amount
                    ) VALUES (?, ?, ?, ?);
                    """,
                    (portfolio_id, ex, ccy, decimal_to_text(amount)),
                )
        except sqlite3.IntegrityError as exc:
            raise PersistenceError(
                f"Integrity error persisting initial balances for '{portfolio_id}': {exc}"
            ) from exc

    def replace_balances(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
        balances: Mapping[tuple[str, str], PortfolioBalance],
    ) -> None:
        conn.execute(
            "DELETE FROM portfolio_balances WHERE portfolio_id = ?;",
            (portfolio_id,),
        )
        for (ex, ccy), bal in balances.items():
            conn.execute(
                """
                INSERT INTO portfolio_balances (
                    portfolio_id, exchange_id, currency, total, available, reserved, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    portfolio_id,
                    ex,
                    ccy,
                    decimal_to_text(bal.total),
                    decimal_to_text(bal.available),
                    decimal_to_text(bal.reserved),
                    datetime_to_utc_text(bal.updated_at),
                ),
            )

    def replace_positions(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
        positions: Mapping[tuple[str, str], Position],
    ) -> None:
        conn.execute(
            "DELETE FROM portfolio_positions WHERE portfolio_id = ?;",
            (portfolio_id,),
        )
        for (ex, sym), pos in positions.items():
            conn.execute(
                """
                INSERT INTO portfolio_positions (
                    portfolio_id, exchange_id, symbol, base_currency, quote_currency,
                    quantity, average_entry_price, cost_basis,
                    gross_quantity_acquired, total_buy_fees_base,
                    total_buy_fees_quote_equivalent, untracked_sold_quantity,
                    realized_pnl, unrealized_pnl, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    portfolio_id,
                    ex,
                    sym,
                    pos.base_currency,
                    pos.quote_currency,
                    decimal_to_text(pos.quantity),
                    decimal_to_text(pos.average_entry_price),
                    decimal_to_text(pos.cost_basis),
                    decimal_to_text(pos.gross_quantity_acquired),
                    decimal_to_text(pos.total_buy_fees_base),
                    decimal_to_text(pos.total_buy_fees_quote_equivalent),
                    decimal_to_text(pos.untracked_sold_quantity),
                    decimal_to_text(pos.realized_pnl),
                    decimal_to_text(pos.unrealized_pnl) if pos.unrealized_pnl is not None else None,
                    datetime_to_utc_text(pos.updated_at),
                ),
            )

    def replace_reservations(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
        reservations: Mapping[str, tuple[str, str, Decimal]],
    ) -> None:
        conn.execute(
            "DELETE FROM portfolio_reservations WHERE portfolio_id = ?;",
            (portfolio_id,),
        )
        for order_id, (ex, ccy, amount) in reservations.items():
            conn.execute(
                """
                INSERT INTO portfolio_reservations (
                    portfolio_id, order_id, exchange_id, currency, amount
                ) VALUES (?, ?, ?, ?, ?);
                """,
                (portfolio_id, order_id, ex, ccy, decimal_to_text(amount)),
            )

    def insert_settled_fills(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
        fill_ids: set[str] | frozenset[str],
    ) -> None:
        try:
            for fill_id in sorted(fill_ids):
                conn.execute(
                    """
                    INSERT INTO portfolio_settled_fills (portfolio_id, fill_id)
                    VALUES (?, ?);
                    """,
                    (portfolio_id, fill_id),
                )
        except sqlite3.IntegrityError as exc:
            raise PersistenceError(
                f"Duplicate or invalid settled fill for '{portfolio_id}': {exc}"
            ) from exc

    def load_portfolio_state(
        self,
        conn: sqlite3.Connection,
        portfolio_id: str,
    ) -> dict[str, object] | None:
        meta = conn.execute(
            "SELECT * FROM portfolios WHERE portfolio_id = ?;",
            (portfolio_id,),
        ).fetchone()
        if meta is None:
            return None

        init_rows = conn.execute(
            "SELECT * FROM portfolio_initial_balances WHERE portfolio_id = ?;",
            (portfolio_id,),
        ).fetchall()
        initial_balances: dict[tuple[str, str], Decimal] = {
            (str(r["exchange_id"]), str(r["currency"])): text_to_decimal(r["amount"], "initial_amount")
            for r in init_rows
        }

        bal_rows = conn.execute(
            "SELECT * FROM portfolio_balances WHERE portfolio_id = ?;",
            (portfolio_id,),
        ).fetchall()
        balances: dict[tuple[str, str], PortfolioBalance] = {
            (str(r["exchange_id"]), str(r["currency"])): PortfolioBalance(
                exchange_id=str(r["exchange_id"]),
                currency=str(r["currency"]),
                total=text_to_decimal(r["total"], "total"),
                available=text_to_decimal(r["available"], "available"),
                reserved=text_to_decimal(r["reserved"], "reserved"),
                updated_at=text_to_utc_datetime(r["updated_at"], "updated_at"),
            )
            for r in bal_rows
        }

        pos_rows = conn.execute(
            "SELECT * FROM portfolio_positions WHERE portfolio_id = ?;",
            (portfolio_id,),
        ).fetchall()
        positions: dict[tuple[str, str], Position] = {
            (str(r["exchange_id"]), str(r["symbol"])): Position(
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
            for r in pos_rows
        }

        res_rows = conn.execute(
            "SELECT * FROM portfolio_reservations WHERE portfolio_id = ?;",
            (portfolio_id,),
        ).fetchall()
        reservations: dict[str, tuple[str, str, Decimal]] = {
            str(r["order_id"]): (
                str(r["exchange_id"]),
                str(r["currency"]),
                text_to_decimal(r["amount"], "reservation_amount"),
            )
            for r in res_rows
        }

        settled_rows = conn.execute(
            "SELECT fill_id FROM portfolio_settled_fills WHERE portfolio_id = ?;",
            (portfolio_id,),
        ).fetchall()
        settled_fill_ids = {str(r["fill_id"]) for r in settled_rows}

        return {
            "portfolio_id": str(meta["portfolio_id"]),
            "created_at": text_to_utc_datetime(meta["created_at"], "created_at"),
            "updated_at": text_to_utc_datetime(meta["updated_at"], "updated_at"),
            "entry_seq": int(meta["entry_seq"]),
            "initial_balances": initial_balances,
            "balances": balances,
            "positions": positions,
            "reservations": reservations,
            "settled_fill_ids": settled_fill_ids,
        }
