"""SQLite schema DDL (version 1) for durable ArbiX AI paper-trading persistence.

All financial values (amounts, quantities, prices, fees, P&L, cost basis) are
stored strictly as TEXT to guarantee lossless Decimal round-trips.
"""

from __future__ import annotations

SCHEMA_VERSION_1 = 1

SCHEMA_V1_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version INTEGER PRIMARY KEY,
        description TEXT NOT NULL,
        applied_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS portfolios (
        portfolio_id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        entry_seq INTEGER NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS portfolio_initial_balances (
        portfolio_id TEXT NOT NULL,
        exchange_id TEXT NOT NULL,
        currency TEXT NOT NULL,
        amount TEXT NOT NULL,
        PRIMARY KEY (portfolio_id, exchange_id, currency),
        FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id) ON DELETE RESTRICT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS portfolio_balances (
        portfolio_id TEXT NOT NULL,
        exchange_id TEXT NOT NULL,
        currency TEXT NOT NULL,
        total TEXT NOT NULL,
        available TEXT NOT NULL,
        reserved TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (portfolio_id, exchange_id, currency),
        FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id) ON DELETE RESTRICT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS portfolio_positions (
        portfolio_id TEXT NOT NULL,
        exchange_id TEXT NOT NULL,
        symbol TEXT NOT NULL,
        base_currency TEXT NOT NULL,
        quote_currency TEXT NOT NULL,
        quantity TEXT NOT NULL,
        average_entry_price TEXT NOT NULL,
        cost_basis TEXT NOT NULL,
        gross_quantity_acquired TEXT NOT NULL,
        total_buy_fees_base TEXT NOT NULL,
        total_buy_fees_quote_equivalent TEXT NOT NULL,
        untracked_sold_quantity TEXT NOT NULL,
        realized_pnl TEXT NOT NULL,
        unrealized_pnl TEXT,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (portfolio_id, exchange_id, symbol),
        FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id) ON DELETE RESTRICT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS portfolio_reservations (
        portfolio_id TEXT NOT NULL,
        order_id TEXT NOT NULL,
        exchange_id TEXT NOT NULL,
        currency TEXT NOT NULL,
        amount TEXT NOT NULL,
        PRIMARY KEY (portfolio_id, order_id),
        FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id) ON DELETE RESTRICT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS portfolio_settled_fills (
        portfolio_id TEXT NOT NULL,
        fill_id TEXT NOT NULL,
        PRIMARY KEY (portfolio_id, fill_id),
        FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id) ON DELETE RESTRICT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS executions (
        portfolio_id TEXT NOT NULL,
        execution_id TEXT NOT NULL,
        opportunity_id TEXT NOT NULL,
        status TEXT NOT NULL,
        outcome TEXT NOT NULL,
        has_residual_exposure INTEGER NOT NULL,
        started_at TEXT NOT NULL,
        completed_at TEXT,
        failure_reasons_json TEXT NOT NULL,
        risk_assessment_json TEXT NOT NULL,
        payload_digest TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (portfolio_id, execution_id),
        FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id) ON DELETE RESTRICT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS orders (
        order_id TEXT PRIMARY KEY,
        portfolio_id TEXT NOT NULL,
        execution_id TEXT NOT NULL,
        opportunity_id TEXT NOT NULL,
        exchange_id TEXT NOT NULL,
        symbol TEXT NOT NULL,
        side TEXT NOT NULL,
        order_type TEXT NOT NULL,
        requested_quantity TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (portfolio_id, execution_id)
            REFERENCES executions(portfolio_id, execution_id) ON DELETE RESTRICT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS fills (
        portfolio_id TEXT NOT NULL,
        fill_id TEXT NOT NULL,
        order_id TEXT NOT NULL,
        execution_id TEXT NOT NULL,
        exchange_id TEXT NOT NULL,
        symbol TEXT NOT NULL,
        side TEXT NOT NULL,
        filled_quantity TEXT NOT NULL,
        fill_price TEXT NOT NULL,
        fee_amount TEXT NOT NULL,
        fee_currency TEXT NOT NULL,
        filled_at TEXT NOT NULL,
        PRIMARY KEY (portfolio_id, fill_id),
        FOREIGN KEY (order_id) REFERENCES orders(order_id) ON DELETE RESTRICT,
        FOREIGN KEY (portfolio_id, execution_id)
            REFERENCES executions(portfolio_id, execution_id) ON DELETE RESTRICT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS ledger_entries (
        entry_id TEXT PRIMARY KEY,
        portfolio_id TEXT NOT NULL,
        seq_index INTEGER NOT NULL,
        execution_id TEXT,
        order_id TEXT,
        fill_id TEXT,
        exchange_id TEXT NOT NULL,
        currency TEXT NOT NULL,
        entry_type TEXT NOT NULL,
        amount TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        description TEXT NOT NULL,
        FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id) ON DELETE RESTRICT
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_orders_execution ON orders(portfolio_id, execution_id);",
    "CREATE INDEX IF NOT EXISTS idx_fills_execution ON fills(portfolio_id, execution_id);",
    "CREATE INDEX IF NOT EXISTS idx_fills_order ON fills(order_id);",
    "CREATE INDEX IF NOT EXISTS idx_ledger_portfolio_seq ON ledger_entries(portfolio_id, seq_index);",
    "CREATE INDEX IF NOT EXISTS idx_ledger_execution ON ledger_entries(portfolio_id, execution_id);",
)
