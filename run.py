"""ArbiX AI — Entry point (Milestones 1, 2 & 3).

Modes:
- Default: validate configuration and display the active paper-trading setup.
- ``--collect``: run a single public market-data collection cycle and save
  the validated snapshot locally under ``data/snapshots/``.
- ``--scan-triangular``: load a stored snapshot, discover triangular cycles,
  evaluate profitability, and print a structured report.

No cross-exchange arbitrage, real trading, execution engine, dashboard, or AI
features are implemented yet.
"""

from __future__ import annotations

import argparse
import sys
from decimal import Decimal
from pathlib import Path
from typing import Sequence

from app import __version__
from app.config import get_settings
from app.data.collector import DEFAULT_SYMBOLS, DEFAULT_TRIANGULAR_SYMBOLS, MarketDataCollector
from app.data.storage import DEFAULT_SNAPSHOT_DIR, SnapshotStorage
from app.data.validator import MarketDataValidator
from app.exchanges.factory import ExchangeFactory
from app.logging_config import configure_logging
from app.risk.fees import FeeSchedule
from app.strategies.triangular import TriangularArbitrageEngine


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ArbiX AI (paper trading only)")
    parser.add_argument(
        "--collect",
        action="store_true",
        help="Run a single public market-data collection cycle and save a snapshot.",
    )
    parser.add_argument(
        "--scan-triangular",
        action="store_true",
        help="Load a stored snapshot and evaluate triangular arbitrage cycles.",
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=None,
        help="Explicit snapshot JSON path for --scan-triangular (defaults to latest).",
    )
    parser.add_argument(
        "--start-asset",
        default="USDT",
        help="Starting/ending asset for triangular cycle scan (default: USDT).",
    )
    parser.add_argument(
        "--investment",
        default="100",
        help="Initial investment amount in start-asset units (default: 100).",
    )
    parser.add_argument(
        "--fee-rate",
        default="0.001",
        help="Default taker fee fraction per leg for CLI scan (default: 0.001 = 0.10%%).",
    )
    parser.add_argument(
        "--max-timestamp-skew",
        type=float,
        default=5.0,
        help="Max allowed timestamp spread across a cycle's order books in seconds.",
    )
    parser.add_argument(
        "--exchanges",
        nargs="+",
        default=("binance", "kraken"),
        help="Exchange names to collect public data from (default: binance kraken).",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Custom trading pairs to fetch (overrides default universe).",
    )
    parser.add_argument(
        "--triangular-universe",
        action="store_true",
        help=(
            "Use the default triangular market universe "
            f"({', '.join(DEFAULT_TRIANGULAR_SYMBOLS)}) instead of BTC/USDT + ETH/USDT."
        ),
    )
    parser.add_argument(
        "--discover-markets",
        action="store_true",
        help="Load exchange spot markets once to skip unsupported symbols per exchange.",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=DEFAULT_SNAPSHOT_DIR,
        help="Directory to store JSON market-data snapshots.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=Path("logs") / "arbix_ai.log",
        help="Structured JSON log file path.",
    )
    parser.add_argument(
        "--order-book-limit",
        type=int,
        default=20,
        help="Order book depth limit per side (default: 20).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    settings = get_settings()
    factory = ExchangeFactory()

    if args.collect:
        if args.symbols is not None:
            selected_symbols: Sequence[str] = args.symbols
        elif args.triangular_universe:
            selected_symbols = DEFAULT_TRIANGULAR_SYMBOLS
        else:
            selected_symbols = DEFAULT_SYMBOLS

        logger = configure_logging(log_file=args.log_file)
        collector = MarketDataCollector.from_settings(
            settings,
            exchange_names=args.exchanges,
            factory=factory,
            symbols=selected_symbols,
            order_book_limit=args.order_book_limit,
            filter_by_exchange_markets=True,
            discover_markets=args.discover_markets,
            logger=logger,
        )
        try:
            snapshot = collector.collect_once()
        finally:
            collector.close()

        storage = SnapshotStorage(args.snapshot_dir)
        saved_path = storage.save_snapshot(snapshot)

        print(f"Snapshot saved        : {saved_path}")
        print(f"Symbols requested     : {', '.join(selected_symbols)}")
        print(f"Valid tickers         : {len(snapshot.tickers)}")
        print(f"Valid order books     : {len(snapshot.order_books)}")
        print(f"Errors recorded       : {len(snapshot.errors)}")
        return 0

    if args.scan_triangular:
        logger = configure_logging(log_file=args.log_file)
        storage = SnapshotStorage(args.snapshot_dir)
        try:
            if args.snapshot is not None:
                snapshot_path = args.snapshot
                snapshot = storage.load_snapshot(snapshot_path)
            else:
                snapshot_path, snapshot = storage.load_latest_snapshot()
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        fee_schedule = FeeSchedule(default_taker_fee=Decimal(str(args.fee_rate)))
        engine = TriangularArbitrageEngine(
            fee_schedule=fee_schedule,
            validator=MarketDataValidator(max_age_seconds=settings.MAX_MARKET_DATA_AGE_SECONDS),
            min_profit_percent=settings.MIN_PROFIT_PERCENT,
            max_timestamp_skew_seconds=args.max_timestamp_skew,
            logger=logger,
        )
        opportunities = engine.scan_snapshot(
            snapshot,
            start_asset=args.start_asset,
            initial_investment=Decimal(str(args.investment)),
        )

        print(f"Snapshot loaded       : {snapshot_path}")
        print(f"Cycles evaluated      : {len(opportunities)}")
        print(
            "Mathematically profit : "
            f"{sum(1 for o in opportunities if o.is_mathematically_profitable)}"
        )
        print(
            "Execution eligible    : "
            f"{sum(1 for o in opportunities if o.execution_eligibility == 'eligible')}"
        )
        print(
            "Unverified (no meta)  : "
            f"{sum(1 for o in opportunities if o.execution_eligibility == 'unverified')}"
        )
        print(f"Taker fee rate/leg    : {args.fee_rate}")
        print(f"Min profit (%)        : {settings.MIN_PROFIT_PERCENT}")
        print("-" * 72)
        if not opportunities:
            print("No valid triangular cycles found in snapshot.")
            return 0
        for opp in opportunities:
            math_status = "MATH_PROFIT" if opp.is_mathematically_profitable else "NOT_PROFITABLE"
            net_ret = (
                f"{opp.net_return_percent:.4f}%"
                if opp.net_return_percent is not None
                else "N/A"
            )
            net_prof = (
                f"{opp.net_profit:.8f} {opp.start_asset}"
                if opp.net_profit is not None
                else "N/A"
            )
            print(
                f"[{opp.execution_eligibility.upper()}] [{math_status}] "
                f"{opp.exchange} | {opp.path} | net={net_prof} ({net_ret}) | "
                f"constraints={opp.constraints_status} | residuals={len(opp.residual_balances)}"
            )
            for reason in opp.rejection_reasons:
                print(f"    reason: {reason}")
        return 0

    print(f"{settings.APP_NAME} v{__version__}")
    print(f"Environment           : {settings.ENVIRONMENT}")
    print(f"Trading mode          : {settings.TRADING_MODE} (PAPER ONLY ENFORCED)")
    print(f"Initial balance (INR) : {settings.INITIAL_BALANCE_INR}")
    print(f"Database URL          : {settings.DATABASE_URL}")
    print(f"AI analyst enabled    : {settings.ENABLE_AI_ANALYST}")
    print(f"Min profit (%)        : {settings.MIN_PROFIT_PERCENT}")
    print(f"Max trade (%)         : {settings.MAX_TRADE_PERCENT}")
    print(f"Max daily loss (%)    : {settings.MAX_DAILY_LOSS_PERCENT}")
    print(f"Max data age (s)      : {settings.MAX_MARKET_DATA_AGE_SECONDS}")
    print(f"Registered exchanges  : {', '.join(factory.supported_exchanges())}")
    print("Note: Exchange connectivity from India must be verified independently.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
