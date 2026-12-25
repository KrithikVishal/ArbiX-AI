"""ArbiX AI — Entry point (Milestones 1–5.1).

Modes:
- Default: validate configuration and display the active paper-trading setup.
- ``--collect``: run a single public market-data collection cycle and save
  the validated snapshot locally under ``data/snapshots/``. When collecting
  from two or more exchanges, positive spot-market verification is enforced.
- ``--scan-triangular``: load a stored snapshot, discover triangular cycles,
  evaluate profitability, and optionally attach pre-trade risk assessments.
- ``--scan-cross-exchange``: load a stored snapshot, evaluate both directions
  for positively verified common spot pairs across pairs of exchanges,
  optionally attach pre-trade risk assessments, save results atomically under
  ``data/scans/``, and print a ranked report.

Note: Risk evaluation is a separate pre-trade approval gate, NOT trade execution.
No real trading, execution engine, wallets, dashboard, or AI features are
implemented yet.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Sequence

from pydantic import ValidationError

from app import __version__
from app.config import get_settings
from app.data.collector import DEFAULT_SYMBOLS, DEFAULT_TRIANGULAR_SYMBOLS, MarketDataCollector
from app.data.storage import DEFAULT_SNAPSHOT_DIR, SnapshotStorage
from app.data.validator import MarketDataValidator
from app.exchanges.factory import ExchangeFactory
from app.logging_config import configure_logging
from app.risk.engine import RiskEngine
from app.risk.fees import FeeSchedule
from app.risk.integration import evaluate_opportunities
from app.risk.models import RiskContext
from app.risk.policy import RiskPolicy
from app.risk.portfolio import PortfolioRiskEngine
from app.strategies.cross_exchange import CrossExchangeArbitrageEngine
from app.strategies.triangular import TriangularArbitrageEngine

DEFAULT_SCAN_DIR = Path("data") / "scans"


def _save_json_atomic(target_path: Path, payload: object) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent),
        prefix=".tmp_",
        suffix=".json",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(serialized)
        os.replace(tmp_name, target_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target_path


def _parse_fee_decimal(raw_rate: str, label: str) -> Decimal:
    try:
        rate = Decimal(raw_rate.strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid {label} '{raw_rate}': must be a decimal number.") from exc
    if not rate.is_finite():
        raise ValueError(f"Invalid {label} '{raw_rate}': must be finite.")
    if rate < Decimal("0") or rate >= Decimal("1"):
        raise ValueError(f"Invalid {label} '{raw_rate}': must be in range [0, 1).")
    return rate


def _parse_finite_decimal_arg(raw_value: str, flag_name: str) -> Decimal:
    try:
        dec = Decimal(raw_value.strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid {flag_name} value '{raw_value}': must be a decimal number.") from exc
    if not dec.is_finite():
        raise ValueError(f"Invalid {flag_name} value '{raw_value}': must be finite.")
    return dec


def _parse_exchange_fees(entries: Sequence[str]) -> dict[str, Decimal]:
    """Parse repeatable ``--exchange-fee EXCHANGE=RATE`` CLI entries."""
    parsed: dict[str, Decimal] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(
                f"Malformed --exchange-fee entry '{entry}'. Expected EXCHANGE=RATE (e.g., binance=0.001)."
            )
        raw_ex, raw_rate = entry.split("=", 1)
        ex = raw_ex.strip().lower()
        if not ex:
            raise ValueError(f"Empty exchange name in --exchange-fee entry '{entry}'.")
        if ex in parsed:
            raise ValueError(f"Duplicate --exchange-fee definition for exchange '{ex}'.")
        parsed[ex] = _parse_fee_decimal(raw_rate, f"fee rate for '{ex}'")
    return parsed


def _build_fee_schedule(
    exchange_fee_entries: Sequence[str],
    fallback_fee_rate: str | None,
) -> FeeSchedule:
    exchange_fees = _parse_exchange_fees(exchange_fee_entries)
    default_fee = (
        _parse_fee_decimal(fallback_fee_rate, "fallback --fee-rate")
        if fallback_fee_rate is not None
        else None
    )
    return FeeSchedule(
        exchange_taker_fees=exchange_fees,
        default_taker_fee=default_fee,
    )


def _resolve_risk_components(
    args: argparse.Namespace,
) -> tuple[RiskEngine, RiskContext] | None:
    """Build RiskEngine and RiskContext when any risk flag is supplied.

    Returns ``None`` when risk evaluation is not requested.
    Raises ``ValueError`` with clear details if requested but incomplete or invalid.
    """
    required_flags: list[tuple[str, str | None]] = [
        ("--risk-currency", args.risk_currency),
        ("--max-trade-notional", args.max_trade_notional),
        ("--max-daily-loss", args.max_daily_loss),
        ("--max-open-exposure", args.max_open_exposure),
        ("--risk-min-net-profit", args.risk_min_net_profit),
        ("--risk-min-net-return-percent", args.risk_min_net_return_percent),
        ("--daily-pnl", args.daily_pnl),
        ("--open-exposure", args.open_exposure),
    ]
    requested = (
        bool(args.enable_risk_check)
        or bool(args.enable_portfolio_risk)
        or any(val is not None for _flag, val in required_flags)
    )
    if not requested:
        return None

    missing = [flag for flag, val in required_flags if val is None]
    if missing:
        raise ValueError(
            "Risk evaluation requested, but required argument(s) are missing: "
            f"{', '.join(missing)}. No permissive defaults or implicit zeros are assumed."
        )

    try:
        policy = RiskPolicy(
            currency=args.risk_currency,
            max_trade_notional=_parse_finite_decimal_arg(
                args.max_trade_notional, "--max-trade-notional"
            ),
            max_daily_loss=_parse_finite_decimal_arg(args.max_daily_loss, "--max-daily-loss"),
            max_open_exposure=_parse_finite_decimal_arg(
                args.max_open_exposure, "--max-open-exposure"
            ),
            min_net_profit=_parse_finite_decimal_arg(
                args.risk_min_net_profit, "--risk-min-net-profit"
            ),
            min_net_return_percent=_parse_finite_decimal_arg(
                args.risk_min_net_return_percent, "--risk-min-net-return-percent"
            ),
        )
        context = RiskContext(
            currency=args.risk_currency,
            daily_pnl=_parse_finite_decimal_arg(args.daily_pnl, "--daily-pnl"),
            open_exposure=_parse_finite_decimal_arg(args.open_exposure, "--open-exposure"),
        )
    except ValidationError as exc:
        raise ValueError(f"Invalid risk configuration: {exc}") from exc

    return RiskEngine(policy), context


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
        "--scan-cross-exchange",
        action="store_true",
        help="Load a stored snapshot and evaluate cross-exchange spot arbitrage.",
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=None,
        help="Explicit snapshot JSON path for scan modes (defaults to latest).",
    )
    parser.add_argument(
        "--start-asset",
        default="USDT",
        help="Starting/ending asset for triangular cycle scan (default: USDT).",
    )
    parser.add_argument(
        "--investment",
        default="100",
        help="Initial quote/start-asset investment amount for scans (default: 100).",
    )
    parser.add_argument(
        "--exchange-fee",
        action="append",
        default=[],
        metavar="EXCHANGE=RATE",
        help="Per-exchange taker fee fraction (repeatable, e.g. --exchange-fee binance=0.001).",
    )
    parser.add_argument(
        "--fee-rate",
        default=None,
        help=(
            "Optional explicit fallback taker fee fraction per leg for exchanges "
            "without --exchange-fee (e.g., 0.001 = 0.10%%)."
        ),
    )
    parser.add_argument(
        "--min-net-profit",
        default="0",
        help="Minimum net profit in quote currency for --scan-cross-exchange (default: 0).",
    )
    parser.add_argument(
        "--max-timestamp-skew",
        type=float,
        default=5.0,
        help="Max allowed timestamp spread across order books in seconds.",
    )
    # Optional pre-trade risk evaluation arguments (no permissive defaults).
    risk_group = parser.add_argument_group(
        "risk evaluation (optional; all flags required when enabled)"
    )
    risk_group.add_argument(
        "--enable-risk-check",
        action="store_true",
        help="Enable separate pre-trade RiskEngine evaluation on scanned opportunities.",
    )
    risk_group.add_argument(
        "--enable-portfolio-risk",
        action="store_true",
        help=(
            "Enable sequential portfolio-level risk screening (requires all risk "
            "policy and context flags; never enabled automatically)."
        ),
    )
    risk_group.add_argument(
        "--candidate-ordering",
        choices=("input", "net-profit-desc", "net-return-desc"),
        default="input",
        help="Deterministic candidate ordering for portfolio screening (default: input).",
    )
    risk_group.add_argument(
        "--risk-currency",
        default=None,
        help="Currency denomination for RiskPolicy and RiskContext (e.g., USDT, INR).",
    )
    risk_group.add_argument(
        "--max-trade-notional",
        default=None,
        help="Maximum permitted notional for one opportunity (Decimal, > 0).",
    )
    risk_group.add_argument(
        "--max-daily-loss",
        default=None,
        help="Maximum permitted cumulative daily loss magnitude (Decimal, >= 0).",
    )
    risk_group.add_argument(
        "--max-open-exposure",
        default=None,
        help="Maximum permitted aggregate open exposure (Decimal, >= 0).",
    )
    risk_group.add_argument(
        "--risk-min-net-profit",
        default=None,
        help="Minimum acceptable net profit for RiskPolicy (Decimal, >= 0).",
    )
    risk_group.add_argument(
        "--risk-min-net-return-percent",
        default=None,
        help="Minimum acceptable net return percentage for RiskPolicy (Decimal, [0, 100]).",
    )
    risk_group.add_argument(
        "--daily-pnl",
        default=None,
        help="Current cumulative daily P&L in risk currency (Decimal; negative = loss).",
    )
    risk_group.add_argument(
        "--open-exposure",
        default=None,
        help="Current aggregate open exposure in risk currency (Decimal, >= 0).",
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
        help="Load exchange spot markets once to verify and skip unsupported symbols per exchange.",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=DEFAULT_SNAPSHOT_DIR,
        help="Directory to store JSON market-data snapshots.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_SCAN_DIR,
        help="Directory to store JSON scan reports (default: data/scans).",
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

        is_multi_exchange = len({e.strip().lower() for e in args.exchanges}) >= 2
        discover = args.discover_markets or is_multi_exchange
        require_spot = is_multi_exchange or args.discover_markets

        logger = configure_logging(log_file=args.log_file)
        collector = MarketDataCollector.from_settings(
            settings,
            exchange_names=args.exchanges,
            factory=factory,
            symbols=selected_symbols,
            order_book_limit=args.order_book_limit,
            filter_by_exchange_markets=True,
            discover_markets=discover,
            require_spot_verification=require_spot,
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
        print(f"Spot verified         : {bool(snapshot.verified_spot_markets)}")
        print(f"Valid tickers         : {len(snapshot.tickers)}")
        print(f"Valid order books     : {len(snapshot.order_books)}")
        print(f"Errors recorded       : {len(snapshot.errors)}")
        return 0

    if args.scan_triangular:
        try:
            fee_schedule = _build_fee_schedule(args.exchange_fee, args.fee_rate)
            risk_components = _resolve_risk_components(args)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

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

        evaluated = None
        report_path = None
        if risk_components is not None and args.enable_portfolio_risk:
            risk_engine, risk_context = risk_components
            portfolio_engine = PortfolioRiskEngine(risk_engine, risk_context)
            portfolio_result = portfolio_engine.evaluate_portfolio(
                opportunities, ordering=args.candidate_ordering
            )
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            report_path = _save_json_atomic(
                args.output_dir / f"triangular_portfolio_{stamp}.json",
                {
                    "snapshot_path": str(snapshot_path),
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "risk_evaluation_enabled": True,
                    "portfolio_risk_enabled": True,
                    **portfolio_result.model_dump(mode="json"),
                },
            )
            print(f"Snapshot loaded       : {snapshot_path}")
            print(f"Report saved          : {report_path}")
            print(f"Candidate ordering    : {portfolio_result.candidate_ordering}")
            print(f"Total candidates      : {portfolio_result.total_candidates}")
            print(f"Portfolio approved    : {portfolio_result.approved_count}")
            print(f"Portfolio rejected    : {portfolio_result.rejected_count}")
            print(
                f"Exposure (simulated)  : {portfolio_result.initial_state.current_open_exposure} "
                f"-> {portfolio_result.final_state.current_open_exposure} "
                f"{portfolio_result.final_state.currency}"
            )
            print(
                f"Daily P&L (realized)  : {portfolio_result.final_state.current_daily_pnl} "
                f"{portfolio_result.final_state.currency}"
            )
            print(
                f"Daily P&L (projected) : {portfolio_result.final_state.projected_daily_pnl} "
                f"{portfolio_result.final_state.currency} (HYPOTHETICAL)"
            )
            print("-" * 72)
            for cand in portfolio_result.evaluated_opportunities:
                print(
                    f"[PORTFOLIO:{cand.portfolio_status.upper()}] "
                    f"[INDIVIDUAL:{cand.risk_assessment.risk_status.upper()}] "
                    f"idx={cand.original_index} | notional={cand.proposed_notional} | "
                    f"exp_after={cand.exposure_after_decision} | "
                    f"proj_pnl_after={cand.projected_daily_pnl_after_decision}"
                )
                for reason in cand.risk_assessment.rejection_reasons:
                    print(f"    risk_reason: {reason}")
                for reason in cand.portfolio_rejection_reasons:
                    print(f"    portfolio_reason: {reason}")
            return 0

        if risk_components is not None:
            risk_engine, risk_context = risk_components
            evaluated = evaluate_opportunities(opportunities, risk_engine, risk_context)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            report_path = _save_json_atomic(
                args.output_dir / f"triangular_{stamp}.json",
                {
                    "snapshot_path": str(snapshot_path),
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "risk_evaluation_enabled": True,
                    "risk_policy": risk_engine.policy.model_dump(mode="json"),
                    "risk_context": risk_context.model_dump(mode="json"),
                    "opportunities_evaluated": len(evaluated),
                    "mathematically_profitable": sum(
                        1 for e in evaluated if e.opportunity.is_mathematically_profitable
                    ),
                    "execution_eligible": sum(
                        1 for e in evaluated if e.opportunity.execution_eligibility == "eligible"
                    ),
                    "risk_approved": sum(1 for e in evaluated if e.risk_assessment.approved),
                    "risk_rejected": sum(1 for e in evaluated if not e.risk_assessment.approved),
                    "opportunities": [e.model_dump(mode="json") for e in evaluated],
                },
            )

        print(f"Snapshot loaded       : {snapshot_path}")
        if report_path is not None:
            print(f"Report saved          : {report_path}")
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
        if evaluated is not None:
            print(
                f"Risk approved         : {sum(1 for e in evaluated if e.risk_assessment.approved)}"
            )
            print(
                f"Risk rejected         : {sum(1 for e in evaluated if not e.risk_assessment.approved)}"
            )
        print(f"Fallback fee rate/leg : {args.fee_rate if args.fee_rate is not None else 'none'}")
        print(f"Min profit (%)        : {settings.MIN_PROFIT_PERCENT}")
        print("-" * 72)
        if not opportunities:
            print("No valid triangular cycles found in snapshot.")
            return 0
        if evaluated is not None:
            for item in evaluated:
                opp = item.opportunity
                ra = item.risk_assessment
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
                    f"[RISK:{ra.risk_status.upper()}] [{opp.execution_eligibility.upper()}] "
                    f"[{math_status}] {opp.exchange} | {opp.path} | net={net_prof} ({net_ret}) | "
                    f"constraints={opp.constraints_status} | residuals={len(opp.residual_balances)}"
                )
                for reason in opp.rejection_reasons:
                    print(f"    opp_reason: {reason}")
                for reason in ra.rejection_reasons:
                    print(f"    risk_reason: {reason}")
        else:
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

    if args.scan_cross_exchange:
        try:
            fee_schedule = _build_fee_schedule(args.exchange_fee, args.fee_rate)
            risk_components = _resolve_risk_components(args)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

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

        engine = CrossExchangeArbitrageEngine(
            fee_schedule=fee_schedule,
            validator=MarketDataValidator(max_age_seconds=settings.MAX_MARKET_DATA_AGE_SECONDS),
            min_profit_percent=settings.MIN_PROFIT_PERCENT,
            min_net_profit=Decimal(str(args.min_net_profit)),
            max_timestamp_skew_seconds=args.max_timestamp_skew,
            logger=logger,
        )
        opportunities = engine.scan_snapshot(
            snapshot,
            quote_amount=Decimal(str(args.investment)),
        )

        evaluated = None
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        if risk_components is not None and args.enable_portfolio_risk:
            risk_engine, risk_context = risk_components
            portfolio_engine = PortfolioRiskEngine(risk_engine, risk_context)
            portfolio_result = portfolio_engine.evaluate_portfolio(
                opportunities, ordering=args.candidate_ordering
            )
            report_path = _save_json_atomic(
                args.output_dir / f"cross_exchange_portfolio_{stamp}.json",
                {
                    "snapshot_path": str(snapshot_path),
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "risk_evaluation_enabled": True,
                    "portfolio_risk_enabled": True,
                    **portfolio_result.model_dump(mode="json"),
                },
            )
            print(f"Snapshot loaded       : {snapshot_path}")
            print(f"Report saved          : {report_path}")
            print(f"Candidate ordering    : {portfolio_result.candidate_ordering}")
            print(f"Total candidates      : {portfolio_result.total_candidates}")
            print(f"Portfolio approved    : {portfolio_result.approved_count}")
            print(f"Portfolio rejected    : {portfolio_result.rejected_count}")
            print(
                f"Exposure (simulated)  : {portfolio_result.initial_state.current_open_exposure} "
                f"-> {portfolio_result.final_state.current_open_exposure} "
                f"{portfolio_result.final_state.currency}"
            )
            print(
                f"Daily P&L (realized)  : {portfolio_result.final_state.current_daily_pnl} "
                f"{portfolio_result.final_state.currency}"
            )
            print(
                f"Daily P&L (projected) : {portfolio_result.final_state.projected_daily_pnl} "
                f"{portfolio_result.final_state.currency} (HYPOTHETICAL)"
            )
            print("-" * 72)
            for cand in portfolio_result.evaluated_opportunities:
                print(
                    f"[PORTFOLIO:{cand.portfolio_status.upper()}] "
                    f"[INDIVIDUAL:{cand.risk_assessment.risk_status.upper()}] "
                    f"idx={cand.original_index} | notional={cand.proposed_notional} | "
                    f"exp_after={cand.exposure_after_decision} | "
                    f"proj_pnl_after={cand.projected_daily_pnl_after_decision}"
                )
                for reason in cand.risk_assessment.rejection_reasons:
                    print(f"    risk_reason: {reason}")
                for reason in cand.portfolio_rejection_reasons:
                    print(f"    portfolio_reason: {reason}")
            return 0

        if risk_components is not None:
            risk_engine, risk_context = risk_components
            evaluated = evaluate_opportunities(opportunities, risk_engine, risk_context)
            report_payload: dict[str, object] = {
                "snapshot_path": str(snapshot_path),
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "risk_evaluation_enabled": True,
                "risk_policy": risk_engine.policy.model_dump(mode="json"),
                "risk_context": risk_context.model_dump(mode="json"),
                "opportunities_evaluated": len(evaluated),
                "mathematically_profitable": sum(
                    1 for e in evaluated if e.opportunity.is_mathematically_profitable
                ),
                "execution_eligible": sum(
                    1 for e in evaluated if e.opportunity.execution_eligibility == "eligible"
                ),
                "unverified": sum(
                    1 for e in evaluated if e.opportunity.execution_eligibility == "unverified"
                ),
                "rejected": sum(
                    1 for e in evaluated if e.opportunity.execution_eligibility == "rejected"
                ),
                "risk_approved": sum(1 for e in evaluated if e.risk_assessment.approved),
                "risk_rejected": sum(1 for e in evaluated if not e.risk_assessment.approved),
                "opportunities": [e.model_dump(mode="json") for e in evaluated],
            }
        else:
            report_payload = {
                "snapshot_path": str(snapshot_path),
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "opportunities_evaluated": len(opportunities),
                "mathematically_profitable": sum(
                    1 for o in opportunities if o.is_mathematically_profitable
                ),
                "execution_eligible": sum(
                    1 for o in opportunities if o.execution_eligibility == "eligible"
                ),
                "unverified": sum(
                    1 for o in opportunities if o.execution_eligibility == "unverified"
                ),
                "rejected": sum(
                    1 for o in opportunities if o.execution_eligibility == "rejected"
                ),
                "opportunities": [o.model_dump(mode="json") for o in opportunities],
            }

        report_path = _save_json_atomic(
            args.output_dir / f"cross_exchange_{stamp}.json",
            report_payload,
        )

        print(f"Snapshot loaded       : {snapshot_path}")
        print(f"Report saved          : {report_path}")
        print(f"Directions evaluated  : {len(opportunities)}")
        print(
            "Mathematically profit : "
            f"{sum(1 for o in opportunities if o.is_mathematically_profitable)}"
        )
        print(
            "Execution eligible    : "
            f"{sum(1 for o in opportunities if o.execution_eligibility == 'eligible')}"
        )
        print(
            "Unverified            : "
            f"{sum(1 for o in opportunities if o.execution_eligibility == 'unverified')}"
        )
        print(
            "Rejected              : "
            f"{sum(1 for o in opportunities if o.execution_eligibility == 'rejected')}"
        )
        if evaluated is not None:
            print(
                f"Risk approved         : {sum(1 for e in evaluated if e.risk_assessment.approved)}"
            )
            print(
                f"Risk rejected         : {sum(1 for e in evaluated if not e.risk_assessment.approved)}"
            )
        print(
            "Exchange fees         : "
            f"{', '.join(f'{k}={v}' for k, v in sorted(fee_schedule.exchange_taker_fees.items())) or 'none'}"
        )
        print(f"Fallback fee rate/leg : {args.fee_rate if args.fee_rate is not None else 'none'}")
        print(f"Min profit (%)        : {settings.MIN_PROFIT_PERCENT}")
        print(f"Min net profit        : {args.min_net_profit}")
        print("-" * 72)
        if not opportunities:
            print("No common spot symbols found across exchanges in snapshot.")
            return 0
        if evaluated is not None:
            for item in evaluated:
                opp = item.opportunity
                ra = item.risk_assessment
                math_status = "MATH_PROFIT" if opp.is_mathematically_profitable else "NOT_PROFITABLE"
                net_ret = (
                    f"{opp.net_return_percent:.4f}%"
                    if opp.net_return_percent is not None
                    else "N/A"
                )
                net_prof = (
                    f"{opp.net_profit:.6f} {opp.quote_currency}"
                    if opp.net_profit is not None
                    else "N/A"
                )
                print(
                    f"[RISK:{ra.risk_status.upper()}] [{opp.execution_eligibility.upper()}] "
                    f"[{math_status}] {opp.symbol} | buy={opp.buy_exchange} -> sell={opp.sell_exchange} | "
                    f"net={net_prof} ({net_ret}) | freshness={opp.data_freshness_status} | "
                    f"constraints={opp.constraints_status} | capital={opp.capital_availability_status}"
                )
                for reason in opp.rejection_reasons:
                    print(f"    opp_reason: {reason}")
                for reason in ra.rejection_reasons:
                    print(f"    risk_reason: {reason}")
        else:
            for opp in opportunities:
                math_status = "MATH_PROFIT" if opp.is_mathematically_profitable else "NOT_PROFITABLE"
                net_ret = (
                    f"{opp.net_return_percent:.4f}%"
                    if opp.net_return_percent is not None
                    else "N/A"
                )
                net_prof = (
                    f"{opp.net_profit:.6f} {opp.quote_currency}"
                    if opp.net_profit is not None
                    else "N/A"
                )
                print(
                    f"[{opp.execution_eligibility.upper()}] [{math_status}] "
                    f"{opp.symbol} | buy={opp.buy_exchange} -> sell={opp.sell_exchange} | "
                    f"net={net_prof} ({net_ret}) | freshness={opp.data_freshness_status} | "
                    f"constraints={opp.constraints_status} | capital={opp.capital_availability_status}"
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
