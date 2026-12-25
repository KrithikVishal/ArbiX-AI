"""Offline paper-trading architecture and execution engine for ArbiX AI."""

from app.trading.config import FeeMode, PaperTradingConfig, SlippageMode
from app.trading.engine import (
    OrderBookInput,
    PaperExecutionRequest,
    PaperTradingEngine,
    RiskDecisionInput,
)
from app.trading.exceptions import (
    ExecutionValidationError,
    InvalidExecutionRequestError,
    PaperTradingDisabledError,
    PaperTradingError,
    RiskApprovalRequiredError,
)
from app.trading.fees import ExecutionFeeCalculator, parse_spot_symbol
from app.trading.matcher import LiquidityLedger, OrderBookMatcher, OrderMatchResult
from app.trading.models import (
    ExecutionStatus,
    ExecutionSummary,
    OrderSide,
    OrderStatus,
    OrderType,
    PaperExecution,
    PaperFill,
    PaperOrder,
)

__all__ = [
    "ExecutionFeeCalculator",
    "ExecutionStatus",
    "ExecutionSummary",
    "ExecutionValidationError",
    "FeeMode",
    "InvalidExecutionRequestError",
    "LiquidityLedger",
    "OrderBookInput",
    "OrderBookMatcher",
    "OrderMatchResult",
    "OrderSide",
    "OrderStatus",
    "OrderType",
    "PaperExecution",
    "PaperExecutionRequest",
    "PaperFill",
    "PaperOrder",
    "PaperTradingConfig",
    "PaperTradingDisabledError",
    "PaperTradingEngine",
    "PaperTradingError",
    "RiskApprovalRequiredError",
    "RiskDecisionInput",
    "SlippageMode",
    "parse_spot_symbol",
]
