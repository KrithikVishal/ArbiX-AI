"""Offline paper-trading architecture and execution models for ArbiX AI."""

from app.trading.config import FeeMode, PaperTradingConfig, SlippageMode
from app.trading.engine import (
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
    "ExecutionStatus",
    "ExecutionSummary",
    "ExecutionValidationError",
    "FeeMode",
    "InvalidExecutionRequestError",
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
]
