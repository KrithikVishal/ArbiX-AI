"""Explicit exception hierarchy for the ArbiX AI analytics layer."""

from __future__ import annotations


class AnalyticsError(Exception):
    """Base exception for read-only analytics and reporting errors."""


class PortfolioNotFoundError(AnalyticsError):
    """Raised when analytics queries target a portfolio that does not exist."""


class AnalyticsDataError(AnalyticsError):
    """Raised when persisted analytical records are missing required fields or invalid."""
