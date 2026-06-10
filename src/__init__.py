"""Crypto Backtest Engine - GMOコインAPIを活用した暗号資産バックテスト基盤"""

from src.exceptions import (
    BacktestError,
    ConfigError,
    CorruptedDataError,
    DataFetchError,
    DataStoreError,
    InsufficientDataError,
    RateLimitError,
    ValidationError,
)
from src.models import (
    BacktestConfig,
    BacktestResult,
    CommonConfig,
    FetchConfig,
    Interval,
    MetricsResult,
    ParameterDef,
    Signal,
    SignalType,
    StoreConfig,
    Symbol,
    Trade,
)

__all__ = [
    # Enums
    "Symbol",
    "Interval",
    "SignalType",
    # Dataclasses
    "Signal",
    "Trade",
    "BacktestConfig",
    "BacktestResult",
    "MetricsResult",
    "FetchConfig",
    "StoreConfig",
    "CommonConfig",
    "ParameterDef",
    # Exceptions
    "BacktestError",
    "DataFetchError",
    "RateLimitError",
    "DataStoreError",
    "CorruptedDataError",
    "ConfigError",
    "ValidationError",
    "InsufficientDataError",
]
