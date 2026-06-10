"""Custom exception hierarchy for the crypto backtest engine.

Provides a structured exception hierarchy for domain-specific error handling
across all modules: data fetching, storage, configuration, and engine execution.
"""


class BacktestError(Exception):
    """バックテストシステムの基底例外"""

    pass


class DataFetchError(BacktestError):
    """データ取得に関するエラー"""

    pass


class RateLimitError(DataFetchError):
    """APIレート制限エラー"""

    pass


class DataStoreError(BacktestError):
    """データ永続化に関するエラー"""

    pass


class CorruptedDataError(DataStoreError):
    """データ破損エラー"""

    pass


class ConfigError(BacktestError):
    """設定に関するエラー"""

    pass


class ValidationError(ConfigError):
    """バリデーションエラー"""

    def __init__(self, message: str = "", errors: list[str] | None = None):
        super().__init__(message)
        self.errors: list[str] = errors or []


class InsufficientDataError(BacktestError):
    """データ不足エラー"""

    pass
