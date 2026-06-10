"""Config Manager - YAML設定ファイルの読み書き・バリデーション

Provides ConfigManager class for loading, validating, and saving
YAML-based configuration files for the backtest engine.
"""

from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.exceptions import ConfigError, ValidationError
from src.models import CommonConfig, Interval, Symbol


class ConfigManager:
    """YAML設定ファイルの読み書き・バリデーション"""

    def load_common(self, path: Path) -> CommonConfig:
        """共通設定ファイルを読み込み、CommonConfigとして返す。

        Args:
            path: 共通設定YAMLファイルのパス

        Returns:
            CommonConfig: パース済みの共通設定オブジェクト

        Raises:
            ConfigError: ファイルが存在しない、またはパースに失敗した場合
            ValidationError: 設定値が不正な場合
        """
        raw = self.from_yaml(path)

        backtest = raw.get("backtest", {})
        if not backtest:
            raise ConfigError(
                f"設定ファイルに 'backtest' セクションがありません: {path}"
            )

        errors = self.validate(backtest)
        if errors:
            raise ValidationError(
                f"設定バリデーションエラー: {path}", errors=errors
            )

        # Parse enum values
        symbol = Symbol(backtest["symbol"])
        interval = Interval(backtest["interval"])

        # Parse dates
        start_date = self._parse_date(backtest["start_date"])
        end_date = self._parse_date(backtest["end_date"])

        return CommonConfig(
            initial_capital=float(backtest["initial_capital"]),
            symbol=symbol,
            interval=interval,
            start_date=start_date,
            end_date=end_date,
            fee_rate=float(backtest["fee_rate"]),
            spread=float(backtest["spread"]),
        )

    def load_strategy(self, path: Path, strategy_cls: type) -> dict[str, Any]:
        """戦略固有設定ファイルを読み込み、パラメータ辞書として返す。

        Args:
            path: 戦略設定YAMLファイルのパス
            strategy_cls: 戦略クラス（パラメータ定義の参照用）

        Returns:
            dict[str, Any]: 戦略パラメータの辞書

        Raises:
            ConfigError: ファイルが存在しない、またはパースに失敗した場合
        """
        raw = self.from_yaml(path)

        strategy_section = raw.get("strategy", {})
        if not strategy_section:
            raise ConfigError(
                f"設定ファイルに 'strategy' セクションがありません: {path}"
            )

        parameters = strategy_section.get("parameters", {})
        return parameters

    def validate(self, config: dict) -> list[str]:
        """設定値のバリデーション。エラーメッセージのリストを返す。

        Args:
            config: バリデーション対象の設定辞書（backtestセクションの内容）

        Returns:
            list[str]: エラーメッセージのリスト（空リスト = 有効）
        """
        errors: list[str] = []

        # initial_capital must be positive
        initial_capital = config.get("initial_capital")
        if initial_capital is not None:
            try:
                val = float(initial_capital)
                if val <= 0:
                    errors.append(
                        "initial_capital must be positive"
                    )
            except (TypeError, ValueError):
                errors.append(
                    "initial_capital must be a number"
                )

        # fee_rate must be non-negative
        fee_rate = config.get("fee_rate")
        if fee_rate is not None:
            try:
                val = float(fee_rate)
                if val < 0:
                    errors.append("fee_rate must be non-negative")
            except (TypeError, ValueError):
                errors.append("fee_rate must be a number")

        # spread must be non-negative
        spread = config.get("spread")
        if spread is not None:
            try:
                val = float(spread)
                if val < 0:
                    errors.append("spread must be non-negative")
            except (TypeError, ValueError):
                errors.append("spread must be a number")

        # symbol must be valid Symbol enum value
        symbol = config.get("symbol")
        if symbol is not None:
            valid_symbols = [s.value for s in Symbol]
            if symbol not in valid_symbols:
                errors.append(
                    f"symbol must be one of {valid_symbols}, got '{symbol}'"
                )

        # interval must be valid Interval enum value
        interval = config.get("interval")
        if interval is not None:
            valid_intervals = [i.value for i in Interval]
            if interval not in valid_intervals:
                errors.append(
                    f"interval must be one of {valid_intervals}, got '{interval}'"
                )

        # end_date must be after start_date
        start_date = config.get("start_date")
        end_date = config.get("end_date")
        if start_date is not None and end_date is not None:
            try:
                start = self._parse_date(start_date)
                end = self._parse_date(end_date)
                if end <= start:
                    errors.append("end_date must be after start_date")
            except (TypeError, ValueError):
                errors.append("start_date and end_date must be valid date strings")

        return errors

    def save(self, config: CommonConfig, path: Path) -> None:
        """CommonConfigをYAMLファイルに書き出す。

        Args:
            config: 保存する共通設定オブジェクト
            path: 出力先のYAMLファイルパス
        """
        data = {
            "backtest": {
                "initial_capital": config.initial_capital,
                "symbol": config.symbol.value,
                "interval": config.interval.value,
                "start_date": config.start_date.strftime("%Y-%m-%d"),
                "end_date": config.end_date.strftime("%Y-%m-%d"),
                "fee_rate": config.fee_rate,
                "spread": config.spread,
            }
        }
        self.to_yaml(data, path)

    @staticmethod
    def from_yaml(path: Path) -> dict:
        """YAMLファイルを読み込み、辞書として返す。

        Args:
            path: 読み込むYAMLファイルのパス

        Returns:
            dict: パースされたYAMLの内容

        Raises:
            ConfigError: ファイルが存在しない、または読み込みに失敗した場合
        """
        path = Path(path)
        if not path.exists():
            raise ConfigError(f"設定ファイルが見つかりません: {path}")

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ConfigError(f"YAML パースエラー: {path}: {e}") from e

        if data is None:
            return {}

        return data

    @staticmethod
    def to_yaml(data: dict, path: Path) -> None:
        """辞書をYAMLファイルに書き出す。

        Args:
            data: 書き出す辞書データ
            path: 出力先のYAMLファイルパス
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(
                data,
                f,
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False,
            )

    @staticmethod
    def _parse_date(value: Any) -> datetime:
        """日付文字列またはdatetimeオブジェクトをdatetimeに変換する。

        Args:
            value: 日付文字列 (YYYY-MM-DD) またはdatetimeオブジェクト

        Returns:
            datetime: パースされた日時
        """
        if isinstance(value, datetime):
            return value
        if isinstance(value, str):
            return datetime.strptime(value, "%Y-%m-%d")
        # PyYAML may parse dates as date objects
        from datetime import date

        if isinstance(value, date):
            return datetime(value.year, value.month, value.day)
        raise ValueError(f"Cannot parse date: {value}")
