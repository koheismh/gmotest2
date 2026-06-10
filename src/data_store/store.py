"""Data Store implementation with Parquet persistence.

Provides OHLCVデータのローカル永続化機能。通貨ペア・時間足ごとに
Parquetファイルとして保存し、重複排除・期間フィルタリング・整合性検証を行う。
"""

import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.exceptions import CorruptedDataError, DataStoreError
from src.models import Interval, StoreConfig, Symbol

logger = logging.getLogger("backtest.data_store")


class DataStore:
    """OHLCVデータのParquetベース永続化。

    通貨ペアと時間足ごとにデータをParquetファイルとして保存・読込する。
    保存時には既存データとのマージ・重複タイムスタンプの排除を行い、
    読込時にはオプショナルな期間フィルタリングを提供する。

    ディレクトリ構造:
        {base_dir}/{symbol}/{interval}/data.parquet

    Attributes:
        config: ストア設定（ベースディレクトリ指定）。
    """

    def __init__(self, config: StoreConfig | None = None) -> None:
        """DataStoreを初期化する。

        Args:
            config: ストア設定。Noneの場合はデフォルト設定を使用。
        """
        self.config = config or StoreConfig()

    def _get_file_path(self, symbol: Symbol, interval: Interval) -> Path:
        """指定シンボル・インターバルのParquetファイルパスを返す。"""
        return self.config.base_dir / symbol.value / interval.value / "data.parquet"

    def save(self, df: pd.DataFrame, symbol: Symbol, interval: Interval) -> Path:
        """データを保存する（重複排除付きマージ）。

        既存データが存在する場合は新データとマージし、
        タイムスタンプの重複を排除してソート済みで保存する。

        Args:
            df: 保存するOHLCV DataFrame。timestampカラムまたはインデックスを持つこと。
            symbol: 通貨ペア。
            interval: 時間足。

        Returns:
            保存先のファイルパス。

        Raises:
            DataStoreError: ファイル書き込みに失敗した場合。
        """
        if df.empty:
            raise DataStoreError("Cannot save empty DataFrame")

        file_path = self._get_file_path(symbol, interval)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        # Normalize input: ensure timestamp is the index
        save_df = self._normalize_dataframe(df)

        # Merge with existing data if present
        if file_path.exists():
            try:
                existing_df = pd.read_parquet(file_path)
                existing_df = self._normalize_dataframe(existing_df)
                # Concatenate and deduplicate by timestamp index
                merged = pd.concat([existing_df, save_df])
                merged = merged[~merged.index.duplicated(keep="last")]
                merged = merged.sort_index()
                save_df = merged
            except Exception as e:
                if isinstance(e, DataStoreError):
                    raise
                logger.warning(
                    "Failed to read existing data for merge, overwriting: %s", e
                )

        # Write to Parquet
        try:
            save_df.to_parquet(file_path, engine="pyarrow")
        except Exception as e:
            raise DataStoreError(f"Failed to write Parquet file: {e}") from e

        logger.info(
            "Saved %d rows for %s/%s to %s",
            len(save_df),
            symbol.value,
            interval.value,
            file_path,
        )
        return file_path

    def load(
        self,
        symbol: Symbol,
        interval: Interval,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        """指定期間のデータを読み込む。

        Args:
            symbol: 通貨ペア。
            interval: 時間足。
            start: 開始日時（inclusive）。Noneの場合は先頭から。
            end: 終了日時（inclusive）。Noneの場合は末尾まで。

        Returns:
            OHLCV DataFrame（timestampインデックス、ソート済み）。

        Raises:
            DataStoreError: ファイルが存在しない場合。
            CorruptedDataError: ファイルが破損している場合。
        """
        file_path = self._get_file_path(symbol, interval)

        if not file_path.exists():
            raise DataStoreError(
                f"No data found for {symbol.value}/{interval.value}. "
                f"Please fetch data first using: backtest fetch --symbol {symbol.value} --interval {interval.value}"
            )

        try:
            df = pd.read_parquet(file_path)
        except Exception as e:
            raise CorruptedDataError(
                f"Failed to read data file for {symbol.value}/{interval.value}: {e}. "
                f"The file may be corrupted. Please delete and re-fetch the data."
            ) from e

        df = self._normalize_dataframe(df)

        # Apply date range filtering
        if start is not None:
            start_ts = pd.Timestamp(start)
            if df.index.tz is not None and start_ts.tz is None:
                start_ts = start_ts.tz_localize(df.index.tz)
            elif df.index.tz is None and start_ts.tz is not None:
                start_ts = start_ts.tz_localize(None)
            df = df[df.index >= start_ts]

        if end is not None:
            end_ts = pd.Timestamp(end)
            if df.index.tz is not None and end_ts.tz is None:
                end_ts = end_ts.tz_localize(df.index.tz)
            elif df.index.tz is None and end_ts.tz is not None:
                end_ts = end_ts.tz_localize(None)
            df = df[df.index <= end_ts]

        return df

    def get_available_range(
        self, symbol: Symbol, interval: Interval
    ) -> tuple[datetime, datetime] | None:
        """保存済みデータの期間を返す。

        Args:
            symbol: 通貨ペア。
            interval: 時間足。

        Returns:
            (最小タイムスタンプ, 最大タイムスタンプ) のタプル。
            データが存在しない場合はNone。
        """
        file_path = self._get_file_path(symbol, interval)

        if not file_path.exists():
            return None

        try:
            df = pd.read_parquet(file_path)
            df = self._normalize_dataframe(df)
            if df.empty:
                return None
            min_ts = df.index.min().to_pydatetime()
            max_ts = df.index.max().to_pydatetime()
            return (min_ts, max_ts)
        except Exception:
            return None

    def validate(self, symbol: Symbol, interval: Interval) -> bool:
        """データ整合性を検証する。

        Parquetファイルが読み込み可能で、必要なカラムが存在し、
        データが有効であることを確認する。

        Args:
            symbol: 通貨ペア。
            interval: 時間足。

        Returns:
            True if data is valid.

        Raises:
            CorruptedDataError: ファイルが破損または不正な場合。
        """
        file_path = self._get_file_path(symbol, interval)

        if not file_path.exists():
            raise CorruptedDataError(
                f"Data file does not exist: {file_path}"
            )

        # Try reading with pyarrow to verify Parquet format integrity
        try:
            pq.read_table(str(file_path))
        except Exception as e:
            raise CorruptedDataError(
                f"Data file is corrupted for {symbol.value}/{interval.value}: {e}. "
                f"Please delete and re-fetch the data."
            ) from e

        # Verify DataFrame structure
        try:
            df = pd.read_parquet(file_path)
        except Exception as e:
            raise CorruptedDataError(
                f"Failed to read Parquet as DataFrame: {e}"
            ) from e

        # Check required columns exist (either as columns or index)
        required_columns = {"open", "high", "low", "close", "volume"}
        available_columns = set(df.columns) | ({df.index.name} if df.index.name else set())
        missing = required_columns - available_columns
        if missing:
            raise CorruptedDataError(
                f"Missing required columns for {symbol.value}/{interval.value}: {missing}"
            )

        # Verify timestamp presence
        df = self._normalize_dataframe(df)
        if df.empty:
            raise CorruptedDataError(
                f"Data file is empty for {symbol.value}/{interval.value}"
            )

        return True

    def _normalize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """DataFrameを正規化する（timestampインデックス、ソート済み）。

        timestampカラムが存在する場合はインデックスに設定し、
        インデックスをソートして返す。

        Args:
            df: 正規化するDataFrame。

        Returns:
            タイムスタンプインデックスでソートされたDataFrame。
        """
        result = df.copy()

        # If timestamp is a column, set it as the index
        if "timestamp" in result.columns:
            result["timestamp"] = pd.to_datetime(result["timestamp"])
            result = result.set_index("timestamp")
        elif result.index.name != "timestamp":
            # Try to convert the index to datetime if it isn't already
            if not pd.api.types.is_datetime64_any_dtype(result.index):
                try:
                    result.index = pd.to_datetime(result.index)
                except (ValueError, TypeError):
                    pass
            result.index.name = "timestamp"

        # Ensure index is datetime type
        if not pd.api.types.is_datetime64_any_dtype(result.index):
            result.index = pd.to_datetime(result.index)

        # Sort by index
        result = result.sort_index()

        return result
