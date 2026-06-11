"""Data Fetcher module - GMOコインAPIからOHLCVデータを取得する.

GMO Coin の公開API (/v1/klines) を使用して、指定した通貨ペア・時間足・期間の
OHLCVデータを取得する。レート制限（HTTP 429）に対しては指数バックオフで
自動リトライを行う。
"""

import asyncio
import logging
from datetime import timedelta

import httpx
import pandas as pd

from src.exceptions import DataFetchError, RateLimitError
from src.models import FetchConfig, Interval, Symbol

logger = logging.getLogger("backtest.data_fetcher")


class DataFetcher:
    """GMOコインAPIからOHLCVデータを取得する.

    GMO Coin の公開 REST API を使用し、日ごとにローソク足データを取得する。
    レート制限時には指数バックオフでリトライを行い、APIエラー時には
    設定された回数までリトライする。

    Attributes:
        BASE_URL: GMO Coin klines APIエンドポイント

    Example:
        >>> from src.models import FetchConfig, Symbol, Interval
        >>> from datetime import datetime
        >>> config = FetchConfig(
        ...     symbol=Symbol.BTC_JPY,
        ...     interval=Interval.MIN_5,
        ...     start_date=datetime(2024, 1, 1),
        ...     end_date=datetime(2024, 1, 3),
        ... )
        >>> fetcher = DataFetcher()
        >>> df = await fetcher.fetch(config)
    """

    BASE_URL = "https://api.coin.z.com/public/v1/klines"

    async def fetch(self, config: FetchConfig) -> pd.DataFrame:
        """指定条件のOHLCVデータを取得する.

        開始日から終了日まで日ごとにAPIを呼び出し、取得したデータを
        pandas DataFrameに変換して返す。

        Args:
            config: データ取得設定（通貨ペア、時間足、期間、リトライ設定）

        Returns:
            OHLCV DataFrame。インデックスはUTCタイムスタンプ。
            カラム: open, high, low, close, volume

        Raises:
            DataFetchError: APIからのデータ取得に失敗した場合
        """
        all_records: list[dict] = []
        current_date = config.start_date

        while current_date <= config.end_date:
            date_str = current_date.strftime("%Y%m%d")
            logger.info(
                "Fetching %s %s data for %s",
                config.symbol.value,
                config.interval.value,
                date_str,
            )

            try:
                records = await self._fetch_single_day(
                    symbol=config.symbol,
                    interval=config.interval,
                    date_str=date_str,
                    max_retries=config.max_retries,
                    rate_limit_wait=config.rate_limit_wait,
                )
                all_records.extend(records)
            except RateLimitError:
                logger.error(
                    "Rate limit exceeded for %s on %s after all retries",
                    config.symbol.value,
                    date_str,
                )
                raise
            except DataFetchError:
                logger.error(
                    "Failed to fetch data for %s on %s",
                    config.symbol.value,
                    date_str,
                )
                raise

            current_date += timedelta(days=1)

        if not all_records:
            return pd.DataFrame(
                columns=["open", "high", "low", "close", "volume"],
                index=pd.DatetimeIndex([], name="timestamp", tz="UTC"),
            )

        return self._to_dataframe(all_records)

    async def _fetch_single_day(
        self,
        symbol: Symbol,
        interval: Interval,
        date_str: str,
        max_retries: int = 3,
        rate_limit_wait: float = 1.0,
    ) -> list[dict]:
        """1日分のOHLCVデータを取得する（内部メソッド）.

        Args:
            symbol: 通貨ペア
            interval: 時間足
            date_str: 日付文字列 (YYYYMMDD形式)
            max_retries: 最大リトライ回数
            rate_limit_wait: レート制限時の基本待機時間（秒）

        Returns:
            OHLCVレコードのリスト

        Raises:
            RateLimitError: リトライ上限を超えてもレート制限が解除されない場合
            DataFetchError: APIエラーが解消されない場合
        """
        params = {
            "symbol": symbol.value,
            "interval": interval.value,
            "date": date_str,
        }

        for attempt in range(max_retries):
            try:
                async with httpx.AsyncClient() as client:
                    response = await client.get(self.BASE_URL, params=params)

                if response.status_code == 429:
                    await self._handle_rate_limit(
                        response=response,
                        attempt=attempt,
                        max_retries=max_retries,
                        rate_limit_wait=rate_limit_wait,
                    )
                    continue

                if response.status_code != 200:
                    logger.warning(
                        "API returned status %d for %s on %s (attempt %d/%d)",
                        response.status_code,
                        symbol.value,
                        date_str,
                        attempt + 1,
                        max_retries,
                    )
                    if attempt < max_retries - 1:
                        wait_time = rate_limit_wait * (2**attempt)
                        await asyncio.sleep(wait_time)
                        continue
                    raise DataFetchError(
                        f"API error {response.status_code} for {symbol.value} "
                        f"on {date_str} after {max_retries} retries"
                    )

                data = response.json()

                if data.get("status") != 0:
                    error_msg = data.get("messages", "Unknown API error")
                    logger.warning(
                        "API returned error status for %s on %s: %s",
                        symbol.value,
                        date_str,
                        error_msg,
                    )
                    if attempt < max_retries - 1:
                        wait_time = rate_limit_wait * (2**attempt)
                        await asyncio.sleep(wait_time)
                        continue
                    raise DataFetchError(
                        f"API error for {symbol.value} on {date_str}: {error_msg}"
                    )

                return data.get("data", [])

            except httpx.HTTPError as e:
                logger.warning(
                    "HTTP error fetching %s on %s (attempt %d/%d): %s",
                    symbol.value,
                    date_str,
                    attempt + 1,
                    max_retries,
                    str(e),
                )
                if attempt < max_retries - 1:
                    wait_time = rate_limit_wait * (2**attempt)
                    await asyncio.sleep(wait_time)
                    continue
                raise DataFetchError(
                    f"HTTP error for {symbol.value} on {date_str} "
                    f"after {max_retries} retries: {e}"
                ) from e

        # Should not reach here, but just in case
        raise DataFetchError(
            f"Failed to fetch {symbol.value} on {date_str} after {max_retries} retries"
        )

    async def _handle_rate_limit(
        self,
        response: httpx.Response,
        attempt: int,
        max_retries: int,
        rate_limit_wait: float,
    ) -> None:
        """レート制限（HTTP 429）に対して指数バックオフで待機する.

        Args:
            response: HTTPレスポンス (429)
            attempt: 現在のリトライ回数（0始まり）
            max_retries: 最大リトライ回数
            rate_limit_wait: 基本待機時間（秒）

        Raises:
            RateLimitError: リトライ上限を超えた場合
        """
        if attempt >= max_retries - 1:
            raise RateLimitError(
                f"Rate limit exceeded after {max_retries} retries"
            )

        wait_time = rate_limit_wait * (2**attempt)
        logger.warning(
            "Rate limited (429). Waiting %.1f seconds before retry (attempt %d/%d)",
            wait_time,
            attempt + 1,
            max_retries,
        )
        await asyncio.sleep(wait_time)

    def _to_dataframe(self, records: list[dict]) -> pd.DataFrame:
        """APIレスポンスのレコードリストをpandas DataFrameに変換する.

        GMO Coin APIのレスポンスフォーマット:
        {"openTime": "1704067200000", "open": "...", "high": "...",
         "low": "...", "close": "...", "volume": "..."}

        Args:
            records: APIから取得したOHLCVレコードのリスト

        Returns:
            タイムスタンプインデックス付きOHLCV DataFrame
        """
        df = pd.DataFrame(records)

        # Convert openTime (milliseconds) to UTC datetime
        df["timestamp"] = pd.to_datetime(
            df["openTime"].astype(int), unit="ms", utc=True
        )

        # Convert OHLCV columns to float
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)

        # Set timestamp as index and sort
        df = df.set_index("timestamp").sort_index()

        # Keep only OHLCV columns
        df = df[["open", "high", "low", "close", "volume"]]

        # Remove duplicate timestamps
        df = df[~df.index.duplicated(keep="last")]

        return df
