"""Unit tests for the DataFetcher module.

Tests cover:
- Successful API response parsing
- Rate limit (429) retry with exponential backoff
- API error (4xx/5xx) handling and retries
- Network timeout/connection error handling
- Multi-day fetch iteration

Requirements validated: 1.4, 1.5
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pandas as pd
import pytest

from src.data_fetcher.fetcher import DataFetcher
from src.exceptions import DataFetchError, RateLimitError
from src.models import FetchConfig, Interval, Symbol


@pytest.fixture
def fetcher():
    """Create a DataFetcher instance for testing."""
    return DataFetcher()


@pytest.fixture
def fetch_config():
    """Create a basic FetchConfig for a single day."""
    return FetchConfig(
        symbol=Symbol.BTC_JPY,
        interval=Interval.MIN_5,
        start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
        end_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
        max_retries=3,
        rate_limit_wait=0.01,  # Short wait for tests
    )


@pytest.fixture
def valid_api_response():
    """A valid GMO Coin API response with OHLCV data."""
    return {
        "status": 0,
        "data": [
            {
                "openTime": "1704067200000",
                "open": "6500000",
                "high": "6600000",
                "low": "6400000",
                "close": "6550000",
                "volume": "1.5",
            },
            {
                "openTime": "1704067500000",
                "open": "6550000",
                "high": "6650000",
                "low": "6450000",
                "close": "6600000",
                "volume": "2.0",
            },
        ],
    }


def _mock_response(status_code: int = 200, json_data: dict | None = None):
    """Helper to create a mock httpx Response."""
    response = MagicMock(spec=httpx.Response)
    response.status_code = status_code
    response.json.return_value = json_data or {}
    return response


class TestSuccessfulResponseParsing:
    """Test successful API response parsing - validates requirement 1.4, 1.5."""

    async def test_parses_valid_response_to_dataframe(
        self, fetcher, fetch_config, valid_api_response
    ):
        """Mock a valid GMO Coin response and verify the DataFrame is correct."""
        mock_response = _mock_response(200, valid_api_response)

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.return_value = mock_response
            mock_client_cls.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            df = await fetcher.fetch(fetch_config)

        # Verify DataFrame structure
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert list(df.columns) == ["open", "high", "low", "close", "volume"]
        assert df.index.name == "timestamp"

        # Verify values are correctly parsed
        assert df.iloc[0]["open"] == 6500000.0
        assert df.iloc[0]["high"] == 6600000.0
        assert df.iloc[0]["low"] == 6400000.0
        assert df.iloc[0]["close"] == 6550000.0
        assert df.iloc[0]["volume"] == 1.5

        # Verify second row
        assert df.iloc[1]["open"] == 6550000.0
        assert df.iloc[1]["close"] == 6600000.0
        assert df.iloc[1]["volume"] == 2.0

    async def test_timestamp_conversion(
        self, fetcher, fetch_config, valid_api_response
    ):
        """Verify openTime milliseconds are converted to UTC datetime index."""
        mock_response = _mock_response(200, valid_api_response)

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.return_value = mock_response
            mock_client_cls.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            df = await fetcher.fetch(fetch_config)

        # 1704067200000ms = 2024-01-01 00:00:00 UTC
        expected_ts = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        assert df.index[0] == expected_ts

        # 1704067500000ms = 2024-01-01 00:05:00 UTC
        expected_ts2 = pd.Timestamp("2024-01-01 00:05:00", tz="UTC")
        assert df.index[1] == expected_ts2

    async def test_empty_data_returns_empty_dataframe(self, fetcher, fetch_config):
        """When API returns empty data list, return an empty DataFrame."""
        empty_response = {"status": 0, "data": []}
        mock_response = _mock_response(200, empty_response)

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.return_value = mock_response
            mock_client_cls.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            df = await fetcher.fetch(fetch_config)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
        assert list(df.columns) == ["open", "high", "low", "close", "volume"]


class TestRateLimitRetry:
    """Test rate limit (429) retry with exponential backoff - validates requirement 1.4."""

    async def test_retries_on_429_then_succeeds(
        self, fetcher, fetch_config, valid_api_response
    ):
        """Mock 429 response followed by success, verify retries."""
        rate_limit_response = _mock_response(429)
        success_response = _mock_response(200, valid_api_response)

        call_count = 0

        async def mock_get(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return rate_limit_response
            return success_response

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.side_effect = mock_get
            mock_client_cls.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
                df = await fetcher.fetch(fetch_config)

        # Should have succeeded after retry
        assert len(df) == 2
        assert call_count == 2
        # Verify exponential backoff was applied
        mock_sleep.assert_called()

    async def test_raises_rate_limit_error_after_max_retries(
        self, fetcher, fetch_config
    ):
        """When 429 persists through all retries, raise RateLimitError."""
        rate_limit_response = _mock_response(429)

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.return_value = rate_limit_response
            mock_client_cls.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            with patch("asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(RateLimitError):
                    await fetcher.fetch(fetch_config)

    async def test_exponential_backoff_timing(self, fetcher, fetch_config):
        """Verify that backoff wait times increase exponentially."""
        rate_limit_response = _mock_response(429)
        valid_response = _mock_response(200, {"status": 0, "data": []})

        call_count = 0

        async def mock_get(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                return rate_limit_response
            return valid_response

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.side_effect = mock_get
            mock_client_cls.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
                df = await fetcher.fetch(fetch_config)

        # Verify increasing wait times (base * 2^attempt)
        sleep_calls = mock_sleep.call_args_list
        assert len(sleep_calls) >= 2
        first_wait = sleep_calls[0][0][0]
        second_wait = sleep_calls[1][0][0]
        assert second_wait > first_wait


class TestApiErrorHandling:
    """Test API error (4xx/5xx) handling - validates requirement 1.5."""

    async def test_raises_data_fetch_error_on_500(self, fetcher, fetch_config):
        """Verify DataFetchError is raised after exhausting retries on 500."""
        error_response = _mock_response(500)

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.return_value = error_response
            mock_client_cls.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            with patch("asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(DataFetchError, match="API error 500"):
                    await fetcher.fetch(fetch_config)

    async def test_retries_on_server_error_before_raising(
        self, fetcher, fetch_config
    ):
        """Verify that 5xx errors are retried max_retries times."""
        error_response = _mock_response(503)

        call_count = 0

        async def mock_get(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return error_response

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.side_effect = mock_get
            mock_client_cls.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            with patch("asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(DataFetchError):
                    await fetcher.fetch(fetch_config)

        assert call_count == fetch_config.max_retries

    async def test_raises_on_api_error_status(self, fetcher, fetch_config):
        """Verify error when API returns non-zero status in response body."""
        error_api_response = {
            "status": 1,
            "messages": "Invalid parameter",
        }
        mock_response = _mock_response(200, error_api_response)

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.return_value = mock_response
            mock_client_cls.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            with patch("asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(DataFetchError, match="API error"):
                    await fetcher.fetch(fetch_config)


class TestNetworkErrorHandling:
    """Test network timeout/connection error handling - validates requirement 1.5."""

    async def test_raises_on_timeout_after_retries(self, fetcher, fetch_config):
        """Verify DataFetchError on persistent timeout errors."""
        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.side_effect = httpx.TimeoutException("Connection timed out")
            mock_client_cls.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            with patch("asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(DataFetchError, match="HTTP error"):
                    await fetcher.fetch(fetch_config)

    async def test_raises_on_connection_error_after_retries(
        self, fetcher, fetch_config
    ):
        """Verify DataFetchError on persistent connection errors."""
        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.side_effect = httpx.ConnectError("Connection refused")
            mock_client_cls.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            with patch("asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(DataFetchError, match="HTTP error"):
                    await fetcher.fetch(fetch_config)

    async def test_retries_network_error_then_succeeds(
        self, fetcher, fetch_config, valid_api_response
    ):
        """Verify recovery after transient network errors."""
        success_response = _mock_response(200, valid_api_response)
        call_count = 0

        async def mock_get(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise httpx.ConnectError("Connection refused")
            return success_response

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.side_effect = mock_get
            mock_client_cls.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            with patch("asyncio.sleep", new_callable=AsyncMock):
                df = await fetcher.fetch(fetch_config)

        assert len(df) == 2
        assert call_count == 2


class TestMultiDayFetch:
    """Test multi-day fetch iteration - validates requirement 1.4, 1.5."""

    async def test_fetches_multiple_days(self, fetcher):
        """Verify fetcher iterates over each day in the date range."""
        config = FetchConfig(
            symbol=Symbol.BTC_JPY,
            interval=Interval.MIN_5,
            start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_date=datetime(2024, 1, 3, tzinfo=timezone.utc),
            max_retries=3,
            rate_limit_wait=0.01,
        )

        day1_response = {
            "status": 0,
            "data": [
                {
                    "openTime": "1704067200000",  # 2024-01-01 00:00:00 UTC
                    "open": "6500000",
                    "high": "6600000",
                    "low": "6400000",
                    "close": "6550000",
                    "volume": "1.5",
                }
            ],
        }
        day2_response = {
            "status": 0,
            "data": [
                {
                    "openTime": "1704153600000",  # 2024-01-02 00:00:00 UTC
                    "open": "6600000",
                    "high": "6700000",
                    "low": "6500000",
                    "close": "6650000",
                    "volume": "2.0",
                }
            ],
        }
        day3_response = {
            "status": 0,
            "data": [
                {
                    "openTime": "1704240000000",  # 2024-01-03 00:00:00 UTC
                    "open": "6700000",
                    "high": "6800000",
                    "low": "6600000",
                    "close": "6750000",
                    "volume": "2.5",
                }
            ],
        }

        call_count = 0
        responses = [day1_response, day2_response, day3_response]

        async def mock_get(*args, **kwargs):
            nonlocal call_count
            response = _mock_response(200, responses[call_count])
            call_count += 1
            return response

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.side_effect = mock_get
            mock_client_cls.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            df = await fetcher.fetch(config)

        # Should have fetched 3 days
        assert call_count == 3
        assert len(df) == 3

        # Verify data from each day is present
        assert df.iloc[0]["open"] == 6500000.0
        assert df.iloc[1]["open"] == 6600000.0
        assert df.iloc[2]["open"] == 6700000.0

    async def test_api_params_include_correct_date(self, fetcher, fetch_config):
        """Verify the API is called with correct parameters."""
        valid_response = {"status": 0, "data": []}
        mock_response = _mock_response(200, valid_response)

        captured_params = []

        async def mock_get(url, params=None, **kwargs):
            captured_params.append(params)
            return mock_response

        with patch("httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.get.side_effect = mock_get
            mock_client_cls.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            await fetcher.fetch(fetch_config)

        assert len(captured_params) == 1
        assert captured_params[0] == {
            "symbol": "BTC_JPY",
            "interval": "5min",
            "date": "20240101",
        }
