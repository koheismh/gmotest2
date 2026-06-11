"""Unit tests for DataStore with Parquet persistence."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from pathlib import Path

from src.data_store import DataStore
from src.exceptions import CorruptedDataError, DataStoreError
from src.models import Interval, StoreConfig, Symbol


@pytest.fixture
def tmp_store(tmp_path) -> DataStore:
    """DataStore instance with a temp directory."""
    config = StoreConfig(base_dir=tmp_path / "data")
    return DataStore(config)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Simple OHLCV DataFrame for testing."""
    timestamps = pd.date_range("2024-01-01", periods=10, freq="5min", tz="UTC")
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "open": np.random.uniform(4000000, 6000000, 10),
            "high": np.random.uniform(4000000, 6000000, 10),
            "low": np.random.uniform(4000000, 6000000, 10),
            "close": np.random.uniform(4000000, 6000000, 10),
            "volume": np.random.uniform(0, 100, 10),
        },
        index=timestamps,
    )
    df.index.name = "timestamp"
    return df


class TestDataStoreSave:
    """Tests for DataStore.save()."""

    def test_save_creates_parquet_file(self, tmp_store, sample_df):
        path = tmp_store.save(sample_df, Symbol.BTC_JPY, Interval.MIN_5)
        assert path.exists()
        assert path.suffix == ".parquet"

    def test_save_directory_structure(self, tmp_store, sample_df):
        path = tmp_store.save(sample_df, Symbol.BTC_JPY, Interval.MIN_5)
        expected = tmp_store.config.base_dir / "BTC_JPY" / "5min" / "data.parquet"
        assert path == expected

    def test_save_empty_df_raises(self, tmp_store):
        empty_df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        with pytest.raises(DataStoreError, match="empty"):
            tmp_store.save(empty_df, Symbol.BTC_JPY, Interval.MIN_5)

    def test_save_merges_with_existing(self, tmp_store):
        # First batch
        ts1 = pd.date_range("2024-01-01", periods=5, freq="5min", tz="UTC")
        df1 = pd.DataFrame(
            {"open": [1.0] * 5, "high": [2.0] * 5, "low": [0.5] * 5, "close": [1.5] * 5, "volume": [10.0] * 5},
            index=ts1,
        )
        df1.index.name = "timestamp"

        # Second batch (overlapping + new)
        ts2 = pd.date_range("2024-01-01 00:20:00", periods=5, freq="5min", tz="UTC")
        df2 = pd.DataFrame(
            {"open": [2.0] * 5, "high": [3.0] * 5, "low": [1.5] * 5, "close": [2.5] * 5, "volume": [20.0] * 5},
            index=ts2,
        )
        df2.index.name = "timestamp"

        tmp_store.save(df1, Symbol.BTC_JPY, Interval.MIN_5)
        tmp_store.save(df2, Symbol.BTC_JPY, Interval.MIN_5)

        loaded = tmp_store.load(Symbol.BTC_JPY, Interval.MIN_5)
        # ts1 has: 00:00, 00:05, 00:10, 00:15, 00:20
        # ts2 has: 00:20, 00:25, 00:30, 00:35, 00:40
        # Union: 00:00, 00:05, 00:10, 00:15, 00:20, 00:25, 00:30, 00:35, 00:40 = 9 rows
        assert len(loaded) == 9

    def test_save_deduplicates_timestamps(self, tmp_store):
        ts = pd.date_range("2024-01-01", periods=5, freq="5min", tz="UTC")
        df = pd.DataFrame(
            {"open": [1.0] * 5, "high": [2.0] * 5, "low": [0.5] * 5, "close": [1.5] * 5, "volume": [10.0] * 5},
            index=ts,
        )
        df.index.name = "timestamp"

        tmp_store.save(df, Symbol.BTC_JPY, Interval.MIN_5)
        tmp_store.save(df, Symbol.BTC_JPY, Interval.MIN_5)

        loaded = tmp_store.load(Symbol.BTC_JPY, Interval.MIN_5)
        assert len(loaded) == 5  # No duplicates


class TestDataStoreLoad:
    """Tests for DataStore.load()."""

    def test_load_nonexistent_raises(self, tmp_store):
        with pytest.raises(DataStoreError, match="No data found"):
            tmp_store.load(Symbol.BTC_JPY, Interval.MIN_5)

    def test_load_returns_sorted_dataframe(self, tmp_store, sample_df):
        tmp_store.save(sample_df, Symbol.BTC_JPY, Interval.MIN_5)
        loaded = tmp_store.load(Symbol.BTC_JPY, Interval.MIN_5)
        assert loaded.index.is_monotonic_increasing

    def test_load_with_start_filter(self, tmp_store, sample_df):
        tmp_store.save(sample_df, Symbol.BTC_JPY, Interval.MIN_5)
        start = datetime(2024, 1, 1, 0, 25, tzinfo=timezone.utc)
        loaded = tmp_store.load(Symbol.BTC_JPY, Interval.MIN_5, start=start)
        assert all(loaded.index >= pd.Timestamp(start))

    def test_load_with_end_filter(self, tmp_store, sample_df):
        tmp_store.save(sample_df, Symbol.BTC_JPY, Interval.MIN_5)
        end = datetime(2024, 1, 1, 0, 25, tzinfo=timezone.utc)
        loaded = tmp_store.load(Symbol.BTC_JPY, Interval.MIN_5, end=end)
        assert all(loaded.index <= pd.Timestamp(end))

    def test_load_with_start_and_end_filter(self, tmp_store, sample_df):
        tmp_store.save(sample_df, Symbol.BTC_JPY, Interval.MIN_5)
        start = datetime(2024, 1, 1, 0, 10, tzinfo=timezone.utc)
        end = datetime(2024, 1, 1, 0, 30, tzinfo=timezone.utc)
        loaded = tmp_store.load(Symbol.BTC_JPY, Interval.MIN_5, start=start, end=end)
        assert all(loaded.index >= pd.Timestamp(start))
        assert all(loaded.index <= pd.Timestamp(end))

    def test_load_corrupted_file_raises(self, tmp_store):
        file_path = tmp_store._get_file_path(Symbol.BTC_JPY, Interval.MIN_5)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text("this is not a parquet file")
        with pytest.raises(CorruptedDataError):
            tmp_store.load(Symbol.BTC_JPY, Interval.MIN_5)


class TestDataStoreGetAvailableRange:
    """Tests for DataStore.get_available_range()."""

    def test_no_data_returns_none(self, tmp_store):
        result = tmp_store.get_available_range(Symbol.BTC_JPY, Interval.MIN_5)
        assert result is None

    def test_returns_min_max_timestamps(self, tmp_store, sample_df):
        tmp_store.save(sample_df, Symbol.BTC_JPY, Interval.MIN_5)
        result = tmp_store.get_available_range(Symbol.BTC_JPY, Interval.MIN_5)
        assert result is not None
        min_ts, max_ts = result
        assert min_ts == sample_df.index.min().to_pydatetime()
        assert max_ts == sample_df.index.max().to_pydatetime()


class TestDataStoreValidate:
    """Tests for DataStore.validate()."""

    def test_validate_valid_file(self, tmp_store, sample_df):
        tmp_store.save(sample_df, Symbol.BTC_JPY, Interval.MIN_5)
        assert tmp_store.validate(Symbol.BTC_JPY, Interval.MIN_5) is True

    def test_validate_nonexistent_raises(self, tmp_store):
        with pytest.raises(CorruptedDataError, match="does not exist"):
            tmp_store.validate(Symbol.BTC_JPY, Interval.MIN_5)

    def test_validate_corrupted_file_raises(self, tmp_store):
        file_path = tmp_store._get_file_path(Symbol.BTC_JPY, Interval.MIN_5)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text("corrupted content")
        with pytest.raises(CorruptedDataError):
            tmp_store.validate(Symbol.BTC_JPY, Interval.MIN_5)

    def test_validate_missing_columns_raises(self, tmp_store):
        file_path = tmp_store._get_file_path(Symbol.BTC_JPY, Interval.MIN_5)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        # Save a valid Parquet but with wrong columns
        ts = pd.date_range("2024-01-01", periods=5, freq="5min", tz="UTC")
        df = pd.DataFrame({"foo": [1] * 5, "bar": [2] * 5}, index=ts)
        df.index.name = "timestamp"
        df.to_parquet(file_path)
        with pytest.raises(CorruptedDataError, match="Missing required columns"):
            tmp_store.validate(Symbol.BTC_JPY, Interval.MIN_5)


class TestDataStoreMultipleSymbols:
    """Tests for multiple symbol/interval combinations."""

    def test_different_symbols_stored_separately(self, tmp_store, sample_df):
        tmp_store.save(sample_df, Symbol.BTC_JPY, Interval.MIN_5)
        tmp_store.save(sample_df, Symbol.ETH_JPY, Interval.MIN_5)

        btc_path = tmp_store._get_file_path(Symbol.BTC_JPY, Interval.MIN_5)
        eth_path = tmp_store._get_file_path(Symbol.ETH_JPY, Interval.MIN_5)
        assert btc_path.exists()
        assert eth_path.exists()
        assert btc_path != eth_path

    def test_different_intervals_stored_separately(self, tmp_store, sample_df):
        tmp_store.save(sample_df, Symbol.BTC_JPY, Interval.MIN_5)
        tmp_store.save(sample_df, Symbol.BTC_JPY, Interval.MIN_15)

        path_5m = tmp_store._get_file_path(Symbol.BTC_JPY, Interval.MIN_5)
        path_15m = tmp_store._get_file_path(Symbol.BTC_JPY, Interval.MIN_15)
        assert path_5m.exists()
        assert path_15m.exists()
        assert path_5m != path_15m
