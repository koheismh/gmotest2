"""Property-based tests for Data Store module.

Tests data persistence correctness properties using Hypothesis.
"""

import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from src.data_store.store import DataStore
from src.models import Interval, StoreConfig, Symbol
from tests.generators import ohlcv_dataframes


# Feature: crypto-backtest-engine, Property 2: Data Deduplication on Merge
# **Validates: Requirements 2.3**


@st.composite
def overlapping_ohlcv_pair(draw: st.DrawFn) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate two OHLCV DataFrames with overlapping timestamp ranges.

    Creates two DataFrames where:
    - Both have valid OHLCV data
    - Their timestamp ranges overlap (share at least some timestamps)
    - Each may also have unique timestamps not present in the other
    """
    # Generate a starting timestamp
    start_ts = draw(
        st.datetimes(
            min_value=datetime(2020, 1, 1),
            max_value=datetime(2024, 6, 1),
            timezones=st.just(timezone.utc),
        )
    )

    # Total number of 5-min slots available for both DataFrames
    total_slots = draw(st.integers(min_value=10, max_value=100))

    # Decide the split point for overlapping
    # df1 covers slots [0, end1), df2 covers slots [start2, total_slots)
    # Overlap exists when start2 < end1
    end1 = draw(st.integers(min_value=5, max_value=total_slots))
    start2 = draw(st.integers(min_value=0, max_value=end1 - 1))

    # Generate all timestamps
    all_timestamps = pd.date_range(
        start=start_ts,
        periods=total_slots,
        freq="5min",
        tz="UTC",
    )

    ts1 = all_timestamps[:end1]
    ts2 = all_timestamps[start2:]

    # Generate OHLCV data for df1
    n1 = len(ts1)
    base_price1 = draw(st.floats(min_value=1000.0, max_value=5_000_000.0))
    open1 = np.full(n1, base_price1) + np.arange(n1) * 10.0
    close1 = open1 + draw(
        st.floats(min_value=-100.0, max_value=100.0)
    )
    high1 = np.maximum(open1, close1) + 50.0
    low1 = np.minimum(open1, close1) - 50.0
    low1 = np.maximum(low1, 50.0)
    volume1 = np.full(n1, draw(st.floats(min_value=0.1, max_value=100.0)))

    df1 = pd.DataFrame(
        {
            "open": open1,
            "high": high1,
            "low": low1,
            "close": close1,
            "volume": volume1,
        },
        index=ts1,
    )
    df1.index.name = "timestamp"

    # Generate OHLCV data for df2
    n2 = len(ts2)
    base_price2 = draw(st.floats(min_value=1000.0, max_value=5_000_000.0))
    open2 = np.full(n2, base_price2) + np.arange(n2) * 10.0
    close2 = open2 + draw(
        st.floats(min_value=-100.0, max_value=100.0)
    )
    high2 = np.maximum(open2, close2) + 50.0
    low2 = np.minimum(open2, close2) - 50.0
    low2 = np.maximum(low2, 50.0)
    volume2 = np.full(n2, draw(st.floats(min_value=0.1, max_value=100.0)))

    df2 = pd.DataFrame(
        {
            "open": open2,
            "high": high2,
            "low": low2,
            "close": close2,
            "volume": volume2,
        },
        index=ts2,
    )
    df2.index.name = "timestamp"

    return df1, df2


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
@given(data=overlapping_ohlcv_pair())
def test_data_deduplication_on_merge(data: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """Property 2: Saving two overlapping DataFrames to the same symbol/interval
    should produce a merged dataset with no duplicate timestamps, and the total
    unique timestamps should equal the union of both input timestamp sets.

    **Validates: Requirements 2.3**
    """
    df1, df2 = data

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = StoreConfig(base_dir=Path(tmp_dir))
        store = DataStore(config=config)
        symbol = Symbol.BTC_JPY
        interval = Interval.MIN_5

        # Save first DataFrame
        store.save(df1, symbol, interval)

        # Save second DataFrame (triggers merge with existing)
        store.save(df2, symbol, interval)

        # Load the merged result
        result = store.load(symbol, interval)

        # Assertion 1: No duplicate timestamps in result
        assert not result.index.duplicated().any(), (
            "Merged result contains duplicate timestamps"
        )

        # Assertion 2: Unique timestamps in result == union of unique timestamps
        # from both inputs
        expected_timestamps = df1.index.union(df2.index).unique().sort_values()
        result_timestamps = result.index.sort_values()

        assert len(result_timestamps) == len(expected_timestamps), (
            f"Expected {len(expected_timestamps)} unique timestamps, "
            f"got {len(result_timestamps)}"
        )

        # Verify the actual timestamp values match
        pd.testing.assert_index_equal(
            result_timestamps,
            expected_timestamps,
            check_names=False,
        )


# Feature: crypto-backtest-engine, Property 3: Date Range Filtering
# **Validates: Requirements 2.5**


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
@given(df=ohlcv_dataframes(min_rows=10, max_rows=100), data=st.data())
def test_data_store_date_range_filtering(df: pd.DataFrame, data) -> None:
    """For any stored OHLCV dataset and any valid sub-range [start, end],
    loading data with that range should return only rows where
    start <= timestamp <= end, and all such rows from the stored data
    should be present.

    **Validates: Requirements 2.5**
    """
    # The generated DataFrame has a sorted DatetimeIndex
    timestamps = df.index

    # Pick two random indices to define the sub-range [start, end]
    idx_start = data.draw(st.integers(min_value=0, max_value=len(timestamps) - 1))
    idx_end = data.draw(
        st.integers(min_value=idx_start, max_value=len(timestamps) - 1)
    )

    start_ts = timestamps[idx_start]
    end_ts = timestamps[idx_end]

    with tempfile.TemporaryDirectory() as tmp_dir:
        config = StoreConfig(base_dir=Path(tmp_dir))
        store = DataStore(config=config)

        symbol = Symbol.BTC_JPY
        interval = Interval.MIN_5

        # Save the full DataFrame
        store.save(df, symbol, interval)

        # Load with the date range filter
        loaded_df = store.load(
            symbol, interval, start=start_ts.to_pydatetime(), end=end_ts.to_pydatetime()
        )

        # Compute expected: rows from the original data where start <= timestamp <= end
        expected_mask = (df.index >= start_ts) & (df.index <= end_ts)
        expected_df = df[expected_mask]

        # Assert 1: all returned timestamps are within [start, end]
        assert (loaded_df.index >= start_ts).all(), (
            "Found timestamps before start_ts in loaded data"
        )
        assert (loaded_df.index <= end_ts).all(), (
            "Found timestamps after end_ts in loaded data"
        )

        # Assert 2: all timestamps from the original data within [start, end]
        # are present in the result (completeness)
        assert len(loaded_df) == len(expected_df), (
            f"Expected {len(expected_df)} rows but got {len(loaded_df)} rows"
        )
        pd.testing.assert_index_equal(loaded_df.index, expected_df.index)
