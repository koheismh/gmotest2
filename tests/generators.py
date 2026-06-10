"""Hypothesis custom generators for property-based testing.

Provides generators for OHLCV DataFrames, strategy parameters, trade lists,
and configuration objects used throughout the test suite.
"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from hypothesis import strategies as st
from hypothesis.extra.pandas import column, data_frames, range_indexes

from src.models import (
    CommonConfig,
    Interval,
    Signal,
    SignalType,
    Symbol,
    Trade,
)


# ---------------------------------------------------------------------------
# OHLCV DataFrame Generator
# ---------------------------------------------------------------------------


@st.composite
def ohlcv_dataframes(
    draw: st.DrawFn,
    min_rows: int = 10,
    max_rows: int = 500,
) -> pd.DataFrame:
    """Generate valid OHLCV DataFrames with sorted UTC timestamps, high >= low,
    and positive volume.

    Constraints:
    - Timestamps are sorted in ascending order with no duplicates (5-min freq)
    - high >= max(open, close) and low <= min(open, close)
    - All prices are positive
    - Volume is non-negative
    """
    n_rows = draw(st.integers(min_value=min_rows, max_value=max_rows))

    # Generate a starting timestamp in a reasonable range
    start_ts = draw(
        st.datetimes(
            min_value=datetime(2020, 1, 1),
            max_value=datetime(2024, 12, 1),
            timezones=st.just(timezone.utc),
        )
    )

    # Create sorted, unique timestamps at 5-minute intervals
    timestamps = pd.date_range(
        start=start_ts,
        periods=n_rows,
        freq="5min",
        tz="UTC",
    )

    # Generate base prices (positive, realistic crypto range)
    base_price = draw(st.floats(min_value=1000.0, max_value=10_000_000.0))
    price_changes = draw(
        st.lists(
            st.floats(min_value=-0.05, max_value=0.05),
            min_size=n_rows,
            max_size=n_rows,
        )
    )

    # Build price series from base + cumulative changes
    prices = np.array([base_price])
    for change in price_changes[1:]:
        next_price = prices[-1] * (1.0 + change)
        # Clamp to stay positive
        next_price = max(next_price, 100.0)
        prices = np.append(prices, next_price)

    # Generate open and close from the price series with slight variation
    open_prices = prices.copy()
    close_prices = prices * draw(
        st.lists(
            st.floats(min_value=0.995, max_value=1.005),
            min_size=n_rows,
            max_size=n_rows,
        )
    ).astype(float) if False else prices.copy()

    # Actually generate open/close with small perturbations
    open_offsets = np.array(
        draw(
            st.lists(
                st.floats(min_value=-0.01, max_value=0.01),
                min_size=n_rows,
                max_size=n_rows,
            )
        )
    )
    close_offsets = np.array(
        draw(
            st.lists(
                st.floats(min_value=-0.01, max_value=0.01),
                min_size=n_rows,
                max_size=n_rows,
            )
        )
    )

    open_prices = prices * (1.0 + open_offsets)
    close_prices = prices * (1.0 + close_offsets)

    # Ensure all prices stay positive
    open_prices = np.maximum(open_prices, 100.0)
    close_prices = np.maximum(close_prices, 100.0)

    # High must be >= max(open, close), low must be <= min(open, close)
    high_extras = np.array(
        draw(
            st.lists(
                st.floats(min_value=0.0, max_value=0.02),
                min_size=n_rows,
                max_size=n_rows,
            )
        )
    )
    low_extras = np.array(
        draw(
            st.lists(
                st.floats(min_value=0.0, max_value=0.02),
                min_size=n_rows,
                max_size=n_rows,
            )
        )
    )

    high_prices = np.maximum(open_prices, close_prices) * (1.0 + high_extras)
    low_prices = np.minimum(open_prices, close_prices) * (1.0 - low_extras)

    # Ensure low stays positive
    low_prices = np.maximum(low_prices, 50.0)

    # Generate volume (non-negative)
    volumes = np.array(
        draw(
            st.lists(
                st.floats(min_value=0.0, max_value=1000.0),
                min_size=n_rows,
                max_size=n_rows,
            )
        )
    )

    df = pd.DataFrame(
        {
            "open": open_prices,
            "high": high_prices,
            "low": low_prices,
            "close": close_prices,
            "volume": volumes,
        },
        index=timestamps,
    )
    df.index.name = "timestamp"

    return df


# ---------------------------------------------------------------------------
# Strategy Parameter Generators
# ---------------------------------------------------------------------------


@st.composite
def sma_params(draw: st.DrawFn) -> dict:
    """Generate valid SMA Crossover strategy parameters.

    Constraints:
    - short_period >= 2
    - long_period >= 10
    - short_period < long_period
    """
    short = draw(st.integers(min_value=2, max_value=50))
    long = draw(st.integers(min_value=short + 1, max_value=200))
    return {"short_period": short, "long_period": long}


@st.composite
def bollinger_params(draw: st.DrawFn) -> dict:
    """Generate valid Bollinger Bands strategy parameters.

    Constraints:
    - period >= 5
    - num_std > 0 (typically between 0.5 and 4.0)
    """
    period = draw(st.integers(min_value=5, max_value=100))
    num_std = draw(st.floats(min_value=0.5, max_value=4.0))
    return {"period": period, "num_std": num_std}


@st.composite
def rsi_params(draw: st.DrawFn) -> dict:
    """Generate valid RSI Mean Reversion strategy parameters.

    Constraints:
    - period >= 2
    - 0 < oversold < overbought < 100
    """
    period = draw(st.integers(min_value=2, max_value=50))
    oversold = draw(st.floats(min_value=5.0, max_value=45.0))
    overbought = draw(st.floats(min_value=oversold + 5.0, max_value=95.0))
    return {"period": period, "oversold": oversold, "overbought": overbought}


# ---------------------------------------------------------------------------
# Trade List Generator
# ---------------------------------------------------------------------------


@st.composite
def trade_lists(
    draw: st.DrawFn,
    min_trades: int = 1,
    max_trades: int = 100,
) -> list[Trade]:
    """Generate a list of Trade objects with valid fields.

    Constraints:
    - entry_time < exit_time
    - All prices are positive
    - fee and spread_cost are non-negative
    - PnL is consistent with entry/exit prices, side, fee, and spread
    """
    n_trades = draw(st.integers(min_value=min_trades, max_value=max_trades))

    # Start from a base time and advance chronologically
    base_time = draw(
        st.datetimes(
            min_value=datetime(2020, 1, 1),
            max_value=datetime(2024, 6, 1),
            timezones=st.just(timezone.utc),
        )
    )

    trades: list[Trade] = []
    current_time = base_time

    for _ in range(n_trades):
        # Advance time for entry
        entry_offset_minutes = draw(st.integers(min_value=5, max_value=60))
        entry_time = current_time + timedelta(minutes=entry_offset_minutes)

        # Advance time for exit (after entry)
        exit_offset_minutes = draw(st.integers(min_value=5, max_value=480))
        exit_time = entry_time + timedelta(minutes=exit_offset_minutes)

        # Generate prices
        entry_price = draw(st.floats(min_value=1000.0, max_value=10_000_000.0))
        exit_price = draw(st.floats(min_value=1000.0, max_value=10_000_000.0))

        # Side: BUY or SELL
        side = draw(st.sampled_from([SignalType.BUY, SignalType.SELL]))

        # Fee and spread
        fee_rate = draw(st.floats(min_value=0.0001, max_value=0.005))
        fee = entry_price * fee_rate
        spread_cost = draw(st.floats(min_value=0.0, max_value=500.0))

        # Calculate PnL based on side
        direction = 1.0 if side == SignalType.BUY else -1.0
        pnl = (exit_price - entry_price) * direction - fee - spread_cost

        trade = Trade(
            entry_time=entry_time,
            exit_time=exit_time,
            entry_price=entry_price,
            exit_price=exit_price,
            side=side,
            pnl=pnl,
            fee=fee,
            spread_cost=spread_cost,
        )
        trades.append(trade)

        # Move current time past exit for next trade
        current_time = exit_time

    return trades


# ---------------------------------------------------------------------------
# Config Generators
# ---------------------------------------------------------------------------


@st.composite
def valid_configs(draw: st.DrawFn) -> CommonConfig:
    """Generate valid CommonConfig objects.

    Constraints:
    - initial_capital > 0
    - start_date < end_date
    - fee_rate >= 0
    - spread >= 0
    """
    initial_capital = draw(st.floats(min_value=10000.0, max_value=100_000_000.0))
    symbol = draw(st.sampled_from(list(Symbol)))
    interval = draw(st.sampled_from(list(Interval)))

    start_date = draw(
        st.datetimes(
            min_value=datetime(2020, 1, 1),
            max_value=datetime(2024, 6, 1),
            timezones=st.just(timezone.utc),
        )
    )
    # Ensure end_date is after start_date (at least 1 day later)
    days_offset = draw(st.integers(min_value=1, max_value=365))
    end_date = start_date + timedelta(days=days_offset)

    fee_rate = draw(st.floats(min_value=0.0, max_value=0.01))
    spread = draw(st.floats(min_value=0.0, max_value=1000.0))

    return CommonConfig(
        initial_capital=initial_capital,
        symbol=symbol,
        interval=interval,
        start_date=start_date,
        end_date=end_date,
        fee_rate=fee_rate,
        spread=spread,
    )


@st.composite
def invalid_configs(draw: st.DrawFn) -> CommonConfig:
    """Generate CommonConfig objects with at least one invalid value.

    Invalid conditions (at least one will be present):
    - negative initial_capital
    - end_date before start_date
    - negative fee_rate
    - negative spread
    """
    # Choose which field(s) to invalidate
    invalid_field = draw(
        st.sampled_from(
            ["initial_capital", "dates", "fee_rate", "spread"]
        )
    )

    symbol = draw(st.sampled_from(list(Symbol)))
    interval = draw(st.sampled_from(list(Interval)))

    base_date = draw(
        st.datetimes(
            min_value=datetime(2020, 1, 1),
            max_value=datetime(2024, 6, 1),
            timezones=st.just(timezone.utc),
        )
    )

    if invalid_field == "initial_capital":
        # Negative or zero initial capital
        initial_capital = draw(st.floats(min_value=-1_000_000.0, max_value=-1.0))
        start_date = base_date
        end_date = base_date + timedelta(days=30)
        fee_rate = draw(st.floats(min_value=0.0, max_value=0.01))
        spread = draw(st.floats(min_value=0.0, max_value=1000.0))
    elif invalid_field == "dates":
        # end_date before or equal to start_date
        initial_capital = draw(st.floats(min_value=10000.0, max_value=100_000_000.0))
        start_date = base_date + timedelta(days=30)
        end_date = base_date  # end is before start
        fee_rate = draw(st.floats(min_value=0.0, max_value=0.01))
        spread = draw(st.floats(min_value=0.0, max_value=1000.0))
    elif invalid_field == "fee_rate":
        # Negative fee rate
        initial_capital = draw(st.floats(min_value=10000.0, max_value=100_000_000.0))
        start_date = base_date
        end_date = base_date + timedelta(days=30)
        fee_rate = draw(st.floats(min_value=-0.1, max_value=-0.0001))
        spread = draw(st.floats(min_value=0.0, max_value=1000.0))
    else:  # spread
        # Negative spread
        initial_capital = draw(st.floats(min_value=10000.0, max_value=100_000_000.0))
        start_date = base_date
        end_date = base_date + timedelta(days=30)
        fee_rate = draw(st.floats(min_value=0.0, max_value=0.01))
        spread = draw(st.floats(min_value=-1000.0, max_value=-1.0))

    return CommonConfig(
        initial_capital=initial_capital,
        symbol=symbol,
        interval=interval,
        start_date=start_date,
        end_date=end_date,
        fee_rate=fee_rate,
        spread=spread,
    )
