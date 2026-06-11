"""Property-based tests for Strategy modules.

Tests strategy signal generation correctness using Hypothesis.
"""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from hypothesis import given, settings, assume, HealthCheck
from hypothesis import strategies as st

from src.models import SignalType
from src.strategy.bollinger_bands import BollingerBandsStrategy
from src.strategy.sma_crossover import SmaCrossoverStrategy
from src.strategy.rsi_mean_reversion import RsiMeanReversionStrategy
from tests.generators import (
    bollinger_params,
    ohlcv_dataframes,
    rsi_params,
    sma_params,
)


# Feature: crypto-backtest-engine, Property 10: Bollinger Bands Signal Consistency
# **Validates: Requirements 4.4**


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
@given(params=bollinger_params())
def test_bollinger_bands_buy_signal_when_close_below_lower_band(params: dict) -> None:
    """Property 10 (BUY): For any OHLCV data where the close price touches or
    falls below the lower Bollinger Band, the strategy should generate a BUY signal.

    **Validates: Requirements 4.4**

    Approach: Create `period` bars with identical close prices. When all values
    in the rolling window are equal, std=0, so lower_band = upper_band = mean = close.
    The strategy checks `close <= lower_band` first, which is satisfied (equality).
    This guarantees a BUY signal for any valid period and num_std combination.
    """
    period = params["period"]
    num_std = params["num_std"]

    strategy = BollingerBandsStrategy(period=period, num_std=num_std)
    base_price = 50000.0

    # Create period bars all with the same close price.
    # rolling std = 0 → lower_band = mean = base_price
    # close = base_price <= lower_band = base_price → BUY
    n = period
    timestamps = pd.date_range(
        start=datetime(2023, 1, 1, tzinfo=timezone.utc),
        periods=n,
        freq="5min",
        tz="UTC",
    )
    closes = np.full(n, base_price)
    df = pd.DataFrame(
        {
            "open": closes.copy(),
            "high": closes + 10.0,
            "low": closes - 10.0,
            "close": closes,
            "volume": np.ones(n),
        },
        index=timestamps,
    )
    df.index.name = "timestamp"

    signal = strategy.generate_signal(df)

    # With std=0, lower_band = mean = base_price. close = base_price <= lower_band.
    assert signal.signal_type == SignalType.BUY, (
        f"Expected BUY signal when close equals lower band (std=0, all prices equal), "
        f"but got {signal.signal_type}. params={params}"
    )


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
@given(params=bollinger_params())
def test_bollinger_bands_sell_signal_when_close_above_upper_band(params: dict) -> None:
    """Property 10 (SELL): For any OHLCV data where the close price touches or
    exceeds the upper Bollinger Band, the strategy should generate a SELL signal.

    **Validates: Requirements 4.4**

    Approach: Create `period + 1` bars where the first `period` bars have a low
    stable price and the last bar has a much higher price. The rolling window at
    the last bar contains (period-1) low bars + 1 high bar. For the SELL condition
    to be satisfiable with a single outlier, num_std < (period-1)/sqrt(period)
    must hold. We use assume() to filter valid parameter combinations.
    """
    period = params["period"]
    num_std = params["num_std"]

    # Mathematical constraint: a single high outlier in a window of size p
    # can only exceed the upper band when num_std < (p-1)/sqrt(p).
    assume((period - 1) / np.sqrt(period) > num_std)

    strategy = BollingerBandsStrategy(period=period, num_std=num_std)
    base_price = 50000.0
    # Set final close far above base to guarantee it exceeds upper band
    final_close = base_price * 5.0

    # Build period+1 bars: first period at base_price, last at final_close.
    # Window at last bar = last `period` values = (period-1) at base + 1 at final.
    n_total = period + 1
    timestamps = pd.date_range(
        start=datetime(2023, 1, 1, tzinfo=timezone.utc),
        periods=n_total,
        freq="5min",
        tz="UTC",
    )

    closes = np.full(n_total, base_price)
    closes[-1] = final_close

    df = pd.DataFrame(
        {
            "open": closes.copy(),
            "high": np.maximum(closes, final_close) + 10.0,
            "low": np.minimum(closes, base_price) - 10.0,
            "close": closes,
            "volume": np.ones(n_total),
        },
        index=timestamps,
    )
    df.index.name = "timestamp"

    # Verify precondition: final_close >= upper_band
    close_series = df["close"]
    rolling_mean = float(close_series.rolling(window=period).mean().iloc[-1])
    rolling_std = float(close_series.rolling(window=period).std().iloc[-1])
    upper_band = rolling_mean + num_std * rolling_std

    assert final_close >= upper_band, (
        f"Test setup error: final_close ({final_close}) should be >= "
        f"upper_band ({upper_band}). params={params}"
    )

    signal = strategy.generate_signal(df)

    assert signal.signal_type == SignalType.SELL, (
        f"Expected SELL signal when close ({final_close}) >= upper band ({upper_band:.2f}), "
        f"but got {signal.signal_type}. params={params}"
    )


# ---------------------------------------------------------------------------
# Feature: crypto-backtest-engine, Property 12: Strategy Serialization Round Trip
# ---------------------------------------------------------------------------
# "For any strategy instance with valid parameters, serializing via to_dict()
# and then deserializing via from_dict() should produce a strategy that
# generates identical signals for the same input data."
#
# **Validates: Requirements 4.7**
# ---------------------------------------------------------------------------


class TestStrategySerializationRoundTrip:
    """Property 12: Strategy Serialization Round Trip.

    **Validates: Requirements 4.7**
    """

    @settings(max_examples=100, suppress_health_check=[HealthCheck.large_base_example])
    @given(params=sma_params(), data=ohlcv_dataframes(min_rows=50, max_rows=100))
    def test_sma_crossover_serialization_round_trip(self, params, data):
        """SmaCrossover: serialize → deserialize produces identical signals."""
        strategy = SmaCrossoverStrategy(
            short_period=params["short_period"],
            long_period=params["long_period"],
        )

        serialized = strategy.to_dict()
        restored = SmaCrossoverStrategy.from_dict(serialized)

        original_signal = strategy.generate_signal(data)
        restored_signal = restored.generate_signal(data)

        assert original_signal.signal_type == restored_signal.signal_type

    @settings(max_examples=100, suppress_health_check=[HealthCheck.large_base_example])
    @given(params=bollinger_params(), data=ohlcv_dataframes(min_rows=50, max_rows=100))
    def test_bollinger_bands_serialization_round_trip(self, params, data):
        """BollingerBands: serialize → deserialize produces identical signals."""
        strategy = BollingerBandsStrategy(
            period=params["period"],
            num_std=params["num_std"],
        )

        serialized = strategy.to_dict()
        restored = BollingerBandsStrategy.from_dict(serialized)

        original_signal = strategy.generate_signal(data)
        restored_signal = restored.generate_signal(data)

        assert original_signal.signal_type == restored_signal.signal_type

    @settings(max_examples=100, suppress_health_check=[HealthCheck.large_base_example])
    @given(params=rsi_params(), data=ohlcv_dataframes(min_rows=51, max_rows=100))
    def test_rsi_mean_reversion_serialization_round_trip(self, params, data):
        """RsiMeanReversion: serialize → deserialize produces identical signals."""
        strategy = RsiMeanReversionStrategy(
            period=params["period"],
            oversold=params["oversold"],
            overbought=params["overbought"],
        )

        serialized = strategy.to_dict()
        restored = RsiMeanReversionStrategy.from_dict(serialized)

        original_signal = strategy.generate_signal(data)
        restored_signal = restored.generate_signal(data)

        assert original_signal.signal_type == restored_signal.signal_type
