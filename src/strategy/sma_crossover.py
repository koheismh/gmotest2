"""SMA Crossover trading strategy implementation.

This module implements the Simple Moving Average (SMA) Crossover strategy,
which generates buy/sell signals based on the crossing of a short-period SMA
and a long-period SMA.

Parameters
----------
short_period : int, default=5
    The number of bars used to compute the short-term (fast) moving average.
    A smaller value makes the average more responsive to recent price changes.

long_period : int, default=20
    The number of bars used to compute the long-term (slow) moving average.
    A larger value smooths out noise and captures the broader trend.

Logic Overview
--------------
The strategy detects two types of crossover events:

- **Golden Cross (BUY)**: The short-period SMA crosses above the long-period
  SMA, indicating upward momentum. Specifically, the previous bar had
  short_sma <= long_sma, and the current bar has short_sma > long_sma.

- **Dead Cross (SELL)**: The short-period SMA crosses below the long-period
  SMA, indicating downward momentum. Specifically, the previous bar had
  short_sma >= long_sma, and the current bar has short_sma < long_sma.

- **HOLD**: When neither crossover condition is met, or when there is
  insufficient data to compute both SMAs.

Usage Example
-------------
.. code-block:: python

    import pandas as pd
    from src.strategy.sma_crossover import SmaCrossoverStrategy

    strategy = SmaCrossoverStrategy(short_period=5, long_period=20)

    # ohlcv_data is a DataFrame with columns: open, high, low, close, volume
    # and a DatetimeIndex named 'timestamp'
    signal = strategy.generate_signal(ohlcv_data)

    if signal.signal_type == SignalType.BUY:
        print(f"Golden cross at {signal.timestamp}, price={signal.price}")
    elif signal.signal_type == SignalType.SELL:
        print(f"Dead cross at {signal.timestamp}, price={signal.price}")
"""

from __future__ import annotations

import pandas as pd

from src.models import ParameterDef, Signal, SignalType
from src.strategy.base import BaseStrategy


class SmaCrossoverStrategy(BaseStrategy):
    """Short/Long SMA crossover strategy.

    Generates BUY signals on golden crosses (short SMA crosses above long SMA)
    and SELL signals on dead crosses (short SMA crosses below long SMA).

    Attributes:
        short_period: Period for the short (fast) moving average.
        long_period: Period for the long (slow) moving average.
    """

    def __init__(self, short_period: int = 5, long_period: int = 20):
        self.short_period = short_period
        self.long_period = long_period

    def name(self) -> str:
        """Return the strategy identifier.

        Returns:
            str: ``"sma_crossover"``
        """
        return "sma_crossover"

    @classmethod
    def parameters(cls) -> list[ParameterDef]:
        """Return parameter definitions for the SMA crossover strategy.

        Returns:
            list[ParameterDef]: Definitions for short_period and long_period.
        """
        return [
            ParameterDef("short_period", int, 5, "短期移動平均の期間"),
            ParameterDef("long_period", int, 20, "長期移動平均の期間"),
        ]

    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """Generate a signal based on SMA crossover detection.

        Computes the short-period and long-period simple moving averages on
        the close prices, then checks for golden cross (BUY) or dead cross
        (SELL) conditions by comparing the current and previous SMA values.

        Args:
            data: OHLCV DataFrame up to the current time point.

        Returns:
            Signal: BUY on golden cross, SELL on dead cross, HOLD otherwise.
        """
        last_row = data.iloc[-1]
        timestamp = last_row.name
        price = float(last_row["close"])

        # Need at least long_period + 1 bars to detect a crossover
        # (long_period bars for current SMA, plus one previous bar for comparison)
        if len(data) < self.long_period + 1:
            return Signal(
                signal_type=SignalType.HOLD,
                timestamp=timestamp,
                price=price,
                metadata={"reason": "insufficient_data"},
            )

        close = data["close"]

        # Current SMAs (using the last long_period and short_period bars)
        short_sma_current = float(close.iloc[-self.short_period :].mean())
        long_sma_current = float(close.iloc[-self.long_period :].mean())

        # Previous SMAs (excluding the last bar)
        short_sma_prev = float(close.iloc[-self.short_period - 1 : -1].mean())
        long_sma_prev = float(close.iloc[-self.long_period - 1 : -1].mean())

        # Golden cross: short SMA crosses above long SMA
        if short_sma_prev <= long_sma_prev and short_sma_current > long_sma_current:
            return Signal(
                signal_type=SignalType.BUY,
                timestamp=timestamp,
                price=price,
                metadata={
                    "short_sma": short_sma_current,
                    "long_sma": long_sma_current,
                    "crossover": "golden_cross",
                },
            )

        # Dead cross: short SMA crosses below long SMA
        if short_sma_prev >= long_sma_prev and short_sma_current < long_sma_current:
            return Signal(
                signal_type=SignalType.SELL,
                timestamp=timestamp,
                price=price,
                metadata={
                    "short_sma": short_sma_current,
                    "long_sma": long_sma_current,
                    "crossover": "dead_cross",
                },
            )

        # No crossover
        return Signal(
            signal_type=SignalType.HOLD,
            timestamp=timestamp,
            price=price,
            metadata={
                "short_sma": short_sma_current,
                "long_sma": long_sma_current,
            },
        )
