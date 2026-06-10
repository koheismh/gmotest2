"""Bollinger Bands mean-reversion strategy.

This module implements the :class:`BollingerBandsStrategy`, a mean-reversion
trading strategy based on Bollinger Bands. When the price touches or falls
below the lower band, it generates a BUY signal (expecting a bounce back
toward the mean). When the price touches or exceeds the upper band, it
generates a SELL signal (expecting a pullback toward the mean).

Parameters
----------
period : int, default 20
    The lookback window (number of bars) used to compute the Simple Moving
    Average (middle band) and the rolling standard deviation.
num_std : float, default 2.0
    The number of standard deviations above/below the middle band used to
    define the upper and lower Bollinger Bands.

Signal Logic
------------
1. Compute the middle band as the SMA of the close prices over ``period`` bars.
2. Compute the rolling standard deviation of close prices over ``period`` bars.
3. Upper band = middle + num_std × standard deviation.
4. Lower band = middle − num_std × standard deviation.
5. If not enough data for the period, return HOLD.
6. If close ≤ lower band → BUY (price at or below lower band).
7. If close ≥ upper band → SELL (price at or above upper band).
8. Otherwise → HOLD.

Usage Example
-------------
.. code-block:: python

    import pandas as pd
    from src.strategy.bollinger_bands import BollingerBandsStrategy

    strategy = BollingerBandsStrategy(period=20, num_std=2.0)

    # ohlcv_data is a DataFrame with columns: open, high, low, close, volume
    # and a sorted DatetimeIndex named 'timestamp'
    signal = strategy.generate_signal(ohlcv_data)
    print(signal.signal_type)  # BUY, SELL, or HOLD
"""

from __future__ import annotations

import pandas as pd

from src.models import ParameterDef, Signal, SignalType
from src.strategy.base import BaseStrategy


class BollingerBandsStrategy(BaseStrategy):
    """Bollinger Bands mean-reversion strategy.

    Generates BUY signals when the close price touches or falls below the
    lower Bollinger Band, and SELL signals when it touches or exceeds the
    upper band. Otherwise returns HOLD.

    Attributes:
        period: Lookback window for the SMA and standard deviation calculation.
        num_std: Number of standard deviations for band width.
    """

    def __init__(self, period: int = 20, num_std: float = 2.0):
        self.period = period
        self.num_std = num_std

    def name(self) -> str:
        """Return the strategy identifier.

        Returns:
            str: ``"bollinger_bands"``
        """
        return "bollinger_bands"

    @classmethod
    def parameters(cls) -> list[ParameterDef]:
        """Return parameter definitions for this strategy.

        Returns:
            list[ParameterDef]: Definitions for ``period`` and ``num_std``.
        """
        return [
            ParameterDef("period", int, 20, "移動平均の期間"),
            ParameterDef("num_std", float, 2.0, "標準偏差の倍数"),
        ]

    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """Generate a trading signal based on Bollinger Bands.

        Computes the middle band (SMA), upper band, and lower band from the
        close prices. Compares the latest close price against the bands to
        decide the signal.

        Args:
            data: OHLCV DataFrame with data up to the current time point.
                  Must have a ``close`` column and a sorted DatetimeIndex.

        Returns:
            Signal: BUY if close <= lower band, SELL if close >= upper band,
                    HOLD otherwise (or if insufficient data).
        """
        last_row = data.iloc[-1]
        timestamp = last_row.name
        price = float(last_row["close"])

        # Not enough data to compute the bands
        if len(data) < self.period:
            return Signal(
                signal_type=SignalType.HOLD,
                timestamp=timestamp,
                price=price,
            )

        close = data["close"]

        # Compute Bollinger Bands components
        middle = close.rolling(window=self.period).mean()
        std = close.rolling(window=self.period).std()

        current_middle = float(middle.iloc[-1])
        current_std = float(std.iloc[-1])
        upper_band = current_middle + self.num_std * current_std
        lower_band = current_middle - self.num_std * current_std

        # Determine signal
        if price <= lower_band:
            signal_type = SignalType.BUY
        elif price >= upper_band:
            signal_type = SignalType.SELL
        else:
            signal_type = SignalType.HOLD

        return Signal(
            signal_type=signal_type,
            timestamp=timestamp,
            price=price,
            metadata={
                "middle_band": current_middle,
                "upper_band": upper_band,
                "lower_band": lower_band,
                "std": current_std,
            },
        )
