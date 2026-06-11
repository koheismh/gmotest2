"""RSI Mean Reversion strategy implementation.

This module implements an RSI (Relative Strength Index) based mean reversion
trading strategy. RSI measures the magnitude of recent price changes to
evaluate overbought or oversold conditions.

Parameters
----------
period : int, default 14
    The lookback period for RSI calculation. A standard value is 14 bars.
    Shorter periods make the indicator more sensitive to recent price moves.
oversold : float, default 30.0
    The RSI threshold below which the asset is considered oversold,
    triggering a BUY signal. Typical values range from 20 to 35.
overbought : float, default 70.0
    The RSI threshold above which the asset is considered overbought,
    triggering a SELL signal. Typical values range from 65 to 80.

Logic Overview
--------------
1. Calculate price changes as the difference of consecutive close prices.
2. Separate gains (positive changes) and losses (absolute negative changes).
3. Compute rolling average gain and average loss over the specified period.
4. Calculate RS (Relative Strength) = avg_gain / avg_loss.
5. Derive RSI = 100 - (100 / (1 + RS)).
6. Generate signals:
   - RSI < oversold → BUY (price is likely to revert upward)
   - RSI > overbought → SELL (price is likely to revert downward)
   - Otherwise → HOLD

Usage Example
-------------
.. code-block:: python

    import pandas as pd
    from src.strategy.rsi_mean_reversion import RsiMeanReversionStrategy

    strategy = RsiMeanReversionStrategy(period=14, oversold=30.0, overbought=70.0)

    # ohlcv_data is a DataFrame with columns: open, high, low, close, volume
    # and a DatetimeIndex named 'timestamp'
    signal = strategy.generate_signal(ohlcv_data)
    print(signal.signal_type)  # BUY, SELL, or HOLD
"""

from __future__ import annotations

import pandas as pd

from src.models import ParameterDef, Signal, SignalType
from src.strategy.base import BaseStrategy


class RsiMeanReversionStrategy(BaseStrategy):
    """RSIベースの逆張り戦略。

    RSI（相対力指数）が売られすぎ水準を下回った場合にBUYシグナル、
    買われすぎ水準を上回った場合にSELLシグナルを生成する。

    Attributes:
        period: RSI計算期間（デフォルト: 14）
        oversold: 売られすぎ閾値（デフォルト: 30.0）
        overbought: 買われすぎ閾値（デフォルト: 70.0）
    """

    def __init__(
        self,
        period: int = 14,
        oversold: float = 30.0,
        overbought: float = 70.0,
    ):
        self.period = period
        self.oversold = oversold
        self.overbought = overbought

    def name(self) -> str:
        """Return the strategy identifier.

        Returns:
            str: ``"rsi_mean_reversion"``
        """
        return "rsi_mean_reversion"

    @classmethod
    def parameters(cls) -> list[ParameterDef]:
        """Return parameter definitions for the RSI strategy.

        Returns:
            list[ParameterDef]: Three parameters - period, oversold, overbought.
        """
        return [
            ParameterDef("period", int, 14, "RSI計算期間"),
            ParameterDef("oversold", float, 30.0, "売られすぎ閾値"),
            ParameterDef("overbought", float, 70.0, "買われすぎ閾値"),
        ]

    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """Generate a trading signal based on RSI value.

        Computes the RSI from closing prices and returns BUY when oversold,
        SELL when overbought, or HOLD otherwise.

        Args:
            data: OHLCV DataFrame with DatetimeIndex. Must have a ``close``
                  column. At least ``period + 1`` rows are needed to compute
                  a valid RSI value.

        Returns:
            Signal: Trading signal with RSI value in metadata.
        """
        last_row = data.iloc[-1]
        timestamp = last_row.name
        price = last_row["close"]

        # Need at least period + 1 rows to compute RSI
        if len(data) < self.period + 1:
            return Signal(
                signal_type=SignalType.HOLD,
                timestamp=timestamp,
                price=price,
                metadata={"rsi": None, "reason": "insufficient_data"},
            )

        # Calculate price changes
        closes = data["close"]
        changes = closes.diff()

        # Separate gains and losses
        gains = changes.clip(lower=0)
        losses = (-changes.clip(upper=0))

        # Calculate rolling averages over the period
        avg_gain = gains.rolling(window=self.period).mean()
        avg_loss = losses.rolling(window=self.period).mean()

        # Get the latest values
        current_avg_gain = avg_gain.iloc[-1]
        current_avg_loss = avg_loss.iloc[-1]

        # Calculate RSI
        if current_avg_loss == 0:
            # No losses means RSI is 100 (extremely overbought)
            rsi = 100.0
        else:
            rs = current_avg_gain / current_avg_loss
            rsi = 100.0 - (100.0 / (1.0 + rs))

        # Generate signal based on RSI thresholds
        if rsi < self.oversold:
            signal_type = SignalType.BUY
        elif rsi > self.overbought:
            signal_type = SignalType.SELL
        else:
            signal_type = SignalType.HOLD

        return Signal(
            signal_type=signal_type,
            timestamp=timestamp,
            price=price,
            metadata={"rsi": rsi},
        )
