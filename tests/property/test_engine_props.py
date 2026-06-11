"""Property-based tests for Backtest Engine module.

Tests engine correctness properties using Hypothesis.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
from hypothesis import given, settings, HealthCheck

from src.engine.engine import BacktestEngine
from src.models import (
    BacktestConfig,
    Interval,
    ParameterDef,
    Signal,
    SignalType,
    Symbol,
)
from src.strategy.base import BaseStrategy
from tests.generators import ohlcv_dataframes


# ---------------------------------------------------------------------------
# Helper Strategy: Alternating BUY/SELL signals
# ---------------------------------------------------------------------------


class AlternateBuySellStrategy(BaseStrategy):
    """Strategy that generates alternating BUY and SELL signals.

    After a short warmup period, emits BUY on even signal counts and SELL
    on odd signal counts. This guarantees trades are generated for testing
    engine properties.
    """

    def __init__(self, warmup: int = 3):
        self.warmup = warmup
        self._signal_count = 0

    def name(self) -> str:
        return "alternate_buy_sell"

    @classmethod
    def parameters(cls) -> list[ParameterDef]:
        return [
            ParameterDef("warmup", int, 3, "Bars to wait before first signal"),
        ]

    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """Generate alternating BUY/SELL signals after warmup period."""
        last_row = data.iloc[-1]
        timestamp = last_row.name
        price = float(last_row["close"])

        if len(data) <= self.warmup:
            return Signal(
                signal_type=SignalType.HOLD,
                timestamp=timestamp,
                price=price,
            )

        # Alternate between BUY and SELL
        if self._signal_count % 2 == 0:
            signal_type = SignalType.BUY
        else:
            signal_type = SignalType.SELL

        self._signal_count += 1

        return Signal(
            signal_type=signal_type,
            timestamp=timestamp,
            price=price,
        )


# ---------------------------------------------------------------------------
# Feature: crypto-backtest-engine, Property 4: Chronological Trade Execution
# **Validates: Requirements 3.1**
# ---------------------------------------------------------------------------


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
@given(df=ohlcv_dataframes(min_rows=50))
def test_chronological_trade_execution(df: pd.DataFrame) -> None:
    """Property 4: For any valid OHLCV data and strategy, all trades produced
    by the backtest engine should have entry timestamps in strictly
    non-decreasing order, consistent with the chronological order of the
    input data.

    **Validates: Requirements 3.1**
    """
    strategy = AlternateBuySellStrategy(warmup=3)

    config = BacktestConfig(
        initial_capital=1_000_000.0,
        symbol=Symbol.BTC_JPY,
        interval=Interval.MIN_5,
        start_date=datetime(2020, 1, 1, tzinfo=timezone.utc),
        end_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
        fee_rate=0.0005,
        spread=100.0,
    )

    engine = BacktestEngine()
    result = engine.run(strategy, df, config)

    trades = result.trades

    if len(trades) == 0:
        # No trades to validate; property trivially holds
        return

    # Assert: all trade entry_times are in non-decreasing order
    for i in range(1, len(trades)):
        assert trades[i].entry_time >= trades[i - 1].entry_time, (
            f"Trade {i} entry_time ({trades[i].entry_time}) is before "
            f"trade {i-1} entry_time ({trades[i-1].entry_time}). "
            f"Trades must be in chronological (non-decreasing) order."
        )

    # Assert: all trade exit_times are after their respective entry_times
    for i, trade in enumerate(trades):
        if trade.exit_time is not None:
            assert trade.exit_time >= trade.entry_time, (
                f"Trade {i} exit_time ({trade.exit_time}) is before "
                f"its entry_time ({trade.entry_time}). "
                f"Exit must be at or after entry."
            )


# Feature: crypto-backtest-engine, Property 5: Trade Cost Calculation Invariant


class AlternatingSignalStrategy(BaseStrategy):
    """A strategy that alternates between BUY and SELL signals to produce trades.

    Generates a BUY on even calls and SELL on odd calls (after a warmup period),
    ensuring we always get completed trades for cost verification.
    """

    def __init__(self, warmup: int = 2) -> None:
        self._call_count = 0
        self._warmup = warmup

    def name(self) -> str:
        return "alternating_signal"

    @classmethod
    def parameters(cls) -> list[ParameterDef]:
        return []

    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """Alternate BUY/SELL after warmup period to generate trades."""
        self._call_count += 1
        last_row = data.iloc[-1]
        timestamp = last_row.name
        price = float(last_row["close"])

        if self._call_count <= self._warmup:
            signal_type = SignalType.HOLD
        elif (self._call_count - self._warmup) % 2 == 1:
            signal_type = SignalType.BUY
        else:
            signal_type = SignalType.SELL

        return Signal(
            signal_type=signal_type,
            timestamp=timestamp,
            price=price,
        )


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
@given(df=ohlcv_dataframes(min_rows=20, max_rows=200))
def test_trade_cost_calculation_invariant(df: pd.DataFrame) -> None:
    """Property 5: For any trade produced by the backtest engine, the recorded
    fee should equal the trade's notional value multiplied by the configured
    fee_rate, and the recorded spread_cost should equal the configured spread
    value (both within floating-point tolerance).

    Specifically:
    - fee == entry_price * fee_rate + exit_price * fee_rate
    - spread_cost == spread * 2 (entry + exit spread)

    **Validates: Requirements 3.2, 3.3**
    """
    engine = BacktestEngine()
    strategy = AlternatingSignalStrategy(warmup=2)

    fee_rate = 0.0005
    spread = 150.0

    config = BacktestConfig(
        initial_capital=1_000_000.0,
        symbol=Symbol.BTC_JPY,
        interval=Interval.MIN_5,
        start_date=datetime(2020, 1, 1, tzinfo=timezone.utc),
        end_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
        fee_rate=fee_rate,
        spread=spread,
    )

    result = engine.run(strategy, df, config)

    # We need at least one completed trade to verify costs
    assert len(result.trades) > 0, (
        "Expected at least one completed trade from AlternatingSignalStrategy"
    )

    for i, trade in enumerate(result.trades):
        # Verify fee calculation: fee == entry_price * fee_rate + exit_price * fee_rate
        expected_fee = trade.entry_price * fee_rate + trade.exit_price * fee_rate
        assert abs(trade.fee - expected_fee) < 1e-6, (
            f"Trade {i}: fee={trade.fee}, expected={expected_fee} "
            f"(entry_price={trade.entry_price}, exit_price={trade.exit_price}, "
            f"fee_rate={fee_rate})"
        )

        # Verify spread cost: spread_cost == spread * 2 (entry + exit)
        expected_spread_cost = spread * 2
        assert abs(trade.spread_cost - expected_spread_cost) < 1e-6, (
            f"Trade {i}: spread_cost={trade.spread_cost}, "
            f"expected={expected_spread_cost} (spread={spread})"
        )
