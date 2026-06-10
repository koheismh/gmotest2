"""Unit tests for BacktestEngine.

Tests cover:
- Basic execution loop with BUY/SELL signals
- No look-ahead bias (strategy receives only historical data)
- Fee and spread cost calculation
- Position management (long open/close, short open/close)
- Equity curve tracking
- Edge cases (empty data, no trades, all HOLD signals)
"""

import pandas as pd
import numpy as np
import pytest
from datetime import datetime, timezone

from src.engine.engine import BacktestEngine
from src.exceptions import InsufficientDataError
from src.models import (
    BacktestConfig,
    BacktestResult,
    Signal,
    SignalType,
    Trade,
    Symbol,
    Interval,
    ParameterDef,
)
from src.strategy.base import BaseStrategy


# --- Test Strategies ---


class AlwaysHoldStrategy(BaseStrategy):
    """Strategy that always returns HOLD."""

    def name(self) -> str:
        return "always_hold"

    @classmethod
    def parameters(cls) -> list[ParameterDef]:
        return []

    def generate_signal(self, data: pd.DataFrame) -> Signal:
        last = data.iloc[-1]
        return Signal(SignalType.HOLD, data.index[-1], float(last["close"]))


class BuyThenSellStrategy(BaseStrategy):
    """Buy at bar 5, sell at bar 10."""

    def __init__(self):
        self.buy_at = 5
        self.sell_at = 10

    def name(self) -> str:
        return "buy_then_sell"

    @classmethod
    def parameters(cls) -> list[ParameterDef]:
        return []

    def generate_signal(self, data: pd.DataFrame) -> Signal:
        last = data.iloc[-1]
        bar_idx = len(data) - 1
        if bar_idx == self.buy_at:
            return Signal(SignalType.BUY, data.index[-1], float(last["close"]))
        elif bar_idx == self.sell_at:
            return Signal(SignalType.SELL, data.index[-1], float(last["close"]))
        return Signal(SignalType.HOLD, data.index[-1], float(last["close"]))


class LookAheadDetectorStrategy(BaseStrategy):
    """Strategy that records the length of data it receives at each call."""

    def __init__(self):
        self.data_lengths: list[int] = []

    def name(self) -> str:
        return "look_ahead_detector"

    @classmethod
    def parameters(cls) -> list[ParameterDef]:
        return []

    def generate_signal(self, data: pd.DataFrame) -> Signal:
        self.data_lengths.append(len(data))
        last = data.iloc[-1]
        return Signal(SignalType.HOLD, data.index[-1], float(last["close"]))


class AlternateBuySellStrategy(BaseStrategy):
    """Alternates BUY and SELL every N bars for testing."""

    def __init__(self, period: int = 5):
        self.period = period
        self._call_count = 0

    def name(self) -> str:
        return "alternate_buy_sell"

    @classmethod
    def parameters(cls) -> list[ParameterDef]:
        return [ParameterDef("period", int, 5, "Period between signals")]

    def generate_signal(self, data: pd.DataFrame) -> Signal:
        self._call_count += 1
        last = data.iloc[-1]
        price = float(last["close"])
        ts = data.index[-1]

        if self._call_count % (self.period * 2) == self.period:
            return Signal(SignalType.BUY, ts, price)
        elif self._call_count % (self.period * 2) == 0:
            return Signal(SignalType.SELL, ts, price)
        return Signal(SignalType.HOLD, ts, price)


# --- Fixtures ---


@pytest.fixture
def default_config() -> BacktestConfig:
    """Standard backtest configuration for tests."""
    return BacktestConfig(
        initial_capital=1_000_000.0,
        symbol=Symbol.BTC_JPY,
        interval=Interval.MIN_5,
        start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
        end_date=datetime(2024, 6, 30, tzinfo=timezone.utc),
        fee_rate=0.0005,
        spread=100.0,
    )


@pytest.fixture
def simple_ohlcv() -> pd.DataFrame:
    """Simple OHLCV with 20 bars and predictable prices."""
    timestamps = pd.date_range(
        start="2024-01-01", periods=20, freq="5min", tz="UTC"
    )
    prices = [1000.0 + i * 10 for i in range(20)]  # 1000, 1010, ... 1190
    df = pd.DataFrame(
        {
            "open": prices,
            "high": [p + 5 for p in prices],
            "low": [p - 5 for p in prices],
            "close": prices,
            "volume": [1.0] * 20,
        },
        index=timestamps,
    )
    df.index.name = "timestamp"
    return df


@pytest.fixture
def engine() -> BacktestEngine:
    return BacktestEngine()


# --- Tests ---


class TestBacktestEngineRun:
    """Tests for the main run() method."""

    def test_empty_data_raises_error(self, engine, default_config):
        """Empty DataFrame should raise InsufficientDataError."""
        empty_df = pd.DataFrame(
            columns=["open", "high", "low", "close", "volume"]
        )
        with pytest.raises(InsufficientDataError):
            engine.run(AlwaysHoldStrategy(), empty_df, default_config)

    def test_all_hold_produces_no_trades(
        self, engine, simple_ohlcv, default_config
    ):
        """Strategy that always holds should produce no trades."""
        result = engine.run(AlwaysHoldStrategy(), simple_ohlcv, default_config)
        assert result.trades == []
        assert result.metrics.no_trades is True
        assert result.strategy_name == "always_hold"

    def test_single_buy_sell_round_trip(
        self, engine, simple_ohlcv, default_config
    ):
        """Single BUY then SELL should produce exactly one completed trade."""
        result = engine.run(
            BuyThenSellStrategy(), simple_ohlcv, default_config
        )
        assert len(result.trades) == 1
        trade = result.trades[0]

        # Entry at bar 5 (price=1050), exit at bar 10 (price=1100)
        assert trade.entry_price == 1050.0
        assert trade.exit_price == 1100.0
        assert trade.side == SignalType.BUY
        assert trade.pnl is not None

        # PnL = (1100 - 1050) - fees - spread
        expected_fee = 1050.0 * 0.0005 + 1100.0 * 0.0005
        expected_spread = 100.0 + 100.0
        expected_pnl = (1100.0 - 1050.0) - expected_fee - expected_spread
        assert abs(trade.pnl - expected_pnl) < 0.01

    def test_equity_curve_length_matches_data(
        self, engine, simple_ohlcv, default_config
    ):
        """Equity curve should have same length as input data."""
        result = engine.run(AlwaysHoldStrategy(), simple_ohlcv, default_config)
        assert len(result.equity_curve) == len(simple_ohlcv)

    def test_equity_curve_starts_at_initial_capital(
        self, engine, simple_ohlcv, default_config
    ):
        """Equity curve starts at initial_capital when no trades happen."""
        result = engine.run(AlwaysHoldStrategy(), simple_ohlcv, default_config)
        assert result.equity_curve.iloc[0] == default_config.initial_capital

    def test_equity_curve_reflects_pnl(
        self, engine, simple_ohlcv, default_config
    ):
        """Equity curve should reflect trade PnL after trade close."""
        result = engine.run(
            BuyThenSellStrategy(), simple_ohlcv, default_config
        )
        trade = result.trades[0]
        expected_final = default_config.initial_capital + trade.pnl
        # After the trade closes at bar 10, equity should reflect the PnL
        assert abs(result.equity_curve.iloc[10] - expected_final) < 0.01

    def test_result_type(self, engine, simple_ohlcv, default_config):
        """Result should be a BacktestResult instance."""
        result = engine.run(AlwaysHoldStrategy(), simple_ohlcv, default_config)
        assert isinstance(result, BacktestResult)
        assert isinstance(result.equity_curve, pd.Series)


class TestNoLookAheadBias:
    """Tests ensuring no future data leaks to the strategy."""

    def test_data_length_increments(self, engine, simple_ohlcv, default_config):
        """Strategy should receive data[:1], data[:2], ..., data[:n]."""
        strategy = LookAheadDetectorStrategy()
        engine.run(strategy, simple_ohlcv, default_config)

        expected_lengths = list(range(1, len(simple_ohlcv) + 1))
        assert strategy.data_lengths == expected_lengths


class TestFeeAndSpreadCalculation:
    """Tests for fee and spread cost computation."""

    def test_fee_calculation(self, engine, simple_ohlcv, default_config):
        """Fee should equal price * fee_rate for both entry and exit."""
        result = engine.run(
            BuyThenSellStrategy(), simple_ohlcv, default_config
        )
        trade = result.trades[0]

        expected_fee = (
            trade.entry_price * default_config.fee_rate
            + trade.exit_price * default_config.fee_rate
        )
        assert abs(trade.fee - expected_fee) < 0.0001

    def test_spread_cost(self, engine, simple_ohlcv, default_config):
        """Spread cost should be 2x the configured spread (entry + exit)."""
        result = engine.run(
            BuyThenSellStrategy(), simple_ohlcv, default_config
        )
        trade = result.trades[0]
        assert trade.spread_cost == default_config.spread * 2


class TestPositionManagement:
    """Tests for position state management."""

    def test_open_position_on_buy(self, engine, simple_ohlcv, default_config):
        """BUY signal with no position opens a long position."""
        result = engine.run(
            BuyThenSellStrategy(), simple_ohlcv, default_config
        )
        # The trade should be a long (BUY side)
        assert result.trades[0].side == SignalType.BUY

    def test_close_at_end_of_backtest(self, engine, default_config):
        """Open position should be force-closed at end of backtest."""
        # Strategy that buys at bar 2 but never sells
        class BuyOnlyStrategy(BaseStrategy):
            def name(self) -> str:
                return "buy_only"

            @classmethod
            def parameters(cls) -> list[ParameterDef]:
                return []

            def generate_signal(self, data: pd.DataFrame) -> Signal:
                last = data.iloc[-1]
                if len(data) == 3:
                    return Signal(
                        SignalType.BUY, data.index[-1], float(last["close"])
                    )
                return Signal(
                    SignalType.HOLD, data.index[-1], float(last["close"])
                )

        timestamps = pd.date_range(
            start="2024-01-01", periods=10, freq="5min", tz="UTC"
        )
        prices = [1000.0] * 10
        df = pd.DataFrame(
            {
                "open": prices,
                "high": prices,
                "low": prices,
                "close": prices,
                "volume": [1.0] * 10,
            },
            index=timestamps,
        )
        df.index.name = "timestamp"

        result = engine.run(BuyOnlyStrategy(), df, default_config)
        # Position opened at bar 2, force-closed at end
        assert len(result.trades) == 1
        assert result.trades[0].exit_time == df.index[-1]

    def test_short_position_pnl(self, engine, default_config):
        """Short position PnL: (entry_price - exit_price) - fee - spread."""

        class ShortStrategy(BaseStrategy):
            def name(self) -> str:
                return "short_test"

            @classmethod
            def parameters(cls) -> list[ParameterDef]:
                return []

            def generate_signal(self, data: pd.DataFrame) -> Signal:
                last = data.iloc[-1]
                if len(data) == 3:
                    return Signal(
                        SignalType.SELL, data.index[-1], float(last["close"])
                    )
                elif len(data) == 8:
                    return Signal(
                        SignalType.BUY, data.index[-1], float(last["close"])
                    )
                return Signal(
                    SignalType.HOLD, data.index[-1], float(last["close"])
                )

        timestamps = pd.date_range(
            start="2024-01-01", periods=10, freq="5min", tz="UTC"
        )
        # Price goes down: good for short
        prices = [1000.0, 990.0, 980.0, 970.0, 960.0, 950.0, 940.0, 930.0, 920.0, 910.0]
        df = pd.DataFrame(
            {
                "open": prices,
                "high": [p + 5 for p in prices],
                "low": [p - 5 for p in prices],
                "close": prices,
                "volume": [1.0] * 10,
            },
            index=timestamps,
        )
        df.index.name = "timestamp"

        result = engine.run(ShortStrategy(), df, default_config)
        assert len(result.trades) == 1
        trade = result.trades[0]

        # Entry at bar 2 (price=980), exit at bar 7 (price=930)
        assert trade.side == SignalType.SELL
        assert trade.entry_price == 980.0
        assert trade.exit_price == 930.0

        # Short PnL = (980 - 930) - fee - spread
        expected_fee = 980.0 * 0.0005 + 930.0 * 0.0005
        expected_spread = 100.0 * 2
        expected_pnl = (980.0 - 930.0) - expected_fee - expected_spread
        assert abs(trade.pnl - expected_pnl) < 0.01
