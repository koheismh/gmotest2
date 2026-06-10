"""Unit tests for SmaCrossoverStrategy."""

import pandas as pd
import pytest

from src.models import ParameterDef, Signal, SignalType
from src.strategy.sma_crossover import SmaCrossoverStrategy


@pytest.fixture
def strategy() -> SmaCrossoverStrategy:
    """Create default SMA crossover strategy (short=5, long=20)."""
    return SmaCrossoverStrategy()


@pytest.fixture
def short_strategy() -> SmaCrossoverStrategy:
    """Create SMA crossover strategy with small periods for easy testing."""
    return SmaCrossoverStrategy(short_period=3, long_period=5)


def make_ohlcv(prices: list[float], freq: str = "h") -> pd.DataFrame:
    """Helper to create OHLCV DataFrame from close prices."""
    dates = pd.date_range("2024-01-01", periods=len(prices), freq=freq, tz="UTC")
    df = pd.DataFrame(
        {
            "open": prices,
            "high": [p + 5 for p in prices],
            "low": [p - 5 for p in prices],
            "close": prices,
            "volume": [1.0] * len(prices),
        },
        index=dates,
    )
    df.index.name = "timestamp"
    return df


class TestSmaCrossoverInit:
    """Tests for strategy initialization."""

    def test_default_parameters(self):
        """Default short=5, long=20."""
        s = SmaCrossoverStrategy()
        assert s.short_period == 5
        assert s.long_period == 20

    def test_custom_parameters(self):
        """Custom periods are stored correctly."""
        s = SmaCrossoverStrategy(short_period=10, long_period=50)
        assert s.short_period == 10
        assert s.long_period == 50


class TestSmaCrossoverName:
    """Tests for the name() method."""

    def test_name_returns_sma_crossover(self, strategy):
        """name() returns 'sma_crossover'."""
        assert strategy.name() == "sma_crossover"


class TestSmaCrossoverParameters:
    """Tests for the parameters() classmethod."""

    def test_returns_two_parameter_defs(self):
        """parameters() returns list of two ParameterDef."""
        params = SmaCrossoverStrategy.parameters()
        assert len(params) == 2

    def test_short_period_parameter(self):
        """First param is short_period with correct metadata."""
        params = SmaCrossoverStrategy.parameters()
        p = params[0]
        assert p.name == "short_period"
        assert p.type == int
        assert p.default == 5

    def test_long_period_parameter(self):
        """Second param is long_period with correct metadata."""
        params = SmaCrossoverStrategy.parameters()
        p = params[1]
        assert p.name == "long_period"
        assert p.type == int
        assert p.default == 20


class TestSmaCrossoverInsufficientData:
    """Tests for HOLD signal when data is insufficient."""

    def test_insufficient_data_returns_hold(self, short_strategy):
        """Returns HOLD when fewer than long_period + 1 bars."""
        # short_period=3, long_period=5, need 6 bars minimum
        df = make_ohlcv([100.0] * 5)  # only 5 bars
        signal = short_strategy.generate_signal(df)
        assert signal.signal_type == SignalType.HOLD

    def test_exact_minimum_data_works(self, short_strategy):
        """With exactly long_period + 1 bars, signal is generated (not insufficient)."""
        df = make_ohlcv([100.0] * 6)  # exactly 6 bars
        signal = short_strategy.generate_signal(df)
        assert signal.signal_type == SignalType.HOLD  # flat data = no crossover
        # But it should NOT have 'insufficient_data' reason
        assert signal.metadata.get("reason") != "insufficient_data"


class TestSmaCrossoverGoldenCross:
    """Tests for BUY signal on golden cross detection."""

    def test_golden_cross_detected(self, short_strategy):
        """BUY signal when short SMA crosses above long SMA."""
        # Flat prices then spike: prev short=long=100, then short > long
        prices = [100.0] * 7 + [110.0]
        df = make_ohlcv(prices)
        signal = short_strategy.generate_signal(df)
        assert signal.signal_type == SignalType.BUY
        assert signal.metadata["crossover"] == "golden_cross"

    def test_golden_cross_price_and_timestamp(self, short_strategy):
        """BUY signal has correct price and timestamp."""
        prices = [100.0] * 7 + [110.0]
        df = make_ohlcv(prices)
        signal = short_strategy.generate_signal(df)
        assert signal.price == 110.0
        assert signal.timestamp == df.index[-1]


class TestSmaCrossoverDeadCross:
    """Tests for SELL signal on dead cross detection."""

    def test_dead_cross_detected(self, short_strategy):
        """SELL signal when short SMA crosses below long SMA."""
        # Flat prices then drop: prev short=long=100, then short < long
        prices = [100.0] * 7 + [90.0]
        df = make_ohlcv(prices)
        signal = short_strategy.generate_signal(df)
        assert signal.signal_type == SignalType.SELL
        assert signal.metadata["crossover"] == "dead_cross"

    def test_dead_cross_price_and_timestamp(self, short_strategy):
        """SELL signal has correct price and timestamp."""
        prices = [100.0] * 7 + [90.0]
        df = make_ohlcv(prices)
        signal = short_strategy.generate_signal(df)
        assert signal.price == 90.0
        assert signal.timestamp == df.index[-1]


class TestSmaCrossoverHold:
    """Tests for HOLD signal when no crossover occurs."""

    def test_flat_data_returns_hold(self, short_strategy):
        """Flat prices produce HOLD (no crossover)."""
        prices = [100.0] * 10
        df = make_ohlcv(prices)
        signal = short_strategy.generate_signal(df)
        assert signal.signal_type == SignalType.HOLD

    def test_trending_up_no_cross_returns_hold(self, short_strategy):
        """Consistently rising prices with short already above long = HOLD."""
        # Short SMA already above long SMA on both prev and current
        prices = [80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0]
        df = make_ohlcv(prices)
        signal = short_strategy.generate_signal(df)
        assert signal.signal_type == SignalType.HOLD


class TestSmaCrossoverSerialization:
    """Tests for serialization round-trip."""

    def test_to_dict(self):
        """to_dict() returns expected structure."""
        s = SmaCrossoverStrategy(short_period=10, long_period=50)
        d = s.to_dict()
        assert d == {"name": "sma_crossover", "parameters": {"short_period": 10, "long_period": 50}}

    def test_from_dict(self):
        """from_dict() restores strategy with correct parameters."""
        data = {"name": "sma_crossover", "parameters": {"short_period": 7, "long_period": 30}}
        s = SmaCrossoverStrategy.from_dict(data)
        assert s.short_period == 7
        assert s.long_period == 30
        assert s.name() == "sma_crossover"

    def test_round_trip_produces_same_signals(self, short_strategy):
        """Serialized and restored strategy produces identical signals."""
        prices = [100.0] * 7 + [110.0]
        df = make_ohlcv(prices)

        d = short_strategy.to_dict()
        restored = SmaCrossoverStrategy.from_dict(d)

        sig1 = short_strategy.generate_signal(df)
        sig2 = restored.generate_signal(df)
        assert sig1.signal_type == sig2.signal_type
        assert sig1.price == sig2.price
