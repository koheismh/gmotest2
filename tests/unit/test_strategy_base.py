"""Unit tests for BaseStrategy abstract interface."""

import pandas as pd
import pytest

from src.models import ParameterDef, Signal, SignalType
from src.strategy.base import BaseStrategy


class ConcreteStrategy(BaseStrategy):
    """A minimal concrete strategy for testing the base class."""

    def __init__(self, period: int = 10, threshold: float = 0.5):
        self.period = period
        self.threshold = threshold

    def name(self) -> str:
        return "concrete_test"

    @classmethod
    def parameters(cls) -> list[ParameterDef]:
        return [
            ParameterDef("period", int, 10, "Lookback period"),
            ParameterDef("threshold", float, 0.5, "Signal threshold"),
        ]

    def generate_signal(self, data: pd.DataFrame) -> Signal:
        last = data.iloc[-1]
        return Signal(
            signal_type=SignalType.HOLD,
            timestamp=last.name,
            price=last["close"],
        )


@pytest.fixture
def sample_ohlcv() -> pd.DataFrame:
    """Create a sample OHLCV DataFrame for testing."""
    dates = pd.date_range("2024-01-01", periods=5, freq="5min", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "high": [105.0, 106.0, 107.0, 108.0, 109.0],
            "low": [95.0, 96.0, 97.0, 98.0, 99.0],
            "close": [102.0, 103.0, 104.0, 105.0, 106.0],
            "volume": [1.0, 2.0, 3.0, 4.0, 5.0],
        },
        index=dates,
    )
    df.index.name = "timestamp"
    return df


class TestBaseStrategyAbstract:
    """Tests verifying BaseStrategy cannot be instantiated directly."""

    def test_cannot_instantiate_base_strategy(self):
        """BaseStrategy raises TypeError on direct instantiation."""
        with pytest.raises(TypeError):
            BaseStrategy()

    def test_abstract_methods_are_defined(self):
        """BaseStrategy declares the correct abstract methods."""
        assert "name" in BaseStrategy.__abstractmethods__
        assert "parameters" in BaseStrategy.__abstractmethods__
        assert "generate_signal" in BaseStrategy.__abstractmethods__


class TestInitialize:
    """Tests for the initialize() method."""

    def test_initialize_sets_parameters(self):
        """initialize() sets attributes from the provided dict."""
        s = ConcreteStrategy()
        s.initialize({"period": 20, "threshold": 1.5})
        assert s.period == 20
        assert s.threshold == 1.5

    def test_initialize_uses_defaults_for_missing_keys(self):
        """initialize() falls back to declared defaults for missing params."""
        s = ConcreteStrategy()
        s.initialize({"period": 30})
        assert s.period == 30
        assert s.threshold == 0.5  # default

    def test_initialize_with_empty_dict_uses_all_defaults(self):
        """initialize() with empty dict applies all default values."""
        s = ConcreteStrategy(period=99, threshold=99.0)
        s.initialize({})
        assert s.period == 10
        assert s.threshold == 0.5


class TestToDict:
    """Tests for the to_dict() serialization method."""

    def test_to_dict_contains_name_and_parameters(self):
        """to_dict() returns dict with name and parameters keys."""
        s = ConcreteStrategy(period=15, threshold=2.0)
        result = s.to_dict()
        assert result["name"] == "concrete_test"
        assert result["parameters"] == {"period": 15, "threshold": 2.0}

    def test_to_dict_uses_defaults_for_unset_attributes(self):
        """to_dict() uses default values when attributes aren't set."""
        s = ConcreteStrategy.__new__(ConcreteStrategy)
        # Don't call __init__, so attributes aren't set
        result = s.to_dict()
        assert result["parameters"] == {"period": 10, "threshold": 0.5}


class TestFromDict:
    """Tests for the from_dict() deserialization classmethod."""

    def test_from_dict_creates_instance_with_params(self):
        """from_dict() creates a strategy with the specified parameters."""
        data = {"name": "concrete_test", "parameters": {"period": 25, "threshold": 3.0}}
        s = ConcreteStrategy.from_dict(data)
        assert s.period == 25
        assert s.threshold == 3.0
        assert s.name() == "concrete_test"

    def test_from_dict_uses_defaults_for_missing_params(self):
        """from_dict() uses defaults when parameters are not in dict."""
        data = {"name": "concrete_test", "parameters": {}}
        s = ConcreteStrategy.from_dict(data)
        assert s.period == 10
        assert s.threshold == 0.5

    def test_from_dict_handles_missing_parameters_key(self):
        """from_dict() works even when 'parameters' key is absent."""
        data = {"name": "concrete_test"}
        s = ConcreteStrategy.from_dict(data)
        assert s.period == 10
        assert s.threshold == 0.5


class TestRoundTrip:
    """Tests for serialization round-trip correctness."""

    def test_to_dict_from_dict_round_trip(self, sample_ohlcv):
        """Serializing and deserializing produces equivalent strategy."""
        original = ConcreteStrategy(period=42, threshold=1.7)
        data = original.to_dict()
        restored = ConcreteStrategy.from_dict(data)

        assert restored.period == original.period
        assert restored.threshold == original.threshold
        assert restored.name() == original.name()

        # Both produce same signal for same data
        sig1 = original.generate_signal(sample_ohlcv)
        sig2 = restored.generate_signal(sample_ohlcv)
        assert sig1.signal_type == sig2.signal_type
        assert sig1.price == sig2.price


class TestGenerateSignal:
    """Tests for the generate_signal() interface contract."""

    def test_returns_signal_instance(self, sample_ohlcv):
        """generate_signal() returns a Signal instance."""
        s = ConcreteStrategy()
        result = s.generate_signal(sample_ohlcv)
        assert isinstance(result, Signal)

    def test_signal_has_valid_type(self, sample_ohlcv):
        """Signal type is one of BUY, SELL, HOLD."""
        s = ConcreteStrategy()
        result = s.generate_signal(sample_ohlcv)
        assert result.signal_type in (SignalType.BUY, SignalType.SELL, SignalType.HOLD)

    def test_signal_timestamp_matches_last_bar(self, sample_ohlcv):
        """Signal timestamp corresponds to the last bar in the data."""
        s = ConcreteStrategy()
        result = s.generate_signal(sample_ohlcv)
        assert result.timestamp == sample_ohlcv.index[-1]

    def test_signal_price_is_last_close(self, sample_ohlcv):
        """Signal price is the close price of the last bar."""
        s = ConcreteStrategy()
        result = s.generate_signal(sample_ohlcv)
        assert result.price == sample_ohlcv.iloc[-1]["close"]
