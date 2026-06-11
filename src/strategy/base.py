"""Base strategy abstract interface for the crypto backtest engine.

This module defines the ``BaseStrategy`` abstract base class that all trading
strategies must inherit from. The interface is designed to be clear and
minimal so that AI tools and human developers can easily implement new
strategies.

Interface Contract
------------------
Every strategy implementation must:

1. Provide a ``name()`` method returning a unique strategy identifier string.
2. Provide a ``parameters()`` classmethod returning a list of ``ParameterDef``
   objects that describe the configurable parameters.
3. Provide a ``generate_signal(data)`` method that accepts a pandas DataFrame
   of OHLCV data (up to the current time point, no future data) and returns
   a ``Signal`` instance.

The base class also provides concrete helper methods for initialization and
serialization that work with the parameter definitions.

Usage Example
-------------
.. code-block:: python

    import pandas as pd
    from src.strategy.base import BaseStrategy
    from src.models import Signal, SignalType, ParameterDef

    class MyStrategy(BaseStrategy):
        \"\"\"A simple example strategy.\"\"\"

        def __init__(self, threshold: float = 0.5):
            self.threshold = threshold

        def name(self) -> str:
            return "my_strategy"

        @classmethod
        def parameters(cls) -> list[ParameterDef]:
            return [
                ParameterDef("threshold", float, 0.5, "Signal threshold value"),
            ]

        def generate_signal(self, data: pd.DataFrame) -> Signal:
            last_row = data.iloc[-1]
            if last_row["close"] > last_row["open"] * (1 + self.threshold / 100):
                return Signal(
                    signal_type=SignalType.BUY,
                    timestamp=last_row.name,
                    price=last_row["close"],
                )
            return Signal(
                signal_type=SignalType.HOLD,
                timestamp=last_row.name,
                price=last_row["close"],
            )

    # Initialize from parameter dict
    strategy = MyStrategy()
    strategy.initialize({"threshold": 1.0})
    assert strategy.threshold == 1.0

    # Serialization round-trip
    data = strategy.to_dict()
    restored = MyStrategy.from_dict(data)
    assert restored.threshold == 1.0
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from src.models import ParameterDef, Signal, SignalType  # noqa: F401


class BaseStrategy(ABC):
    """Abstract base class for all trading strategies.

    New strategies should inherit from this class and implement the three
    abstract methods: :meth:`name`, :meth:`parameters`, and
    :meth:`generate_signal`.

    The concrete methods :meth:`initialize`, :meth:`to_dict`, and
    :meth:`from_dict` provide parameter management and serialization
    capabilities that work generically based on the parameter definitions.

    Attributes are set dynamically by :meth:`initialize` based on the
    parameter definitions returned by :meth:`parameters`.

    Example:
        >>> from src.strategy.base import BaseStrategy
        >>> from src.models import Signal, SignalType, ParameterDef
        >>> import pandas as pd
        >>>
        >>> class DemoStrategy(BaseStrategy):
        ...     def __init__(self, period: int = 10):
        ...         self.period = period
        ...
        ...     def name(self) -> str:
        ...         return "demo"
        ...
        ...     @classmethod
        ...     def parameters(cls) -> list[ParameterDef]:
        ...         return [ParameterDef("period", int, 10, "Lookback period")]
        ...
        ...     def generate_signal(self, data: pd.DataFrame) -> Signal:
        ...         last = data.iloc[-1]
        ...         return Signal(SignalType.HOLD, last.name, last["close"])
        ...
        >>> s = DemoStrategy()
        >>> s.initialize({"period": 20})
        >>> s.period
        20
        >>> d = s.to_dict()
        >>> d
        {'name': 'demo', 'parameters': {'period': 20}}
        >>> restored = DemoStrategy.from_dict(d)
        >>> restored.period
        20
    """

    @abstractmethod
    def name(self) -> str:
        """Return the unique name identifier for this strategy.

        Returns:
            str: A short, snake_case identifier (e.g., ``"sma_crossover"``).
                 Used in configuration files, report filenames, and logging.
        """
        ...

    @classmethod
    @abstractmethod
    def parameters(cls) -> list[ParameterDef]:
        """Return the list of configurable parameter definitions.

        Each :class:`~src.models.ParameterDef` describes a parameter the
        strategy accepts, including its name, type, default value, and a
        human-readable description. This metadata enables external tools
        (configuration managers, UIs, AI systems) to understand and
        configure strategies without inspecting source code.

        Returns:
            list[ParameterDef]: Parameter definitions for this strategy.

        Example:
            >>> SmaCrossoverStrategy.parameters()
            [ParameterDef('short_period', <class 'int'>, 5, '短期移動平均の期間'),
             ParameterDef('long_period', <class 'int'>, 20, '長期移動平均の期間')]
        """
        ...

    @abstractmethod
    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """Generate a trading signal based on historical OHLCV data.

        This method is called by the backtest engine at each time step. The
        engine passes only historical data up to and including the current
        bar (no future data), ensuring no look-ahead bias.

        The input DataFrame has columns: ``open``, ``high``, ``low``,
        ``close``, ``volume``, with a sorted ``DatetimeIndex`` named
        ``timestamp``.

        If there is insufficient data to compute the signal (e.g., not
        enough bars for a moving average), the strategy should return a
        HOLD signal.

        Args:
            data: OHLCV DataFrame with data up to the current time point.
                  Index is a timezone-aware DatetimeIndex (UTC).
                  Columns: open, high, low, close, volume (all float64).
                  Guaranteed to have at least 1 row.

        Returns:
            Signal: A Signal instance with:
                - ``signal_type``: One of ``SignalType.BUY``, ``SignalType.SELL``,
                  or ``SignalType.HOLD``.
                - ``timestamp``: The timestamp of the current bar (last row).
                - ``price``: The close price of the current bar.
                - ``metadata``: Optional dict with strategy-specific details
                  (e.g., indicator values used in the decision).

        Example:
            >>> import pandas as pd
            >>> signal = strategy.generate_signal(ohlcv_data)
            >>> signal.signal_type in (SignalType.BUY, SignalType.SELL, SignalType.HOLD)
            True
        """
        ...

    def initialize(self, params: dict[str, Any]) -> None:
        """Initialize strategy parameters from a dictionary.

        Sets instance attributes based on the provided parameter dictionary.
        Only parameters declared in :meth:`parameters` are accepted. Missing
        parameters are filled with their declared default values.

        This method is typically called by the configuration manager or the
        engine when setting up a strategy from external configuration.

        Args:
            params: Dictionary mapping parameter names to their values.
                    Keys should match names declared in :meth:`parameters`.
                    Missing keys will use the declared default values.

        Example:
            >>> strategy = SmaCrossoverStrategy()
            >>> strategy.initialize({"short_period": 10, "long_period": 50})
            >>> strategy.short_period
            10
            >>> strategy.long_period
            50
        """
        param_defs = self.parameters()
        for param_def in param_defs:
            value = params.get(param_def.name, param_def.default)
            setattr(self, param_def.name, value)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the strategy's current state to a dictionary.

        The output includes the strategy name and current parameter values.
        This representation can be persisted (e.g., to YAML/JSON) and later
        restored with :meth:`from_dict`.

        Returns:
            dict: A dictionary with keys:
                - ``"name"``: The strategy name string.
                - ``"parameters"``: A dict of current parameter values.

        Example:
            >>> strategy = SmaCrossoverStrategy(short_period=10, long_period=50)
            >>> strategy.to_dict()
            {'name': 'sma_crossover', 'parameters': {'short_period': 10, 'long_period': 50}}
        """
        param_defs = self.parameters()
        params = {}
        for param_def in param_defs:
            params[param_def.name] = getattr(self, param_def.name, param_def.default)
        return {
            "name": self.name(),
            "parameters": params,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BaseStrategy":
        """Deserialize a strategy from a dictionary.

        Creates a new instance of this strategy class and initializes it
        with the parameters stored in the dictionary. This is the inverse
        of :meth:`to_dict`.

        Args:
            data: A dictionary as produced by :meth:`to_dict`, containing
                  at minimum a ``"parameters"`` key with the parameter values.

        Returns:
            BaseStrategy: A new instance of this strategy class with
                         parameters set from the dictionary.

        Example:
            >>> data = {'name': 'sma_crossover', 'parameters': {'short_period': 10, 'long_period': 50}}
            >>> strategy = SmaCrossoverStrategy.from_dict(data)
            >>> strategy.short_period
            10
        """
        instance = cls.__new__(cls)
        # Initialize with defaults first
        param_defs = cls.parameters()
        for param_def in param_defs:
            setattr(instance, param_def.name, param_def.default)
        # Apply provided parameters
        params = data.get("parameters", {})
        instance.initialize(params)
        return instance
