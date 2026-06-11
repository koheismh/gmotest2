"""Backtest Engine - バックテスト実行エンジン

時系列順にOHLCVデータを処理し、戦略のシグナルに基づいて仮想取引を実行する。
先読みバイアスを防止するため、各時点で利用可能なデータのみを戦略に渡す。

Usage Example
-------------
.. code-block:: python

    from src.engine.engine import BacktestEngine
    from src.models import BacktestConfig, Symbol, Interval
    from src.strategy.sma_crossover import SmaCrossoverStrategy
    from datetime import datetime, timezone

    engine = BacktestEngine()
    strategy = SmaCrossoverStrategy(short_period=5, long_period=20)
    config = BacktestConfig(
        initial_capital=1_000_000,
        symbol=Symbol.BTC_JPY,
        interval=Interval.MIN_5,
        start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
        end_date=datetime(2024, 6, 30, tzinfo=timezone.utc),
        fee_rate=0.0005,
        spread=100.0,
    )
    result = engine.run(strategy, ohlcv_data, config)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.exceptions import InsufficientDataError
from src.models import (
    BacktestConfig,
    BacktestResult,
    MetricsResult,
    Signal,
    SignalType,
    Trade,
)
from src.strategy.base import BaseStrategy

logger = logging.getLogger("backtest.engine")


@dataclass
class _Position:
    """Internal position state tracking.

    Attributes:
        side: Direction of the position (BUY for long, SELL for short).
        entry_time: Timestamp when the position was opened.
        entry_price: Price at which the position was opened.
        fee: Fee paid at entry.
        spread_cost: Spread cost at entry.
    """

    side: SignalType
    entry_time: Any  # datetime from index
    entry_price: float
    fee: float
    spread_cost: float


@dataclass
class _TimeframeData:
    """Internal data structure for multi-timeframe extension.

    Designed to hold data at different intervals for future multi-timeframe
    analysis. Phase 1 uses only a single primary timeframe.

    Attributes:
        primary: The primary OHLCV DataFrame (5min or 15min).
        secondary: Optional secondary timeframe data for future use.
        interval_label: String label of the primary interval.
    """

    primary: pd.DataFrame
    secondary: dict[str, pd.DataFrame] = field(default_factory=dict)
    interval_label: str = ""


class BacktestEngine:
    """バックテスト実行エンジン

    時系列順にOHLCVデータを処理し、先読みバイアスを防止しながら
    戦略のシグナルに基づいて仮想取引をシミュレーションする。

    Features:
        - Chronological time-series processing
        - Look-ahead bias prevention (only data[:t] passed to strategy)
        - Fee and spread cost calculation
        - Position state management (long/short)
        - Equity curve tracking
        - Support for 5min and 15min interval data
        - Internal structure designed for future multi-timeframe extension
    """

    def run(
        self,
        strategy: BaseStrategy,
        data: pd.DataFrame,
        config: BacktestConfig,
    ) -> BacktestResult:
        """バックテストを実行する。

        時系列順にデータを処理し、先読みバイアスを防止する。
        各時点では現在時点までのデータのみを戦略に渡してシグナルを生成し、
        シグナルに基づいてポジション管理・取引実行を行う。

        Args:
            strategy: 売買シグナルを生成する戦略インスタンス。
            data: OHLCV DataFrame。DatetimeIndex（ソート済み）を持つ。
                  Columns: open, high, low, close, volume
            config: バックテスト設定（初期資金、手数料率、スプレッド等）。

        Returns:
            BacktestResult: 取引リスト、損益曲線、評価指標を含む結果。

        Raises:
            InsufficientDataError: データが空または不足している場合。
        """
        if data.empty:
            raise InsufficientDataError(
                "データが空です。バックテストを実行するにはOHLCVデータが必要です。"
            )

        # Wrap data in multi-timeframe structure for future extensibility
        tf_data = _TimeframeData(
            primary=data,
            interval_label=config.interval.value,
        )

        # State tracking
        current_position: _Position | None = None
        completed_trades: list[Trade] = []
        equity = config.initial_capital
        equity_points: list[float] = []
        equity_timestamps: list[Any] = []

        n = len(tf_data.primary)

        for i in range(n):
            # Pass only data up to current time point (no look-ahead bias)
            historical_data = tf_data.primary.iloc[: i + 1]
            current_bar = tf_data.primary.iloc[i]
            current_price = float(current_bar["close"])
            current_time = tf_data.primary.index[i]

            # Generate signal from strategy
            signal = strategy.generate_signal(historical_data)

            # Manage position based on signal
            trade, current_position = self._manage_position(
                signal=signal,
                current_position=current_position,
                current_price=current_price,
                current_time=current_time,
                config=config,
            )

            # If a trade was completed, update equity
            if trade is not None:
                equity += trade.pnl  # type: ignore[operator]
                completed_trades.append(trade)

            # Track equity curve at each time step
            equity_points.append(equity)
            equity_timestamps.append(current_time)

        # Close any open position at the end of the backtest
        if current_position is not None:
            final_price = float(tf_data.primary.iloc[-1]["close"])
            final_time = tf_data.primary.index[-1]
            trade = self._close_position(
                position=current_position,
                exit_price=final_price,
                exit_time=final_time,
                config=config,
            )
            equity += trade.pnl  # type: ignore[operator]
            completed_trades.append(trade)
            # Update last equity point
            equity_points[-1] = equity

        # Build equity curve as pandas Series
        equity_curve = pd.Series(
            data=equity_points,
            index=pd.DatetimeIndex(equity_timestamps),
            name="equity",
        )

        # Calculate metrics
        from src.metrics import MetricsCalculator

        metrics_calculator = MetricsCalculator()
        metrics = metrics_calculator.calculate(
            trades=completed_trades,
            equity_curve=equity_curve,
        )

        return BacktestResult(
            trades=completed_trades,
            equity_curve=equity_curve,
            metrics=metrics,
            config=config,
            strategy_name=strategy.name(),
        )

    def _manage_position(
        self,
        signal: Signal,
        current_position: _Position | None,
        current_price: float,
        current_time: Any,
        config: BacktestConfig,
    ) -> tuple[Trade | None, _Position | None]:
        """ポジション管理

        シグナルと現在のポジション状態に基づいて、ポジションのオープン/クローズを管理する。

        Rules:
            - BUY signal + no position → open long
            - SELL signal + long position → close long (realize PnL)
            - SELL signal + no position → open short
            - BUY signal + short position → close short (realize PnL)
            - HOLD signal → no action
            - BUY signal + existing long → no action (already in position)
            - SELL signal + existing short → no action (already in position)

        Args:
            signal: The trading signal from the strategy.
            current_position: The current open position, or None.
            current_price: The current close price.
            current_time: The current timestamp.
            config: Backtest configuration.

        Returns:
            Tuple of (completed_trade_or_None, new_position_state).
        """
        if signal.signal_type == SignalType.HOLD:
            return None, current_position

        if signal.signal_type == SignalType.BUY:
            if current_position is None:
                # Open long position
                new_position = self._open_position(
                    side=SignalType.BUY,
                    price=current_price,
                    time=current_time,
                    config=config,
                )
                return None, new_position
            elif current_position.side == SignalType.SELL:
                # Close short position
                trade = self._close_position(
                    position=current_position,
                    exit_price=current_price,
                    exit_time=current_time,
                    config=config,
                )
                return trade, None
            else:
                # Already long, no action
                return None, current_position

        if signal.signal_type == SignalType.SELL:
            if current_position is None:
                # Open short position
                new_position = self._open_position(
                    side=SignalType.SELL,
                    price=current_price,
                    time=current_time,
                    config=config,
                )
                return None, new_position
            elif current_position.side == SignalType.BUY:
                # Close long position
                trade = self._close_position(
                    position=current_position,
                    exit_price=current_price,
                    exit_time=current_time,
                    config=config,
                )
                return trade, None
            else:
                # Already short, no action
                return None, current_position

        return None, current_position

    def _open_position(
        self,
        side: SignalType,
        price: float,
        time: Any,
        config: BacktestConfig,
    ) -> _Position:
        """新しいポジションを開く。

        Args:
            side: BUY (long) or SELL (short).
            price: Entry price.
            time: Entry timestamp.
            config: Backtest configuration for fee/spread calculation.

        Returns:
            A new _Position instance.
        """
        fee = price * config.fee_rate
        spread_cost = config.spread

        logger.debug(
            "Opening %s position at %.2f, time=%s, fee=%.2f, spread=%.2f",
            side.value,
            price,
            time,
            fee,
            spread_cost,
        )

        return _Position(
            side=side,
            entry_time=time,
            entry_price=price,
            fee=fee,
            spread_cost=spread_cost,
        )

    def _close_position(
        self,
        position: _Position,
        exit_price: float,
        exit_time: Any,
        config: BacktestConfig,
    ) -> Trade:
        """ポジションをクローズし、完了した取引レコードを返す。

        PnL formula:
            - Long: pnl = (exit_price - entry_price) - total_fee - total_spread
            - Short: pnl = (entry_price - exit_price) - total_fee - total_spread

        Total fee includes both entry and exit fees.
        Total spread includes both entry and exit spread costs.

        Args:
            position: The position to close.
            exit_price: The price at which to close.
            exit_time: The timestamp of closing.
            config: Backtest configuration for exit fee/spread.

        Returns:
            A completed Trade record with all fields populated.
        """
        # Exit costs
        exit_fee = exit_price * config.fee_rate
        exit_spread = config.spread

        # Total costs (entry + exit)
        total_fee = position.fee + exit_fee
        total_spread = position.spread_cost + exit_spread

        # Calculate PnL based on direction
        if position.side == SignalType.BUY:
            # Long position
            pnl = (exit_price - position.entry_price) - total_fee - total_spread
        else:
            # Short position
            pnl = (position.entry_price - exit_price) - total_fee - total_spread

        logger.debug(
            "Closing %s position: entry=%.2f, exit=%.2f, pnl=%.2f",
            position.side.value,
            position.entry_price,
            exit_price,
            pnl,
        )

        return Trade(
            entry_time=position.entry_time,
            exit_time=exit_time,
            entry_price=position.entry_price,
            exit_price=exit_price,
            side=position.side,
            pnl=pnl,
            fee=total_fee,
            spread_cost=total_spread,
        )
