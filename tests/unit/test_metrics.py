"""Unit tests for MetricsCalculator.

Tests cover:
- Full calculate() method with known trade data
- sharpe_ratio() formula correctness
- max_drawdown() calculation
- profit_factor() calculation
- win_rate, avg_profit, avg_loss calculations
- annualized return calculation
- Zero-trade edge case (no_trades=True, no division by zero)
- Single-trade scenarios
- All-winning and all-losing trade scenarios
"""

import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timezone, timedelta

from src.metrics.metrics import MetricsCalculator
from src.models import MetricsResult, SignalType, Trade


@pytest.fixture
def calculator() -> MetricsCalculator:
    return MetricsCalculator()


@pytest.fixture
def sample_trades() -> list[Trade]:
    """A list of trades with known PnL values for predictable results."""
    base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return [
        Trade(
            entry_time=base_time,
            exit_time=base_time + timedelta(hours=1),
            entry_price=1000.0,
            exit_price=1100.0,
            side=SignalType.BUY,
            pnl=80.0,  # 100 profit - 20 costs
            fee=10.0,
            spread_cost=10.0,
        ),
        Trade(
            entry_time=base_time + timedelta(hours=2),
            exit_time=base_time + timedelta(hours=3),
            entry_price=1100.0,
            exit_price=1050.0,
            side=SignalType.BUY,
            pnl=-70.0,  # -50 loss - 20 costs
            fee=10.0,
            spread_cost=10.0,
        ),
        Trade(
            entry_time=base_time + timedelta(hours=4),
            exit_time=base_time + timedelta(hours=5),
            entry_price=1050.0,
            exit_price=1200.0,
            side=SignalType.BUY,
            pnl=130.0,  # 150 profit - 20 costs
            fee=10.0,
            spread_cost=10.0,
        ),
    ]


@pytest.fixture
def sample_equity_curve() -> pd.Series:
    """Equity curve corresponding to sample_trades."""
    timestamps = pd.date_range(
        start="2024-01-01", periods=100, freq="5min", tz="UTC"
    )
    # Start at 1,000,000, go up, down, then up
    values = np.linspace(1_000_000, 1_000_140, 100)
    return pd.Series(values, index=timestamps)


class TestCalculateMethod:
    """Tests for the full calculate() method."""

    def test_basic_calculate(self, calculator, sample_trades, sample_equity_curve):
        """calculate() produces a valid MetricsResult with correct values."""
        result = calculator.calculate(sample_trades, sample_equity_curve)

        assert isinstance(result, MetricsResult)
        assert result.no_trades is False
        assert result.total_trades == 3
        assert result.total_pnl == pytest.approx(140.0)  # 80 - 70 + 130

    def test_win_rate_calculation(self, calculator, sample_trades, sample_equity_curve):
        """Win rate = winning trades / total trades."""
        result = calculator.calculate(sample_trades, sample_equity_curve)
        # 2 winning (80, 130), 1 losing (-70)
        assert result.win_rate == pytest.approx(2.0 / 3.0)

    def test_avg_profit_calculation(self, calculator, sample_trades, sample_equity_curve):
        """avg_profit = sum(profits) / count(winning_trades)."""
        result = calculator.calculate(sample_trades, sample_equity_curve)
        # Winning: 80, 130 → avg = 105
        assert result.avg_profit == pytest.approx(105.0)

    def test_avg_loss_calculation(self, calculator, sample_trades, sample_equity_curve):
        """avg_loss = sum(losses) / count(losing_trades)."""
        result = calculator.calculate(sample_trades, sample_equity_curve)
        # Losing: -70 → avg = -70
        assert result.avg_loss == pytest.approx(-70.0)

    def test_profit_factor_in_result(self, calculator, sample_trades, sample_equity_curve):
        """profit_factor = gross_profit / abs(gross_loss)."""
        result = calculator.calculate(sample_trades, sample_equity_curve)
        # gross_profit = 80 + 130 = 210, gross_loss = abs(-70) = 70
        assert result.profit_factor == pytest.approx(210.0 / 70.0)


class TestZeroTradesEdgeCase:
    """Tests for zero-trade scenario (Requirement 5.7)."""

    def test_no_trades_returns_safe_defaults(self, calculator):
        """Empty trade list returns no_trades=True with safe defaults."""
        equity = pd.Series(
            [1_000_000.0] * 10,
            index=pd.date_range("2024-01-01", periods=10, freq="5min", tz="UTC"),
        )
        result = calculator.calculate([], equity)

        assert result.no_trades is True
        assert result.total_trades == 0
        assert result.sharpe_ratio == 0.0
        assert result.max_drawdown == 0.0
        assert result.win_rate == 0.0
        assert result.profit_factor == 0.0
        assert result.avg_profit == 0.0
        assert result.avg_loss == 0.0
        assert result.annual_return == 0.0
        assert result.total_pnl == 0.0

    def test_no_trades_no_division_by_zero(self, calculator):
        """No ZeroDivisionError when there are no trades."""
        equity = pd.Series(
            [1_000_000.0] * 5,
            index=pd.date_range("2024-01-01", periods=5, freq="5min", tz="UTC"),
        )
        # This should not raise any exception
        result = calculator.calculate([], equity)
        assert result.no_trades is True


class TestSingleTradeScenarios:
    """Tests for single-trade edge cases through calculate() (Requirement 5.7)."""

    def test_single_winning_trade(self, calculator):
        """Single winning trade produces valid metrics."""
        base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
        trades = [
            Trade(
                entry_time=base_time,
                exit_time=base_time + timedelta(hours=1),
                entry_price=1000.0,
                exit_price=1100.0,
                side=SignalType.BUY,
                pnl=100.0,
                fee=0.0,
                spread_cost=0.0,
            ),
        ]
        equity = pd.Series(
            [1_000_000.0, 1_000_050.0, 1_000_100.0],
            index=pd.date_range("2024-01-01", periods=3, freq="5min", tz="UTC"),
        )
        result = calculator.calculate(trades, equity)

        assert result.no_trades is False
        assert result.total_trades == 1
        assert result.win_rate == 1.0
        assert result.profit_factor == float("inf")
        assert result.avg_profit == 100.0
        assert result.avg_loss == 0.0
        assert result.total_pnl == 100.0

    def test_single_losing_trade(self, calculator):
        """Single losing trade produces valid metrics."""
        base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
        trades = [
            Trade(
                entry_time=base_time,
                exit_time=base_time + timedelta(hours=1),
                entry_price=1100.0,
                exit_price=1000.0,
                side=SignalType.BUY,
                pnl=-100.0,
                fee=0.0,
                spread_cost=0.0,
            ),
        ]
        equity = pd.Series(
            [1_000_000.0, 999_950.0, 999_900.0],
            index=pd.date_range("2024-01-01", periods=3, freq="5min", tz="UTC"),
        )
        result = calculator.calculate(trades, equity)

        assert result.no_trades is False
        assert result.total_trades == 1
        assert result.win_rate == 0.0
        assert result.profit_factor == 0.0
        assert result.avg_profit == 0.0
        assert result.avg_loss == -100.0
        assert result.total_pnl == -100.0


class TestAllWinningAllLosing:
    """Tests for all-winning and all-losing scenarios through calculate() (Requirement 5.7)."""

    def test_all_winning_trades(self, calculator):
        """All winning trades produce expected metrics."""
        base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
        trades = [
            Trade(
                entry_time=base_time + timedelta(hours=i),
                exit_time=base_time + timedelta(hours=i + 1),
                entry_price=1000.0,
                exit_price=1050.0,
                side=SignalType.BUY,
                pnl=50.0,
                fee=0.0,
                spread_cost=0.0,
            )
            for i in range(3)
        ]
        equity = pd.Series(
            [1_000_000.0, 1_000_050.0, 1_000_100.0, 1_000_150.0],
            index=pd.date_range("2024-01-01", periods=4, freq="1h", tz="UTC"),
        )
        result = calculator.calculate(trades, equity)

        assert result.no_trades is False
        assert result.total_trades == 3
        assert result.win_rate == 1.0
        assert result.profit_factor == float("inf")
        assert result.avg_profit == 50.0
        assert result.avg_loss == 0.0
        assert result.total_pnl == 150.0

    def test_all_losing_trades(self, calculator):
        """All losing trades produce expected metrics."""
        base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
        trades = [
            Trade(
                entry_time=base_time + timedelta(hours=i),
                exit_time=base_time + timedelta(hours=i + 1),
                entry_price=1050.0,
                exit_price=1000.0,
                side=SignalType.BUY,
                pnl=-50.0,
                fee=0.0,
                spread_cost=0.0,
            )
            for i in range(3)
        ]
        equity = pd.Series(
            [1_000_000.0, 999_950.0, 999_900.0, 999_850.0],
            index=pd.date_range("2024-01-01", periods=4, freq="1h", tz="UTC"),
        )
        result = calculator.calculate(trades, equity)

        assert result.no_trades is False
        assert result.total_trades == 3
        assert result.win_rate == 0.0
        assert result.profit_factor == 0.0
        assert result.avg_profit == 0.0
        assert result.avg_loss == -50.0
        assert result.total_pnl == -150.0


class TestSharpeRatio:
    """Tests for sharpe_ratio() method."""

    def test_sharpe_with_known_values(self, calculator):
        """Sharpe = (mean - rf) / std * sqrt(365)."""
        # Simple returns series
        returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.01])
        result = calculator.sharpe_ratio(returns, risk_free_rate=0.0)

        mean_ret = returns.mean()
        std_ret = returns.std()
        expected = mean_ret / std_ret * np.sqrt(365)
        assert result == pytest.approx(expected)

    def test_sharpe_with_risk_free_rate(self, calculator):
        """Sharpe accounts for risk-free rate."""
        returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.01])
        rf = 0.001
        result = calculator.sharpe_ratio(returns, risk_free_rate=rf)

        mean_ret = returns.mean() - rf
        std_ret = returns.std()
        expected = mean_ret / std_ret * np.sqrt(365)
        assert result == pytest.approx(expected)

    def test_sharpe_zero_std_returns_zero(self, calculator):
        """Constant returns (std=0) should return 0."""
        returns = pd.Series([0.01, 0.01, 0.01, 0.01])
        result = calculator.sharpe_ratio(returns)
        assert result == 0.0

    def test_sharpe_single_return_returns_zero(self, calculator):
        """Single return (insufficient data) should return 0."""
        returns = pd.Series([0.01])
        result = calculator.sharpe_ratio(returns)
        assert result == 0.0

    def test_sharpe_empty_returns_zero(self, calculator):
        """Empty returns should return 0."""
        returns = pd.Series([], dtype=float)
        result = calculator.sharpe_ratio(returns)
        assert result == 0.0


class TestMaxDrawdown:
    """Tests for max_drawdown() method."""

    def test_max_drawdown_with_known_values(self, calculator):
        """Known drawdown scenario."""
        # Peak at 1100, drops to 900 → drawdown = (1100 - 900) / 1100
        equity = pd.Series([1000.0, 1100.0, 900.0, 1000.0, 1050.0])
        result = calculator.max_drawdown(equity)
        expected = (1100.0 - 900.0) / 1100.0
        assert result == pytest.approx(expected)

    def test_max_drawdown_monotonically_increasing(self, calculator):
        """Always-increasing equity has zero drawdown."""
        equity = pd.Series([100.0, 200.0, 300.0, 400.0, 500.0])
        result = calculator.max_drawdown(equity)
        assert result == 0.0

    def test_max_drawdown_single_point_returns_zero(self, calculator):
        """Single point has zero drawdown."""
        equity = pd.Series([1000.0])
        result = calculator.max_drawdown(equity)
        assert result == 0.0

    def test_max_drawdown_constant_equity(self, calculator):
        """Constant equity has zero drawdown."""
        equity = pd.Series([1000.0, 1000.0, 1000.0])
        result = calculator.max_drawdown(equity)
        assert result == 0.0


class TestProfitFactor:
    """Tests for profit_factor() method."""

    def test_profit_factor_with_known_trades(self, calculator, sample_trades):
        """profit_factor = sum(profits) / abs(sum(losses))."""
        result = calculator.profit_factor(sample_trades)
        # profits = 80 + 130 = 210, losses = abs(-70) = 70
        assert result == pytest.approx(3.0)

    def test_profit_factor_all_winners(self, calculator):
        """All winning trades → inf profit factor."""
        base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
        trades = [
            Trade(
                entry_time=base_time,
                exit_time=base_time + timedelta(hours=1),
                entry_price=1000.0,
                exit_price=1100.0,
                side=SignalType.BUY,
                pnl=100.0,
                fee=0.0,
                spread_cost=0.0,
            ),
        ]
        result = calculator.profit_factor(trades)
        assert result == float("inf")

    def test_profit_factor_all_losers(self, calculator):
        """All losing trades → 0 profit factor."""
        base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
        trades = [
            Trade(
                entry_time=base_time,
                exit_time=base_time + timedelta(hours=1),
                entry_price=1100.0,
                exit_price=1000.0,
                side=SignalType.BUY,
                pnl=-100.0,
                fee=0.0,
                spread_cost=0.0,
            ),
        ]
        result = calculator.profit_factor(trades)
        assert result == 0.0

    def test_profit_factor_empty_trades(self, calculator):
        """Empty trades list → 0."""
        result = calculator.profit_factor([])
        assert result == 0.0


class TestAnnualReturn:
    """Tests for annualized return calculation."""

    def test_annual_return_known_scenario(self, calculator):
        """Test annual return with known equity growth over known period."""
        base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
        # 100 days of data, equity grows from 1,000,000 to 1,100,000 (10% in 100 days)
        timestamps = pd.date_range(start=base_time, periods=100, freq="1D")
        initial = 1_000_000.0
        final = 1_100_000.0
        values = np.linspace(initial, final, 100)
        equity = pd.Series(values, index=timestamps)

        # Create a single trade
        trades = [
            Trade(
                entry_time=base_time,
                exit_time=base_time + timedelta(days=99),
                entry_price=1000.0,
                exit_price=1100.0,
                side=SignalType.BUY,
                pnl=100_000.0,
                fee=0.0,
                spread_cost=0.0,
            ),
        ]

        result = calculator.calculate(trades, equity)
        # annual_return = (1.1)^(365/99) - 1
        expected = (final / initial) ** (365.0 / 99.0) - 1.0
        assert result.annual_return == pytest.approx(expected, rel=1e-3)
