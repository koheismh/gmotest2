"""Property-based tests for Metrics Calculator module.

Tests metrics calculation correctness properties using Hypothesis.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from hypothesis import given, settings, HealthCheck

from src.metrics.metrics import MetricsCalculator
from tests.generators import trade_lists


# ---------------------------------------------------------------------------
# Feature: crypto-backtest-engine, Property 13: Metrics Calculation Correctness
# **Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.5, 5.6**
# ---------------------------------------------------------------------------


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
@given(trades=trade_lists(min_trades=2, max_trades=50))
def test_metrics_calculation_correctness(trades) -> None:
    """Property 13: For any non-empty list of trades with known PnL values and
    equity curve, the MetricsCalculator should produce results where:
    sharpe_ratio = (mean_return - rf) / std_return * sqrt(annualization),
    max_drawdown = max((peak - value) / peak),
    win_rate = winning_trades / total_trades,
    profit_factor = sum(profits) / abs(sum(losses)),
    and annual_return = (final_equity / initial_equity)^(365/days) - 1,
    all within floating-point tolerance.

    **Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.5, 5.6**
    """
    # Step 1: Build equity curve from trades (start at 1M, add PnL at each trade)
    initial_equity = 1_000_000.0
    equity_values = [initial_equity]
    for trade in trades:
        equity_values.append(equity_values[-1] + trade.pnl)

    # Create a pandas Series with integer index (one point per trade + initial)
    equity_curve = pd.Series(equity_values, dtype=float)

    # Step 2: Compute expected metrics manually
    pnl_values = [t.pnl for t in trades if t.pnl is not None]
    total_trades = len(pnl_values)

    # --- Win rate ---
    winning_trades = [p for p in pnl_values if p > 0]
    losing_trades = [p for p in pnl_values if p <= 0]
    expected_win_rate = len(winning_trades) / total_trades

    # --- Profit factor ---
    gross_profit = sum(winning_trades) if winning_trades else 0.0
    gross_loss = abs(sum(losing_trades)) if losing_trades else 0.0
    if gross_loss > 0:
        expected_profit_factor = gross_profit / gross_loss
    else:
        expected_profit_factor = float("inf")

    # --- Max drawdown ---
    equity_arr = np.array(equity_values, dtype=float)
    cummax = np.maximum.accumulate(equity_arr)
    # Avoid division by zero for cummax values
    drawdowns = np.where(cummax > 0, (cummax - equity_arr) / cummax, 0.0)
    expected_max_drawdown = float(np.max(drawdowns))

    # --- Sharpe ratio ---
    returns = equity_curve.pct_change().dropna()
    trading_days = 365
    if len(returns) >= 2:
        std_return = returns.std()
        if std_return > 0 and not np.isnan(std_return):
            mean_return = returns.mean()
            expected_sharpe = float(
                (mean_return - 0.0) / std_return * np.sqrt(trading_days)
            )
        else:
            expected_sharpe = 0.0
    else:
        expected_sharpe = 0.0

    # --- Annual return ---
    final_equity = equity_values[-1]
    # days = number of equity points - 1 (since we use integer index)
    days = max(len(equity_curve) - 1, 1)
    if initial_equity > 0 and final_equity > 0:
        expected_annual_return = (final_equity / initial_equity) ** (
            trading_days / days
        ) - 1
    elif initial_equity > 0 and final_equity == 0:
        # 0^(positive) = 0, so annual_return = 0 - 1 = -1.0
        expected_annual_return = -1.0
    elif initial_equity > 0 and final_equity < 0:
        # Implementation clamps negative equity to -1.0 (total loss)
        expected_annual_return = None  # sentinel: handled separately
    else:
        expected_annual_return = 0.0

    # Step 3: Call MetricsCalculator.calculate()
    calculator = MetricsCalculator()
    result = calculator.calculate(trades, equity_curve, trading_days=trading_days)

    # Step 4: Assert each metric matches within tolerance
    tolerance = 1e-6

    # Win rate
    assert abs(result.win_rate - expected_win_rate) < tolerance, (
        f"Win rate mismatch: got {result.win_rate}, expected {expected_win_rate}"
    )

    # Profit factor
    if math.isinf(expected_profit_factor):
        assert math.isinf(result.profit_factor), (
            f"Profit factor should be inf, got {result.profit_factor}"
        )
    else:
        assert abs(result.profit_factor - expected_profit_factor) < tolerance, (
            f"Profit factor mismatch: got {result.profit_factor}, "
            f"expected {expected_profit_factor}"
        )

    # Max drawdown
    assert abs(result.max_drawdown - expected_max_drawdown) < tolerance, (
        f"Max drawdown mismatch: got {result.max_drawdown}, "
        f"expected {expected_max_drawdown}"
    )

    # Sharpe ratio
    assert abs(result.sharpe_ratio - expected_sharpe) < tolerance, (
        f"Sharpe ratio mismatch: got {result.sharpe_ratio}, "
        f"expected {expected_sharpe}"
    )

    # Annual return (use relative tolerance for large values)
    if expected_annual_return is None:
        # Negative equity: implementation clamps to -1.0 (total loss).
        assert result.annual_return == -1.0, (
            f"Annual return for negative equity should be -1.0, "
            f"got {result.annual_return}"
        )
    elif abs(expected_annual_return) > 1.0:
        rel_tol = 1e-6
        assert abs(result.annual_return - expected_annual_return) < abs(
            expected_annual_return
        ) * rel_tol + tolerance, (
            f"Annual return mismatch: got {result.annual_return}, "
            f"expected {expected_annual_return}"
        )
    else:
        assert abs(result.annual_return - expected_annual_return) < tolerance, (
            f"Annual return mismatch: got {result.annual_return}, "
            f"expected {expected_annual_return}"
        )
