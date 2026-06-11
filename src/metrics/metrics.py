"""Metrics Calculator - バックテスト結果の評価指標を算出

This module computes evaluation metrics from backtest results including
Sharpe ratio, max drawdown, win rate, profit factor, and more.

Full implementation will be completed in task 7.1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import MetricsResult, Trade


class MetricsCalculator:
    """バックテスト結果の評価指標を算出する。

    Computes all key performance metrics from trade results and equity curve.
    Handles edge cases like zero trades gracefully.
    """

    def calculate(
        self,
        trades: list[Trade],
        equity_curve: pd.Series,
        trading_days: int = 365,
    ) -> MetricsResult:
        """全指標を一括算出する。

        Args:
            trades: 完了した取引のリスト。
            equity_curve: 時系列の資産推移。
            trading_days: 年間営業日数（暗号資産は365日）。

        Returns:
            MetricsResult: 全評価指標を含む結果。
        """
        if not trades:
            return MetricsResult(
                sharpe_ratio=0.0,
                max_drawdown=0.0,
                win_rate=0.0,
                profit_factor=0.0,
                total_trades=0,
                avg_profit=0.0,
                avg_loss=0.0,
                annual_return=0.0,
                total_pnl=0.0,
                no_trades=True,
            )

        # Extract PnL values
        pnl_values = [t.pnl for t in trades if t.pnl is not None]
        total_pnl = sum(pnl_values)

        # Win/Loss classification
        winning_trades = [p for p in pnl_values if p > 0]
        losing_trades = [p for p in pnl_values if p <= 0]

        total_trades = len(pnl_values)
        win_rate = len(winning_trades) / total_trades if total_trades > 0 else 0.0

        # Average profit/loss
        avg_profit = (
            sum(winning_trades) / len(winning_trades) if winning_trades else 0.0
        )
        avg_loss = sum(losing_trades) / len(losing_trades) if losing_trades else 0.0

        # Profit factor
        gross_profit = sum(winning_trades) if winning_trades else 0.0
        gross_loss = abs(sum(losing_trades)) if losing_trades else 0.0
        profit_factor = (
            gross_profit / gross_loss if gross_loss > 0 else float("inf")
        )

        # Max drawdown
        max_dd = self.max_drawdown(equity_curve)

        # Returns for Sharpe calculation
        returns = equity_curve.pct_change().dropna()
        sharpe = self.sharpe_ratio(returns, trading_days=trading_days)

        # Annual return
        if len(equity_curve) > 1:
            initial_equity = equity_curve.iloc[0]
            final_equity = equity_curve.iloc[-1]
            # Calculate number of days in the backtest
            if hasattr(equity_curve.index, 'to_pydatetime'):
                time_span = (equity_curve.index[-1] - equity_curve.index[0])
                days = max(time_span.total_seconds() / 86400, 1)
            else:
                days = max(len(equity_curve) - 1, 1)
            if initial_equity > 0:
                ratio = final_equity / initial_equity
                if ratio <= 0:
                    # Negative or zero equity means total loss; clamp to -1.0
                    annual_return = -1.0
                else:
                    annual_return = (
                        ratio ** (trading_days / days) - 1
                    )
            else:
                annual_return = 0.0
        else:
            annual_return = 0.0

        return MetricsResult(
            sharpe_ratio=sharpe,
            max_drawdown=max_dd,
            win_rate=win_rate,
            profit_factor=profit_factor,
            total_trades=total_trades,
            avg_profit=avg_profit,
            avg_loss=avg_loss,
            annual_return=annual_return,
            total_pnl=total_pnl,
            no_trades=False,
        )

    def sharpe_ratio(
        self,
        returns: pd.Series,
        risk_free_rate: float = 0.0,
        trading_days: int = 365,
    ) -> float:
        """シャープレシオを算出する。

        Formula: (mean_return - risk_free_rate) / std_return * sqrt(annualization)

        Args:
            returns: Period returns series.
            risk_free_rate: Risk-free rate (default 0).
            trading_days: Annual trading days for annualization.

        Returns:
            Sharpe ratio value.
        """
        if len(returns) < 2:
            return 0.0

        std = returns.std()
        if std == 0 or np.isnan(std):
            return 0.0

        mean_return = returns.mean() - risk_free_rate
        annualization_factor = np.sqrt(trading_days)
        return float(mean_return / std * annualization_factor)

    def max_drawdown(self, equity_curve: pd.Series) -> float:
        """最大ドローダウンを算出する。

        Formula: max((peak - value) / peak) for all points.

        Args:
            equity_curve: Time series of portfolio value.

        Returns:
            Maximum drawdown as a positive fraction (e.g., 0.1 = 10% drawdown).
        """
        if len(equity_curve) < 2:
            return 0.0

        cummax = equity_curve.cummax()
        drawdown = (cummax - equity_curve) / cummax
        # Handle division by zero (if cummax is 0)
        drawdown = drawdown.replace([np.inf, -np.inf], 0.0).fillna(0.0)
        return float(drawdown.max())

    def profit_factor(self, trades: list[Trade]) -> float:
        """プロフィットファクターを算出する。

        Formula: sum(profits) / abs(sum(losses))

        Args:
            trades: List of completed trades.

        Returns:
            Profit factor value.
        """
        pnl_values = [t.pnl for t in trades if t.pnl is not None]
        profits = sum(p for p in pnl_values if p > 0)
        losses = abs(sum(p for p in pnl_values if p <= 0))

        if losses == 0:
            return float("inf") if profits > 0 else 0.0
        return profits / losses
