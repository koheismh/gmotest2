"""Unit tests for the Visualizer module.

Tests cover HTML report generation, standalone nature, filename conventions,
and strategy comparison functionality.
"""

import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models import (
    BacktestConfig,
    BacktestResult,
    Interval,
    MetricsResult,
    Signal,
    SignalType,
    Symbol,
    Trade,
)
from src.visualizer import Visualizer


@pytest.fixture
def sample_config() -> BacktestConfig:
    """テスト用のバックテスト設定."""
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
def sample_metrics() -> MetricsResult:
    """テスト用の評価指標."""
    return MetricsResult(
        sharpe_ratio=1.5,
        max_drawdown=0.05,
        win_rate=0.6,
        profit_factor=1.8,
        total_trades=10,
        avg_profit=50000.0,
        avg_loss=-30000.0,
        annual_return=0.15,
        total_pnl=200000.0,
    )


@pytest.fixture
def sample_trades(sample_ohlcv_df: pd.DataFrame) -> list[Trade]:
    """テスト用の取引リスト."""
    dates = sample_ohlcv_df.index
    return [
        Trade(
            entry_time=dates[10],
            exit_time=dates[20],
            entry_price=5000000.0,
            exit_price=5100000.0,
            side=SignalType.BUY,
            pnl=95000.0,
            fee=5050.0,
            spread_cost=200.0,
        ),
        Trade(
            entry_time=dates[30],
            exit_time=dates[40],
            entry_price=5200000.0,
            exit_price=5150000.0,
            side=SignalType.SELL,
            pnl=45000.0,
            fee=5175.0,
            spread_cost=200.0,
        ),
    ]


@pytest.fixture
def sample_equity_curve(sample_ohlcv_df: pd.DataFrame) -> pd.Series:
    """テスト用の損益曲線."""
    dates = sample_ohlcv_df.index
    values = [1_000_000.0 + i * 2000 for i in range(len(dates))]
    return pd.Series(values, index=dates)


@pytest.fixture
def sample_result(
    sample_trades: list[Trade],
    sample_equity_curve: pd.Series,
    sample_metrics: MetricsResult,
    sample_config: BacktestConfig,
) -> BacktestResult:
    """テスト用のバックテスト結果."""
    return BacktestResult(
        trades=sample_trades,
        equity_curve=sample_equity_curve,
        metrics=sample_metrics,
        config=sample_config,
        strategy_name="sma_crossover",
    )


class TestVisualizerGenerateReport:
    """generate_report() のテスト."""

    def test_generates_html_file(
        self, sample_result: BacktestResult, sample_ohlcv_df: pd.DataFrame, tmp_path: Path
    ):
        """HTMLファイルが正常に生成されること."""
        visualizer = Visualizer()
        report_path = visualizer.generate_report(sample_result, sample_ohlcv_df, tmp_path)

        assert report_path.exists()
        assert report_path.suffix == ".html"
        assert report_path.stat().st_size > 0

    def test_filename_convention(
        self, sample_result: BacktestResult, sample_ohlcv_df: pd.DataFrame, tmp_path: Path
    ):
        """ファイル名が規約に従っていること."""
        visualizer = Visualizer()
        report_path = visualizer.generate_report(sample_result, sample_ohlcv_df, tmp_path)

        filename = report_path.name
        assert "sma_crossover" in filename
        assert "BTC_JPY" in filename
        assert "5min" in filename
        assert "20240101" in filename
        assert "20240630" in filename
        assert filename.endswith(".html")
        # Check full pattern: {strategy}_{symbol}_{interval}_{start}_{end}_{timestamp}.html
        pattern = r"^sma_crossover_BTC_JPY_5min_20240101_20240630_\d{8}_\d{6}\.html$"
        assert re.match(pattern, filename), f"Filename {filename} doesn't match expected pattern"

    def test_report_is_standalone(
        self, sample_result: BacktestResult, sample_ohlcv_df: pd.DataFrame, tmp_path: Path
    ):
        """外部依存なしのスタンドアロンHTMLであること."""
        visualizer = Visualizer()
        report_path = visualizer.generate_report(sample_result, sample_ohlcv_df, tmp_path)
        content = report_path.read_text(encoding="utf-8")

        # No external script or link tags
        external_scripts = re.findall(r'<script\s+src=["\']https?://', content)
        external_links = re.findall(r'<link\s+[^>]*href=["\']https?://', content)
        assert len(external_scripts) == 0, "Found external script tags"
        assert len(external_links) == 0, "Found external link tags"

        # plotly.js embedded inline
        assert "<script>" in content
        # File should be large enough to contain plotly.js (~3.5MB)
        assert report_path.stat().st_size > 1_000_000

    def test_report_contains_all_sections(
        self, sample_result: BacktestResult, sample_ohlcv_df: pd.DataFrame, tmp_path: Path
    ):
        """全セクション（損益曲線、取引履歴、ドローダウン、指標テーブル）が含まれること."""
        visualizer = Visualizer()
        report_path = visualizer.generate_report(sample_result, sample_ohlcv_df, tmp_path)
        content = report_path.read_text(encoding="utf-8")

        assert "Equity Curve" in content
        assert "Trade History" in content
        assert "Drawdown" in content
        assert "Metrics Summary" in content

    def test_report_contains_metrics_values(
        self, sample_result: BacktestResult, sample_ohlcv_df: pd.DataFrame, tmp_path: Path
    ):
        """指標テーブルに値が含まれること."""
        visualizer = Visualizer()
        report_path = visualizer.generate_report(sample_result, sample_ohlcv_df, tmp_path)
        content = report_path.read_text(encoding="utf-8")

        assert "Win Rate" in content
        assert "Sharpe Ratio" in content
        assert "Max Drawdown" in content
        assert "Profit Factor" in content
        assert "Total Trades" in content

    def test_creates_output_directory(
        self, sample_result: BacktestResult, sample_ohlcv_df: pd.DataFrame, tmp_path: Path
    ):
        """出力ディレクトリが存在しない場合に作成すること."""
        output_dir = tmp_path / "nested" / "reports"
        visualizer = Visualizer()
        report_path = visualizer.generate_report(sample_result, sample_ohlcv_df, output_dir)

        assert output_dir.exists()
        assert report_path.exists()


class TestVisualizerCompareStrategies:
    """compare_strategies() のテスト."""

    def test_generates_comparison_report(
        self, sample_result: BacktestResult, tmp_path: Path
    ):
        """比較レポートが生成されること."""
        result2 = BacktestResult(
            trades=sample_result.trades,
            equity_curve=sample_result.equity_curve * 1.1,
            metrics=sample_result.metrics,
            config=sample_result.config,
            strategy_name="bollinger_bands",
        )

        visualizer = Visualizer()
        path = visualizer.compare_strategies([sample_result, result2], tmp_path)

        assert path.exists()
        assert path.suffix == ".html"

    def test_comparison_filename(
        self, sample_result: BacktestResult, tmp_path: Path
    ):
        """比較レポートのファイル名がcomparison_{timestamp}.htmlであること."""
        visualizer = Visualizer()
        path = visualizer.compare_strategies([sample_result], tmp_path)

        pattern = r"^comparison_\d{8}_\d{6}\.html$"
        assert re.match(pattern, path.name), f"Filename {path.name} doesn't match pattern"

    def test_comparison_contains_all_strategies(
        self, sample_result: BacktestResult, tmp_path: Path
    ):
        """比較レポートに全戦略名が含まれること."""
        result2 = BacktestResult(
            trades=sample_result.trades,
            equity_curve=sample_result.equity_curve * 0.9,
            metrics=sample_result.metrics,
            config=sample_result.config,
            strategy_name="rsi_mean_reversion",
        )

        visualizer = Visualizer()
        path = visualizer.compare_strategies([sample_result, result2], tmp_path)
        content = path.read_text(encoding="utf-8")

        assert "sma_crossover" in content
        assert "rsi_mean_reversion" in content

    def test_comparison_is_standalone(
        self, sample_result: BacktestResult, tmp_path: Path
    ):
        """比較レポートもスタンドアロンであること."""
        visualizer = Visualizer()
        path = visualizer.compare_strategies([sample_result], tmp_path)
        content = path.read_text(encoding="utf-8")

        external_scripts = re.findall(r'<script\s+src=["\']https?://', content)
        assert len(external_scripts) == 0


class TestVisualizerHelpers:
    """Helper methods のテスト."""

    def test_plot_equity_curve_returns_html(self, sample_equity_curve: pd.Series):
        """_plot_equity_curve がHTMLフラグメントを返すこと."""
        visualizer = Visualizer()
        html = visualizer._plot_equity_curve(sample_equity_curve)

        assert isinstance(html, str)
        assert "plotly" in html.lower() or "div" in html.lower()

    def test_plot_trades_on_chart_returns_html(
        self, sample_ohlcv_df: pd.DataFrame, sample_trades: list[Trade]
    ):
        """_plot_trades_on_chart がHTMLフラグメントを返すこと."""
        visualizer = Visualizer()
        html = visualizer._plot_trades_on_chart(sample_ohlcv_df, sample_trades)

        assert isinstance(html, str)
        assert len(html) > 0

    def test_plot_drawdown_returns_html(self, sample_equity_curve: pd.Series):
        """_plot_drawdown がHTMLフラグメントを返すこと."""
        visualizer = Visualizer()
        html = visualizer._plot_drawdown(sample_equity_curve)

        assert isinstance(html, str)
        assert len(html) > 0

    def test_render_metrics_table_contains_all_fields(self, sample_metrics: MetricsResult):
        """_render_metrics_table が全指標を含むこと."""
        visualizer = Visualizer()
        html = visualizer._render_metrics_table(sample_metrics)

        assert "Total PnL" in html
        assert "Total Trades" in html
        assert "Win Rate" in html
        assert "Profit Factor" in html
        assert "Sharpe Ratio" in html
        assert "Max Drawdown" in html
        assert "Annual Return" in html
        assert "Avg Profit" in html
        assert "Avg Loss" in html

    def test_plot_trades_on_chart_empty_trades(self, sample_ohlcv_df: pd.DataFrame):
        """取引なしでもチャートが生成されること."""
        visualizer = Visualizer()
        html = visualizer._plot_trades_on_chart(sample_ohlcv_df, [])

        assert isinstance(html, str)
        assert len(html) > 0
