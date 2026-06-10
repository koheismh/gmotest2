"""Visualizer - HTMLレポート生成

バックテスト結果をインタラクティブなHTMLレポートとして出力する。
plotlyを使用してスタンドアロンHTML（外部依存なし）を生成する。

Usage Example
-------------
.. code-block:: python

    from src.visualizer import Visualizer
    from pathlib import Path

    visualizer = Visualizer()
    report_path = visualizer.generate_report(result, ohlcv_data, Path("reports"))
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.models import BacktestResult, MetricsResult, Trade

logger = logging.getLogger("backtest.visualizer")


class Visualizer:
    """HTMLレポート生成

    バックテスト結果をplotlyを用いたインタラクティブなスタンドアロンHTMLレポート
    として生成する。外部CDN依存なしでブラウザ閲覧可能。

    Features:
        - 損益曲線（累積PnL）チャート
        - 価格チャート上の取引ポイント表示
        - ドローダウン推移グラフ
        - 評価指標サマリーテーブル
        - 複数戦略比較チャート
        - スタンドアロンHTML（plotly.js埋め込み）
    """

    def generate_report(
        self,
        result: BacktestResult,
        ohlcv_data: pd.DataFrame,
        output_dir: Path = Path("reports"),
    ) -> Path:
        """スタンドアロンHTMLレポートを生成する。

        損益曲線、取引履歴（価格チャート上）、ドローダウン推移、
        評価指標一覧を含む単一HTMLファイルを生成する。

        Args:
            result: バックテスト結果。
            ohlcv_data: OHLCVデータ（価格チャート表示用）。
            output_dir: レポート出力ディレクトリ。

        Returns:
            生成されたHTMLファイルのパス。
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # Generate individual chart sections
        equity_html = self._plot_equity_curve(result.equity_curve)
        trades_html = self._plot_trades_on_chart(ohlcv_data, result.trades)
        drawdown_html = self._plot_drawdown(result.equity_curve)
        metrics_html = self._render_metrics_table(result.metrics)

        # Build full HTML report
        html_content = self._build_full_report(
            strategy_name=result.strategy_name,
            config=result.config,
            equity_html=equity_html,
            trades_html=trades_html,
            drawdown_html=drawdown_html,
            metrics_html=metrics_html,
        )

        # Generate filename
        filename = self._generate_filename(result)
        output_path = output_dir / filename

        output_path.write_text(html_content, encoding="utf-8")
        logger.info("Report generated: %s", output_path)

        return output_path

    def compare_strategies(
        self,
        results: list[BacktestResult],
        output_dir: Path = Path("reports"),
    ) -> Path:
        """複数戦略の比較レポートを生成する。

        複数の戦略の損益曲線を同一グラフ上にプロットし、
        評価指標を比較するテーブルを生成する。

        Args:
            results: 複数のバックテスト結果リスト。
            output_dir: レポート出力ディレクトリ。

        Returns:
            生成されたHTMLファイルのパス。
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # Create comparison equity curve chart
        fig = go.Figure()

        for result in results:
            fig.add_trace(
                go.Scatter(
                    x=result.equity_curve.index,
                    y=result.equity_curve.values,
                    mode="lines",
                    name=result.strategy_name,
                )
            )

        fig.update_layout(
            title="Strategy Comparison - Equity Curves",
            xaxis_title="Time",
            yaxis_title="Equity (JPY)",
            hovermode="x unified",
            template="plotly_white",
        )

        comparison_chart_html = fig.to_html(
            full_html=False, include_plotlyjs=True
        )

        # Build comparison metrics table
        comparison_metrics_html = self._render_comparison_table(results)

        # Build full HTML
        html_content = self._build_comparison_report(
            comparison_chart_html=comparison_chart_html,
            comparison_metrics_html=comparison_metrics_html,
        )

        # Generate filename with timestamp
        timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        filename = f"comparison_{timestamp}.html"
        output_path = output_dir / filename

        output_path.write_text(html_content, encoding="utf-8")
        logger.info("Comparison report generated: %s", output_path)

        return output_path

    def _plot_equity_curve(self, equity_curve: pd.Series) -> str:
        """損益曲線（累積PnL）のplotly HTMLを生成する。

        Args:
            equity_curve: 時系列の資産推移。

        Returns:
            plotly HTML文字列（div要素）。
        """
        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=equity_curve.index,
                y=equity_curve.values,
                mode="lines",
                name="Equity",
                line=dict(color="#2E86AB", width=2),
                fill="tozeroy",
                fillcolor="rgba(46, 134, 171, 0.1)",
            )
        )

        fig.update_layout(
            title="Equity Curve (Cumulative PnL)",
            xaxis_title="Time",
            yaxis_title="Equity (JPY)",
            hovermode="x unified",
            template="plotly_white",
        )

        return fig.to_html(full_html=False, include_plotlyjs=False)

    def _plot_trades_on_chart(
        self, ohlcv: pd.DataFrame, trades: list[Trade]
    ) -> str:
        """価格チャート上にエントリー/エグジットポイントをプロットする。

        Args:
            ohlcv: OHLCVデータ。
            trades: 取引リスト。

        Returns:
            plotly HTML文字列（div要素）。
        """
        fig = make_subplots(rows=1, cols=1)

        # Candlestick chart
        fig.add_trace(
            go.Candlestick(
                x=ohlcv.index,
                open=ohlcv["open"],
                high=ohlcv["high"],
                low=ohlcv["low"],
                close=ohlcv["close"],
                name="Price",
                increasing_line_color="#26A69A",
                decreasing_line_color="#EF5350",
            )
        )

        # Entry points
        entry_times = []
        entry_prices = []
        entry_texts = []
        exit_times = []
        exit_prices = []
        exit_texts = []

        for trade in trades:
            entry_times.append(trade.entry_time)
            entry_prices.append(trade.entry_price)
            entry_texts.append(f"{trade.side.value} Entry @ {trade.entry_price:.0f}")

            if trade.exit_time is not None and trade.exit_price is not None:
                exit_times.append(trade.exit_time)
                exit_prices.append(trade.exit_price)
                pnl_str = f"+{trade.pnl:.0f}" if trade.pnl and trade.pnl > 0 else f"{trade.pnl:.0f}"
                exit_texts.append(f"Exit @ {trade.exit_price:.0f} (PnL: {pnl_str})")

        # Plot entry markers
        if entry_times:
            fig.add_trace(
                go.Scatter(
                    x=entry_times,
                    y=entry_prices,
                    mode="markers",
                    name="Entry",
                    marker=dict(
                        symbol="triangle-up",
                        size=12,
                        color="#4CAF50",
                        line=dict(width=1, color="black"),
                    ),
                    text=entry_texts,
                    hoverinfo="text+x",
                )
            )

        # Plot exit markers
        if exit_times:
            fig.add_trace(
                go.Scatter(
                    x=exit_times,
                    y=exit_prices,
                    mode="markers",
                    name="Exit",
                    marker=dict(
                        symbol="triangle-down",
                        size=12,
                        color="#F44336",
                        line=dict(width=1, color="black"),
                    ),
                    text=exit_texts,
                    hoverinfo="text+x",
                )
            )

        fig.update_layout(
            title="Price Chart with Trade Points",
            xaxis_title="Time",
            yaxis_title="Price (JPY)",
            xaxis_rangeslider_visible=False,
            hovermode="x unified",
            template="plotly_white",
        )

        return fig.to_html(full_html=False, include_plotlyjs=False)

    def _plot_drawdown(self, equity_curve: pd.Series) -> str:
        """ドローダウン推移グラフを生成する。

        Args:
            equity_curve: 時系列の資産推移。

        Returns:
            plotly HTML文字列（div要素）。
        """
        # Calculate drawdown series
        cummax = equity_curve.cummax()
        drawdown = (equity_curve - cummax) / cummax
        # Replace inf/nan with 0
        drawdown = drawdown.fillna(0.0)

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=drawdown.index,
                y=drawdown.values * 100,  # Convert to percentage
                mode="lines",
                name="Drawdown",
                line=dict(color="#E74C3C", width=2),
                fill="tozeroy",
                fillcolor="rgba(231, 76, 60, 0.2)",
            )
        )

        fig.update_layout(
            title="Drawdown Timeline",
            xaxis_title="Time",
            yaxis_title="Drawdown (%)",
            hovermode="x unified",
            template="plotly_white",
        )

        return fig.to_html(full_html=False, include_plotlyjs=False)

    def _render_metrics_table(self, metrics: MetricsResult) -> str:
        """評価指標サマリーテーブルをHTML文字列として生成する。

        Args:
            metrics: 評価指標の結果。

        Returns:
            HTML table文字列。
        """
        rows = [
            ("Total PnL", f"¥{metrics.total_pnl:,.0f}"),
            ("Total Trades", str(metrics.total_trades)),
            ("Win Rate", f"{metrics.win_rate * 100:.1f}%"),
            ("Profit Factor", f"{metrics.profit_factor:.2f}"),
            ("Sharpe Ratio", f"{metrics.sharpe_ratio:.3f}"),
            ("Max Drawdown", f"{metrics.max_drawdown * 100:.2f}%"),
            ("Annual Return", f"{metrics.annual_return * 100:.2f}%"),
            ("Avg Profit", f"¥{metrics.avg_profit:,.0f}"),
            ("Avg Loss", f"¥{metrics.avg_loss:,.0f}"),
        ]

        table_html = '<table class="metrics-table">\n'
        table_html += "  <thead><tr><th>Metric</th><th>Value</th></tr></thead>\n"
        table_html += "  <tbody>\n"
        for name, value in rows:
            table_html += f"    <tr><td>{name}</td><td>{value}</td></tr>\n"
        table_html += "  </tbody>\n"
        table_html += "</table>"

        return table_html

    def _render_comparison_table(self, results: list[BacktestResult]) -> str:
        """複数戦略の比較テーブルを生成する。

        Args:
            results: 複数のバックテスト結果リスト。

        Returns:
            HTML table文字列。
        """
        headers = [
            "Strategy",
            "Total PnL",
            "Trades",
            "Win Rate",
            "Profit Factor",
            "Sharpe Ratio",
            "Max Drawdown",
        ]

        table_html = '<table class="metrics-table">\n'
        table_html += "  <thead><tr>"
        for h in headers:
            table_html += f"<th>{h}</th>"
        table_html += "</tr></thead>\n"
        table_html += "  <tbody>\n"

        for result in results:
            m = result.metrics
            table_html += "    <tr>"
            table_html += f"<td>{result.strategy_name}</td>"
            table_html += f"<td>¥{m.total_pnl:,.0f}</td>"
            table_html += f"<td>{m.total_trades}</td>"
            table_html += f"<td>{m.win_rate * 100:.1f}%</td>"
            table_html += f"<td>{m.profit_factor:.2f}</td>"
            table_html += f"<td>{m.sharpe_ratio:.3f}</td>"
            table_html += f"<td>{m.max_drawdown * 100:.2f}%</td>"
            table_html += "</tr>\n"

        table_html += "  </tbody>\n"
        table_html += "</table>"

        return table_html

    def _generate_filename(self, result: BacktestResult) -> str:
        """レポートファイル名を生成する。

        Format: {strategy}_{symbol}_{interval}_{start}_{end}_{timestamp}.html

        Args:
            result: バックテスト結果。

        Returns:
            ファイル名文字列。
        """
        strategy = result.strategy_name
        symbol = result.config.symbol.value
        interval = result.config.interval.value
        start = result.config.start_date.strftime("%Y%m%d")
        end = result.config.end_date.strftime("%Y%m%d")
        timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")

        return f"{strategy}_{symbol}_{interval}_{start}_{end}_{timestamp}.html"

    def _build_full_report(
        self,
        strategy_name: str,
        config: "BacktestConfig",
        equity_html: str,
        trades_html: str,
        drawdown_html: str,
        metrics_html: str,
    ) -> str:
        """全セクションを組み合わせて完全なHTMLレポートを生成する。

        plotly.jsを埋め込んだスタンドアロンHTMLを生成する。

        Args:
            strategy_name: 戦略名。
            config: バックテスト設定。
            equity_html: 損益曲線HTMLフラグメント。
            trades_html: 取引チャートHTMLフラグメント。
            drawdown_html: ドローダウンHTMLフラグメント。
            metrics_html: メトリクステーブルHTMLフラグメント。

        Returns:
            完全なHTMLドキュメント文字列。
        """
        # Get plotly.js as inline script
        import plotly

        plotly_js_path = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
        if plotly_js_path.exists():
            plotly_js = plotly_js_path.read_text(encoding="utf-8")
        else:
            # Fallback: use plotly's bundled JS via the offline module
            from plotly.offline import get_plotlyjs

            plotly_js = get_plotlyjs()

        symbol = config.symbol.value
        interval = config.interval.value
        start = config.start_date.strftime("%Y-%m-%d")
        end = config.end_date.strftime("%Y-%m-%d")

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Backtest Report - {strategy_name}</title>
    <script>{plotly_js}</script>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f7fa;
            color: #333;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
        }}
        .config-info {{
            background: #ffffff;
            border-radius: 8px;
            padding: 15px 20px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .config-info span {{
            margin-right: 20px;
            font-size: 14px;
        }}
        .chart-section {{
            background: #ffffff;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .metrics-table {{
            width: 100%;
            border-collapse: collapse;
            background: #ffffff;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .metrics-table th {{
            background-color: #3498db;
            color: white;
            padding: 12px 15px;
            text-align: left;
        }}
        .metrics-table td {{
            padding: 10px 15px;
            border-bottom: 1px solid #ecf0f1;
        }}
        .metrics-table tr:hover {{
            background-color: #f8f9fa;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Backtest Report: {strategy_name}</h1>
        <div class="config-info">
            <span><strong>Symbol:</strong> {symbol}</span>
            <span><strong>Interval:</strong> {interval}</span>
            <span><strong>Period:</strong> {start} to {end}</span>
            <span><strong>Initial Capital:</strong> ¥{config.initial_capital:,.0f}</span>
        </div>

        <h2>Metrics Summary</h2>
        {metrics_html}

        <h2>Equity Curve</h2>
        <div class="chart-section">
            {equity_html}
        </div>

        <h2>Trade History</h2>
        <div class="chart-section">
            {trades_html}
        </div>

        <h2>Drawdown</h2>
        <div class="chart-section">
            {drawdown_html}
        </div>
    </div>
</body>
</html>"""

        return html

    def _build_comparison_report(
        self,
        comparison_chart_html: str,
        comparison_metrics_html: str,
    ) -> str:
        """比較レポートの完全HTMLを生成する。

        Args:
            comparison_chart_html: 比較チャートHTML（plotly.js埋め込み済み）。
            comparison_metrics_html: 比較テーブルHTML。

        Returns:
            完全なHTMLドキュメント文字列。
        """
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Strategy Comparison Report</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f7fa;
            color: #333;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
        }}
        .chart-section {{
            background: #ffffff;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .metrics-table {{
            width: 100%;
            border-collapse: collapse;
            background: #ffffff;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .metrics-table th {{
            background-color: #3498db;
            color: white;
            padding: 12px 15px;
            text-align: left;
        }}
        .metrics-table td {{
            padding: 10px 15px;
            border-bottom: 1px solid #ecf0f1;
        }}
        .metrics-table tr:hover {{
            background-color: #f8f9fa;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Strategy Comparison Report</h1>

        <h2>Equity Curves Comparison</h2>
        <div class="chart-section">
            {comparison_chart_html}
        </div>

        <h2>Metrics Comparison</h2>
        {comparison_metrics_html}
    </div>
</body>
</html>"""

        return html
