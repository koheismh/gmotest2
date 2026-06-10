"""Property-based tests for Visualizer module.

# Feature: crypto-backtest-engine, Property 14: HTML Report Completeness and Self-Containedness
# Feature: crypto-backtest-engine, Property 15: Report Filename Convention
"""

import re
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from src.engine.engine import BacktestEngine
from src.models import (
    BacktestConfig,
    BacktestResult,
    Interval,
    MetricsResult,
    ParameterDef,
    Signal,
    SignalType,
    Symbol,
    Trade,
)
from src.strategy.base import BaseStrategy
from src.visualizer.visualizer import Visualizer
from tests.generators import ohlcv_dataframes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class AlternateBuySellStrategy(BaseStrategy):
    """Strategy that generates alternating BUY and SELL signals.

    After a short warmup period, emits BUY on even signal counts and SELL
    on odd signal counts. This guarantees trades are generated for testing
    visualizer properties.
    """

    def __init__(self, warmup: int = 3):
        self.warmup = warmup
        self._signal_count = 0

    def name(self) -> str:
        return "alternate_buy_sell"

    @classmethod
    def parameters(cls) -> list[ParameterDef]:
        return [
            ParameterDef("warmup", int, 3, "Bars to wait before first signal"),
        ]

    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """Generate alternating BUY/SELL signals after warmup period."""
        last_row = data.iloc[-1]
        timestamp = last_row.name
        price = float(last_row["close"])

        if len(data) <= self.warmup:
            return Signal(
                signal_type=SignalType.HOLD,
                timestamp=timestamp,
                price=price,
            )

        # Alternate between BUY and SELL
        if self._signal_count % 2 == 0:
            signal_type = SignalType.BUY
        else:
            signal_type = SignalType.SELL

        self._signal_count += 1

        return Signal(
            signal_type=signal_type,
            timestamp=timestamp,
            price=price,
        )


def _make_backtest_result(
    strategy_name: str,
    symbol: Symbol,
    interval: Interval,
    start_date: datetime,
    end_date: datetime,
) -> BacktestResult:
    """Create a minimal BacktestResult for filename generation testing."""
    config = BacktestConfig(
        initial_capital=1_000_000.0,
        symbol=symbol,
        interval=interval,
        start_date=start_date,
        end_date=end_date,
        fee_rate=0.0005,
        spread=100.0,
    )

    # Minimal equity curve (just needs to exist for report generation)
    timestamps = pd.date_range(
        start=start_date, periods=10, freq="5min", tz="UTC"
    )
    equity_curve = pd.Series(
        [1_000_000.0 + i * 100 for i in range(10)], index=timestamps
    )

    metrics = MetricsResult(
        sharpe_ratio=1.5,
        max_drawdown=0.05,
        win_rate=0.6,
        profit_factor=1.8,
        total_trades=10,
        avg_profit=5000.0,
        avg_loss=-3000.0,
        annual_return=0.12,
        total_pnl=20000.0,
    )

    return BacktestResult(
        trades=[],
        equity_curve=equity_curve,
        metrics=metrics,
        config=config,
        strategy_name=strategy_name,
    )


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------

# Strategy names that are realistic lowercase with underscores
strategy_names = st.sampled_from([
    "sma_crossover",
    "bollinger_bands",
    "rsi_mean_reversion",
    "macd_trend",
    "simple_ma",
])

symbols = st.sampled_from(list(Symbol))
intervals = st.sampled_from(list(Interval))


@st.composite
def backtest_result_for_filename(draw: st.DrawFn) -> BacktestResult:
    """Generate a BacktestResult suitable for filename convention testing."""
    strategy_name = draw(strategy_names)
    symbol = draw(symbols)
    interval = draw(intervals)

    start_date = draw(
        st.datetimes(
            min_value=datetime(2020, 1, 1),
            max_value=datetime(2024, 6, 1),
            timezones=st.just(timezone.utc),
        )
    )
    days_offset = draw(st.integers(min_value=1, max_value=365))
    end_date = start_date + timedelta(days=days_offset)

    return _make_backtest_result(strategy_name, symbol, interval, start_date, end_date)


# ---------------------------------------------------------------------------
# Feature: crypto-backtest-engine, Property 14: HTML Report Completeness and Self-Containedness
# **Validates: Requirements 6.1, 6.6**
# ---------------------------------------------------------------------------


@settings(max_examples=50, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(df=ohlcv_dataframes(min_rows=30, max_rows=100))
def test_html_report_completeness_and_self_containedness(df: pd.DataFrame) -> None:
    """Property 14: For any valid BacktestResult, the generated HTML report
    should contain sections for equity curve, trade history, drawdown chart,
    and metrics table, and should contain no external resource links (all
    JavaScript and CSS must be inline/embedded).

    **Validates: Requirements 6.1, 6.6**
    """
    # 1. Generate a valid BacktestResult by running the engine with a strategy
    strategy = AlternateBuySellStrategy(warmup=3)

    config = BacktestConfig(
        initial_capital=1_000_000.0,
        symbol=Symbol.BTC_JPY,
        interval=Interval.MIN_5,
        start_date=datetime(2020, 1, 1, tzinfo=timezone.utc),
        end_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
        fee_rate=0.0005,
        spread=100.0,
    )

    engine = BacktestEngine()
    result = engine.run(strategy, df, config)

    # 2. Call Visualizer.generate_report()
    visualizer = Visualizer()

    with tempfile.TemporaryDirectory() as tmp_dir:
        output_dir = Path(tmp_dir)
        report_path = visualizer.generate_report(result, df, output_dir)

        # 3. Read the generated HTML file
        assert report_path.exists(), f"Report file was not created at {report_path}"
        html_content = report_path.read_text(encoding="utf-8")

        # 4. Assert it contains "Equity Curve" section
        assert "Equity Curve" in html_content, (
            "HTML report must contain 'Equity Curve' section"
        )

        # 5. Assert it contains "Trade History" section
        assert "Trade History" in html_content, (
            "HTML report must contain 'Trade History' section"
        )

        # 6. Assert it contains "Drawdown" section
        assert "Drawdown" in html_content, (
            "HTML report must contain 'Drawdown' section"
        )

        # 7. Assert it contains "metrics-table" class (metrics table)
        assert "metrics-table" in html_content, (
            "HTML report must contain 'metrics-table' class for metrics table"
        )

        # 8. Assert it does NOT contain external script/link references
        # (no src="http or href="http for JS/CSS - only embedded plotly.js)
        external_script_pattern = re.compile(
            r'<script[^>]+src\s*=\s*["\']https?://', re.IGNORECASE
        )
        assert not external_script_pattern.search(html_content), (
            "HTML report must not contain external script references "
            "(src='http...'). All JS must be inline/embedded."
        )

        external_css_pattern = re.compile(
            r'<link[^>]+href\s*=\s*["\']https?://', re.IGNORECASE
        )
        assert not external_css_pattern.search(html_content), (
            "HTML report must not contain external CSS references "
            "(href='http...'). All CSS must be inline/embedded."
        )

        # 9. Assert it contains <script> tag with plotly.js content (self-contained)
        assert "<script>" in html_content, (
            "HTML report must contain an inline <script> tag with plotly.js"
        )
        # Verify it actually contains plotly content (plotly defines the Plotly object)
        assert "Plotly" in html_content, (
            "HTML report must contain embedded Plotly.js library content"
        )


# ---------------------------------------------------------------------------
# Feature: crypto-backtest-engine, Property 15: Report Filename Convention
# **Validates: Requirements 6.4**
# ---------------------------------------------------------------------------

# Regex pattern for valid report filenames:
# {strategy}_{symbol}_{interval}_{start}_{end}_{timestamp}.html
# where symbol is BTC_JPY or ETH_JPY, interval is 5min or 15min,
# start/end are YYYYMMDD, timestamp is YYYYMMDD_HHMMSS
FILENAME_PATTERN = re.compile(
    r"^[a-z_]+_(BTC_JPY|ETH_JPY)_(5min|15min)_\d{8}_\d{8}_\d{8}_\d{6}\.html$"
)


@settings(max_examples=50, deadline=None)
@given(result=backtest_result_for_filename())
def test_report_filename_convention(result: BacktestResult):
    """For any strategy name and backtest execution timestamp, the generated
    report filename should match the pattern
    {strategy}_{symbol}_{interval}_{start}_{end}_{timestamp}.html
    with all components present.

    **Validates: Requirements 6.4**
    """
    visualizer = Visualizer()

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)

        # Create minimal OHLCV data for report generation
        timestamps = pd.date_range(
            start=result.config.start_date, periods=10, freq="5min", tz="UTC"
        )
        ohlcv_data = pd.DataFrame(
            {
                "open": [5_000_000.0] * 10,
                "high": [5_100_000.0] * 10,
                "low": [4_900_000.0] * 10,
                "close": [5_050_000.0] * 10,
                "volume": [1.0] * 10,
            },
            index=timestamps,
        )

        # Generate the report
        report_path = visualizer.generate_report(result, ohlcv_data, output_dir)

        # Extract just the filename
        filename = report_path.name

        # Assert filename matches the expected pattern
        assert FILENAME_PATTERN.match(filename), (
            f"Filename '{filename}' does not match expected pattern "
            f"'{{strategy}}_{{symbol}}_{{interval}}_{{start}}_{{end}}_{{timestamp}}.html'"
        )

        # Verify all components are present
        # Strategy name
        assert filename.startswith(result.strategy_name + "_"), (
            f"Filename '{filename}' does not start with strategy name "
            f"'{result.strategy_name}_'"
        )

        # Symbol
        symbol_value = result.config.symbol.value
        assert symbol_value in filename, (
            f"Filename '{filename}' does not contain symbol '{symbol_value}'"
        )

        # Interval
        interval_value = result.config.interval.value
        assert interval_value in filename, (
            f"Filename '{filename}' does not contain interval '{interval_value}'"
        )

        # Start date (YYYYMMDD format)
        start_str = result.config.start_date.strftime("%Y%m%d")
        assert start_str in filename, (
            f"Filename '{filename}' does not contain start date '{start_str}'"
        )

        # End date (YYYYMMDD format)
        end_str = result.config.end_date.strftime("%Y%m%d")
        assert end_str in filename, (
            f"Filename '{filename}' does not contain end date '{end_str}'"
        )

        # File extension
        assert filename.endswith(".html"), (
            f"Filename '{filename}' does not end with '.html'"
        )

        # Verify file was actually created
        assert report_path.exists(), (
            f"Report file was not created at '{report_path}'"
        )
