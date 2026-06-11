"""Integration tests for CLI pipeline.

Tests the full pipeline: CLI → Engine → Metrics → Visualizer,
as well as error scenarios (missing data, invalid strategy, invalid config).

Validates: Requirements 8.1, 8.2, 8.3, 8.4
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from src.cli import cli
from src.data_store.store import DataStore
from src.models import Interval, StoreConfig, Symbol


@pytest.fixture
def runner() -> CliRunner:
    """Create a CliRunner instance for testing."""
    return CliRunner()


@pytest.fixture
def sample_ohlcv_data() -> pd.DataFrame:
    """Generate sample OHLCV data with enough bars for SMA crossover.

    Creates data with a golden cross pattern to ensure at least one trade
    is generated during the backtest.
    """
    np.random.seed(123)
    n_bars = 100

    timestamps = pd.date_range(
        start="2024-01-01",
        periods=n_bars,
        freq="5min",
        tz="UTC",
    )

    # Create a price series that has a clear uptrend in the second half
    # to trigger an SMA golden cross
    base_price = 5_000_000.0
    # First half: declining, second half: rising
    trend = np.concatenate([
        np.linspace(0, -50000, n_bars // 2),
        np.linspace(-50000, 100000, n_bars // 2),
    ])
    noise = np.random.randn(n_bars) * 5000
    prices = base_price + trend + noise

    df = pd.DataFrame(
        {
            "open": prices,
            "high": prices + np.abs(np.random.randn(n_bars) * 3000),
            "low": prices - np.abs(np.random.randn(n_bars) * 3000),
            "close": prices + np.random.randn(n_bars) * 1000,
            "volume": np.abs(np.random.randn(n_bars) * 5) + 0.1,
        },
        index=timestamps,
    )
    df.index.name = "timestamp"
    return df


@pytest.fixture
def temp_backtest_env(tmp_path: Path, sample_ohlcv_data: pd.DataFrame):
    """Set up a temporary backtest environment with config and data.

    Creates:
    - A config YAML file pointing to the temp data directory
    - Pre-populated OHLCV data via DataStore
    """
    # Create data directory and save test data
    data_dir = tmp_path / "data"
    store = DataStore(config=StoreConfig(base_dir=data_dir))
    store.save(sample_ohlcv_data, Symbol.BTC_JPY, Interval.MIN_5)

    # Create reports directory
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Create config YAML
    config_path = tmp_path / "config.yaml"
    config_content = f"""backtest:
  initial_capital: 1000000
  symbol: BTC_JPY
  interval: 5min
  start_date: "2024-01-01"
  end_date: "2024-01-02"
  fee_rate: 0.0005
  spread: 100

data:
  base_dir: "{data_dir}"

report:
  output_dir: "{reports_dir}"
"""
    config_path.write_text(config_content, encoding="utf-8")

    return {
        "config_path": config_path,
        "data_dir": data_dir,
        "reports_dir": reports_dir,
        "tmp_path": tmp_path,
    }


class TestFullPipelineExecution:
    """Test full pipeline: CLI → Engine → Metrics → Visualizer.

    Validates: Requirements 8.1, 8.2, 8.3
    """

    def test_backtest_run_full_pipeline(
        self, runner: CliRunner, temp_backtest_env: dict
    ):
        """Full pipeline execution with sma_crossover strategy succeeds
        and produces metrics summary and report."""
        config_path = temp_backtest_env["config_path"]
        reports_dir = temp_backtest_env["reports_dir"]

        result = runner.invoke(
            cli,
            ["run", "--strategy", "sma_crossover", "--config", str(config_path)],
        )

        # Assert exit code 0
        assert result.exit_code == 0, (
            f"CLI exited with code {result.exit_code}.\n"
            f"Output: {result.output}\n"
            f"Exception: {result.exception}"
        )

        # Assert output contains metrics summary keywords
        assert "Total PnL" in result.output
        assert "Win Rate" in result.output
        assert "Sharpe Ratio" in result.output
        assert "Total Trades" in result.output
        assert "Profit Factor" in result.output
        assert "Max Drawdown" in result.output

        # Assert output mentions report was generated
        assert "Report generated" in result.output

        # Assert report file was actually created
        report_files = list(reports_dir.glob("*.html"))
        assert len(report_files) >= 1, "Expected at least one HTML report file"


class TestMissingDataScenario:
    """Test CLI behavior when required data is not available.

    Validates: Requirement 8.4
    """

    def test_missing_data_shows_helpful_message(
        self, runner: CliRunner, tmp_path: Path
    ):
        """When data is missing, CLI exits with error and shows fetch instructions."""
        # Create config pointing to empty data directory
        data_dir = tmp_path / "empty_data"
        data_dir.mkdir(parents=True, exist_ok=True)

        config_path = tmp_path / "config.yaml"
        config_content = f"""backtest:
  initial_capital: 1000000
  symbol: BTC_JPY
  interval: 5min
  start_date: "2024-01-01"
  end_date: "2024-06-30"
  fee_rate: 0.0005
  spread: 100

data:
  base_dir: "{data_dir}"

report:
  output_dir: "{tmp_path / 'reports'}"
"""
        config_path.write_text(config_content, encoding="utf-8")

        result = runner.invoke(
            cli,
            ["run", "--strategy", "sma_crossover", "--config", str(config_path)],
        )

        # Assert exit code != 0
        assert result.exit_code != 0, (
            f"Expected non-zero exit code for missing data, got {result.exit_code}"
        )

        # Assert error output contains helpful message about fetching data
        full_output = result.output
        assert "fetch" in full_output.lower() or "backtest fetch" in full_output


class TestInvalidStrategyHandling:
    """Test CLI behavior with invalid strategy name.

    Validates: Requirement 8.1
    """

    def test_invalid_strategy_rejected(self, runner: CliRunner):
        """Click rejects invalid strategy name via Choice type."""
        result = runner.invoke(
            cli,
            ["run", "--strategy", "invalid_strategy"],
        )

        # Assert click rejects invalid strategy (exit code != 0)
        assert result.exit_code != 0, (
            f"Expected non-zero exit code for invalid strategy, got {result.exit_code}"
        )

        # Click's Choice type typically shows available choices in error output
        assert "invalid_strategy" in result.output or "Invalid value" in result.output


class TestInvalidConfigHandling:
    """Test CLI behavior with invalid configuration.

    Validates: Requirement 8.1
    """

    def test_invalid_config_negative_capital(
        self, runner: CliRunner, tmp_path: Path
    ):
        """Config with negative initial_capital produces validation error."""
        config_path = tmp_path / "bad_config.yaml"
        config_content = """backtest:
  initial_capital: -1000
  symbol: BTC_JPY
  interval: 5min
  start_date: "2024-01-01"
  end_date: "2024-06-30"
  fee_rate: 0.0005
  spread: 100

data:
  base_dir: "./data"

report:
  output_dir: "./reports"
"""
        config_path.write_text(config_content, encoding="utf-8")

        result = runner.invoke(
            cli,
            ["run", "--strategy", "sma_crossover", "--config", str(config_path)],
        )

        # Assert exit code != 0
        assert result.exit_code != 0, (
            f"Expected non-zero exit code for invalid config, got {result.exit_code}"
        )

    def test_invalid_config_end_before_start(
        self, runner: CliRunner, tmp_path: Path
    ):
        """Config where end_date is before start_date produces validation error."""
        config_path = tmp_path / "bad_dates_config.yaml"
        config_content = """backtest:
  initial_capital: 1000000
  symbol: BTC_JPY
  interval: 5min
  start_date: "2024-06-30"
  end_date: "2024-01-01"
  fee_rate: 0.0005
  spread: 100

data:
  base_dir: "./data"

report:
  output_dir: "./reports"
"""
        config_path.write_text(config_content, encoding="utf-8")

        result = runner.invoke(
            cli,
            ["run", "--strategy", "sma_crossover", "--config", str(config_path)],
        )

        # Assert exit code != 0
        assert result.exit_code != 0, (
            f"Expected non-zero exit code for invalid dates, got {result.exit_code}"
        )

    def test_nonexistent_config_file(self, runner: CliRunner, tmp_path: Path):
        """Pointing to a non-existent config file produces error."""
        nonexistent_path = tmp_path / "does_not_exist.yaml"

        result = runner.invoke(
            cli,
            ["run", "--strategy", "sma_crossover", "--config", str(nonexistent_path)],
        )

        # Assert exit code != 0
        assert result.exit_code != 0, (
            f"Expected non-zero exit code for missing config, got {result.exit_code}"
        )
