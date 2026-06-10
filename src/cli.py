"""CLI Interface - コマンドラインからバックテストを実行する.

clickベースのCLIインターフェース。戦略名と設定ファイルを指定して
バックテストを実行し、評価指標のサマリーを表示してHTMLレポートを生成する。

Usage:
    backtest run --strategy sma_crossover
    backtest run --strategy bollinger_bands --config config/common.yaml
    backtest fetch --symbol BTC_JPY --interval 5min --start 2024-01-01 --end 2024-06-30
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

import click

from src.config.manager import ConfigManager
from src.data_fetcher.fetcher import DataFetcher
from src.data_store.store import DataStore
from src.engine.engine import BacktestEngine
from src.exceptions import DataStoreError
from src.models import (
    BacktestConfig,
    FetchConfig,
    Interval,
    StoreConfig,
    Symbol,
)
from src.strategy.base import BaseStrategy
from src.strategy.bollinger_bands import BollingerBandsStrategy
from src.strategy.rsi_mean_reversion import RsiMeanReversionStrategy
from src.strategy.sma_crossover import SmaCrossoverStrategy
from src.visualizer.visualizer import Visualizer

# Strategy name → class mapping
STRATEGY_MAP: dict[str, type[BaseStrategy]] = {
    "sma_crossover": SmaCrossoverStrategy,
    "bollinger_bands": BollingerBandsStrategy,
    "rsi_mean_reversion": RsiMeanReversionStrategy,
}


@click.group()
def cli() -> None:
    """暗号資産バックテストエンジン CLI"""
    pass


@cli.command("run")
@click.option(
    "--strategy",
    required=True,
    type=click.Choice(list(STRATEGY_MAP.keys())),
    help="Strategy name to backtest",
)
@click.option(
    "--config",
    "config_path",
    default="config/common.yaml",
    type=click.Path(exists=False),
    help="Path to common config YAML",
)
@click.option(
    "--strategy-config",
    "strategy_config_path",
    default=None,
    type=click.Path(exists=True),
    help="Path to strategy-specific config YAML",
)
def run_backtest(
    strategy: str,
    config_path: str,
    strategy_config_path: str | None,
) -> None:
    """Run a backtest with the specified strategy and configuration."""
    # Load common config
    config_manager = ConfigManager()
    common_config = config_manager.load_common(Path(config_path))

    # Resolve strategy class
    strategy_cls = STRATEGY_MAP[strategy]

    # Load strategy parameters
    if strategy_config_path:
        strategy_params = config_manager.load_strategy(
            Path(strategy_config_path), strategy_cls
        )
    else:
        # Use default parameters from strategy class
        strategy_params = {
            p.name: p.default for p in strategy_cls.parameters()
        }

    # Instantiate strategy
    strategy_instance = strategy_cls(**strategy_params)

    # Load data from DataStore
    raw_config = ConfigManager.from_yaml(Path(config_path))
    data_section = raw_config.get("data", {})
    base_dir = Path(data_section.get("base_dir", "./data"))
    store = DataStore(config=StoreConfig(base_dir=base_dir))

    try:
        ohlcv_data = store.load(
            symbol=common_config.symbol,
            interval=common_config.interval,
            start=common_config.start_date,
            end=common_config.end_date,
        )
    except DataStoreError as e:
        click.echo(f"\nError: {e}", err=True)
        click.echo(
            f"\nPlease fetch data first:\n"
            f"  backtest fetch --symbol {common_config.symbol.value} "
            f"--interval {common_config.interval.value} "
            f"--start {common_config.start_date.strftime('%Y-%m-%d')} "
            f"--end {common_config.end_date.strftime('%Y-%m-%d')}",
            err=True,
        )
        raise SystemExit(1)

    # Build BacktestConfig
    backtest_config = BacktestConfig(
        initial_capital=common_config.initial_capital,
        symbol=common_config.symbol,
        interval=common_config.interval,
        start_date=common_config.start_date,
        end_date=common_config.end_date,
        fee_rate=common_config.fee_rate,
        spread=common_config.spread,
    )

    # Run backtest
    engine = BacktestEngine()
    result = engine.run(strategy_instance, ohlcv_data, backtest_config)

    # Display metrics summary
    metrics = result.metrics
    click.echo("\n=== Backtest Results ===")
    click.echo(f"Strategy:       {result.strategy_name}")
    click.echo(f"Symbol:         {backtest_config.symbol.value}")
    click.echo(f"Interval:       {backtest_config.interval.value}")
    click.echo(f"Period:         {backtest_config.start_date.strftime('%Y-%m-%d')} to "
               f"{backtest_config.end_date.strftime('%Y-%m-%d')}")
    click.echo(f"Initial Capital: ¥{backtest_config.initial_capital:,.0f}")
    click.echo("")
    click.echo(f"Total PnL:      ¥{metrics.total_pnl:,.0f}")
    click.echo(f"Total Trades:   {metrics.total_trades}")
    click.echo(f"Win Rate:       {metrics.win_rate * 100:.1f}%")
    click.echo(f"Profit Factor:  {metrics.profit_factor:.2f}")
    click.echo(f"Sharpe Ratio:   {metrics.sharpe_ratio:.3f}")
    click.echo(f"Max Drawdown:   {metrics.max_drawdown * 100:.2f}%")
    click.echo(f"Annual Return:  {metrics.annual_return * 100:.2f}%")
    click.echo(f"Avg Profit:     ¥{metrics.avg_profit:,.0f}")
    click.echo(f"Avg Loss:       ¥{metrics.avg_loss:,.0f}")

    # Generate HTML report
    report_section = raw_config.get("report", {})
    output_dir = Path(report_section.get("output_dir", "./reports"))

    visualizer = Visualizer()
    report_path = visualizer.generate_report(result, ohlcv_data, output_dir)

    click.echo(f"\nReport generated: {report_path}")


@cli.command("fetch")
@click.option(
    "--symbol",
    required=True,
    type=click.Choice([s.value for s in Symbol]),
    help="Trading pair (BTC_JPY or ETH_JPY)",
)
@click.option(
    "--interval",
    required=True,
    type=click.Choice([i.value for i in Interval]),
    help="Candlestick interval (5min or 15min)",
)
@click.option(
    "--start",
    required=True,
    type=str,
    help="Start date (YYYY-MM-DD)",
)
@click.option(
    "--end",
    required=True,
    type=str,
    help="End date (YYYY-MM-DD)",
)
def fetch_data(symbol: str, interval: str, start: str, end: str) -> None:
    """Fetch OHLCV data from GMO Coin API and save to local store."""
    # Parse arguments
    symbol_enum = Symbol(symbol)
    interval_enum = Interval(interval)
    start_date = datetime.strptime(start, "%Y-%m-%d")
    end_date = datetime.strptime(end, "%Y-%m-%d")

    # Create fetch config
    fetch_config = FetchConfig(
        symbol=symbol_enum,
        interval=interval_enum,
        start_date=start_date,
        end_date=end_date,
    )

    click.echo(
        f"Fetching {symbol} {interval} data from {start} to {end}..."
    )

    # Run async fetch
    fetcher = DataFetcher()
    df = asyncio.run(fetcher.fetch(fetch_config))

    if df.empty:
        click.echo("No data returned from API.")
        return

    # Save to DataStore
    store = DataStore()
    store.save(df, symbol_enum, interval_enum)

    click.echo(f"Successfully fetched and saved {len(df)} rows.")


if __name__ == "__main__":
    cli()
