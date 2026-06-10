# Implementation Plan: Crypto Backtest Engine (Phase 1)

## Overview

GMOコインAPIを活用した暗号資産バックテスト基盤のPhase 1実装。Pythonベースのローカル環境CLIバックテストエンジンを、データ取得→永続化→戦略→エンジン→指標→可視化→CLI統合の順で段階的に構築する。

## Tasks

- [ ] 1. Set up project structure and core interfaces
  - [ ] 1.1 Create project directory structure and dependency configuration
    - Create `src/` package with `__init__.py` for each module (`data_fetcher`, `data_store`, `strategy`, `engine`, `metrics`, `visualizer`, `config`)
    - Create `tests/` directory with `unit/`, `property/`, `integration/` subdirectories and `conftest.py`
    - Create `pyproject.toml` with dependencies: pandas, numpy, httpx, plotly, click, pyyaml, pyarrow, pytest, hypothesis, pytest-asyncio, pytest-cov
    - Create `config/` directory with `common.yaml` and `config/strategies/` subdirectory
    - _Requirements: 9.1, 9.2_

  - [ ] 1.2 Define core data models, enums, and custom exception hierarchy
    - Implement `Symbol` enum (BTC_JPY, ETH_JPY), `Interval` enum (5min, 15min), `SignalType` enum (BUY, SELL, HOLD)
    - Implement dataclasses: `Signal`, `Trade`, `BacktestConfig`, `BacktestResult`, `MetricsResult`, `FetchConfig`, `StoreConfig`, `CommonConfig`, `ParameterDef`
    - Implement custom exception hierarchy: `BacktestError`, `DataFetchError`, `RateLimitError`, `DataStoreError`, `CorruptedDataError`, `ConfigError`, `ValidationError`, `InsufficientDataError`
    - _Requirements: 3.2, 3.3, 3.4, 3.6, 5.7_

  - [ ] 1.3 Define Strategy base class (abstract interface)
    - Implement `BaseStrategy` ABC with abstract methods: `name()`, `parameters()`, `generate_signal(data)`
    - Implement concrete methods: `initialize(params)`, `to_dict()`, `from_dict(data)`
    - Add comprehensive docstrings explaining interface contract, input/output types, and usage examples
    - _Requirements: 4.1, 4.2, 4.6, 9.3, 9.4, 9.5_

- [ ] 2. Implement Data Layer (Fetcher and Store)
  - [ ] 2.1 Implement Data Store with Parquet persistence
    - Implement `DataStore` class with `save()`, `load()`, `get_available_range()`, `validate()` methods
    - Implement Parquet file storage with directory structure `data/{symbol}/{interval}/data.parquet`
    - Implement duplicate timestamp elimination on merge
    - Implement date range filtering on load
    - Implement file corruption detection with error reporting
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6_

  - [ ]* 2.2 Write property tests for Data Store round trip
    - **Property 1: Data Store Round Trip**
    - **Validates: Requirements 2.1**

  - [ ]* 2.3 Write property tests for Data Store deduplication
    - **Property 2: Data Deduplication on Merge**
    - **Validates: Requirements 2.3**

  - [ ]* 2.4 Write property tests for Data Store date range filtering
    - **Property 3: Date Range Filtering**
    - **Validates: Requirements 2.5**

  - [ ] 2.5 Implement Data Fetcher with GMO Coin API integration
    - Implement `DataFetcher` class with `fetch()`, `_fetch_single_day()`, `_handle_rate_limit()` methods
    - Implement async HTTP calls using httpx to GMO Coin `/v1/klines` endpoint
    - Implement exponential backoff retry logic for rate limiting (HTTP 429)
    - Implement error logging and configurable retry count for API errors
    - Implement date range iteration for fetching multi-day data
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6_

  - [ ]* 2.6 Write unit tests for Data Fetcher
    - Test API response parsing with mock responses
    - Test rate limit retry behavior
    - Test error handling and logging
    - _Requirements: 1.4, 1.5_

- [ ] 3. Checkpoint - Ensure data layer tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 4. Implement Strategy Layer
  - [ ] 4.1 Implement SMA Crossover strategy
    - Implement `SmaCrossoverStrategy` class extending `BaseStrategy`
    - Implement golden cross (BUY) and dead cross (SELL) detection using short/long period SMAs
    - Implement `parameters()` method declaring short_period and long_period
    - Add docstring with parameter explanation, logic overview, and usage example
    - _Requirements: 4.3, 4.6, 9.5_

  - [ ] 4.2 Implement Bollinger Bands strategy
    - Implement `BollingerBandsStrategy` class extending `BaseStrategy`
    - Implement lower band touch (BUY) and upper band touch (SELL) signal generation
    - Implement `parameters()` method declaring period and num_std
    - Add docstring with parameter explanation, logic overview, and usage example
    - _Requirements: 4.4, 4.6, 9.5_

  - [ ] 4.3 Implement RSI Mean Reversion strategy
    - Implement `RsiMeanReversionStrategy` class extending `BaseStrategy`
    - Implement oversold (BUY) and overbought (SELL) signal generation
    - Implement `parameters()` method declaring period, oversold, overbought thresholds
    - Add docstring with parameter explanation, logic overview, and usage example
    - _Requirements: 4.5, 4.6, 9.5_

  - [ ]* 4.4 Write property test for Strategy Signal Validity
    - **Property 8: Strategy Signal Validity**
    - **Validates: Requirements 4.2**

  - [ ]* 4.5 Write property test for SMA Crossover Signal Consistency
    - **Property 9: SMA Crossover Signal Consistency**
    - **Validates: Requirements 4.3**

  - [ ]* 4.6 Write property test for Bollinger Bands Signal Consistency
    - **Property 10: Bollinger Bands Signal Consistency**
    - **Validates: Requirements 4.4**

  - [ ]* 4.7 Write property test for RSI Signal Consistency
    - **Property 11: RSI Signal Consistency**
    - **Validates: Requirements 4.5**

  - [ ]* 4.8 Write property test for Strategy Serialization Round Trip
    - **Property 12: Strategy Serialization Round Trip**
    - **Validates: Requirements 4.7**

- [ ] 5. Implement Backtest Engine
  - [ ] 5.1 Implement Backtest Engine core execution loop
    - Implement `BacktestEngine` class with `run()` method
    - Implement chronological time-series processing with look-ahead bias prevention (pass only data[:t] to strategy)
    - Implement `_execute_trade()` with fee and spread cost calculation
    - Implement `_manage_position()` for position state management
    - Implement equity curve tracking as a pandas Series
    - Support 5min and 15min interval data
    - Design internal data structure for future multi-timeframe extension
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9_

  - [ ]* 5.2 Write property test for Chronological Trade Execution
    - **Property 4: Chronological Trade Execution**
    - **Validates: Requirements 3.1**

  - [ ]* 5.3 Write property test for Trade Cost Calculation Invariant
    - **Property 5: Trade Cost Calculation Invariant**
    - **Validates: Requirements 3.2, 3.3**

  - [ ]* 5.4 Write property test for No Look-Ahead Bias
    - **Property 6: No Look-Ahead Bias**
    - **Validates: Requirements 3.5**

  - [ ]* 5.5 Write property test for Complete Trade Records
    - **Property 7: Complete Trade Records**
    - **Validates: Requirements 3.6**

- [ ] 6. Checkpoint - Ensure engine and strategy tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 7. Implement Metrics Calculator
  - [ ] 7.1 Implement Metrics Calculator
    - Implement `MetricsCalculator` class with `calculate()`, `sharpe_ratio()`, `max_drawdown()`, `profit_factor()` methods
    - Implement win rate calculation (winning trades / total trades)
    - Implement average profit and average loss calculation
    - Implement annualized return calculation
    - Handle zero-trade edge case: return `no_trades=True` with safe defaults, no division by zero
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7_

  - [ ]* 7.2 Write property test for Metrics Calculation Correctness
    - **Property 13: Metrics Calculation Correctness**
    - **Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.5, 5.6**

  - [ ]* 7.3 Write unit tests for Metrics Calculator edge cases
    - Test zero-trade scenario (no division by zero)
    - Test single-trade scenario
    - Test all-winning and all-losing trade scenarios
    - _Requirements: 5.7_

- [ ] 8. Implement Config Manager
  - [ ] 8.1 Implement Config Manager with YAML support
    - Implement `ConfigManager` class with `load_common()`, `load_strategy()`, `validate()`, `save()` methods
    - Implement YAML serialization/deserialization with `from_yaml()`, `to_yaml()` static methods
    - Implement validation logic: reject negative initial_capital, end_date before start_date, negative fee_rate, invalid symbol/interval
    - Implement specific error messages for each validation failure
    - Create default `config/common.yaml` and `config/strategies/sma_crossover.yaml` template files
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5_

  - [ ]* 8.2 Write property test for Config Validation Rejects Invalid Values
    - **Property 16: Config Validation Rejects Invalid Values**
    - **Validates: Requirements 7.4**

  - [ ]* 8.3 Write property test for Config Serialization Round Trip
    - **Property 17: Config Serialization Round Trip**
    - **Validates: Requirements 7.6**

- [ ] 9. Implement Visualizer (HTML Report)
  - [ ] 9.1 Implement HTML Report Visualizer
    - Implement `Visualizer` class with `generate_report()` and `compare_strategies()` methods
    - Implement `_plot_equity_curve()` using plotly for cumulative PnL chart
    - Implement `_plot_trades_on_chart()` plotting entry/exit points on price chart
    - Implement `_plot_drawdown()` for drawdown timeline graph
    - Implement `_render_metrics_table()` for metrics summary table
    - Generate standalone HTML with all JS/CSS embedded (no external dependencies)
    - Use filename convention: `{strategy}_{symbol}_{interval}_{start}_{end}_{timestamp}.html`
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6_

  - [ ]* 9.2 Write property test for HTML Report Completeness
    - **Property 14: HTML Report Completeness and Self-Containedness**
    - **Validates: Requirements 6.1, 6.6**

  - [ ]* 9.3 Write property test for Report Filename Convention
    - **Property 15: Report Filename Convention**
    - **Validates: Requirements 6.4**

- [ ] 10. Checkpoint - Ensure all module tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 11. Implement CLI and Integration
  - [ ] 11.1 Implement CLI interface with click
    - Implement `backtest run` command accepting `--strategy` and `--config` arguments
    - Implement `backtest fetch` command for data retrieval (symbol, interval, date range)
    - Wire CLI to engine pipeline: data load → simulation → metrics → report generation
    - Display metrics summary to stdout on completion
    - Show helpful message when required data is missing
    - _Requirements: 8.1, 8.2, 8.3, 8.4_

  - [ ]* 11.2 Write integration tests for CLI pipeline
    - Test full pipeline execution: CLI → Engine → Metrics → Visualizer
    - Test missing data scenario with helpful error message
    - Test invalid strategy/config argument handling
    - _Requirements: 8.1, 8.2, 8.3, 8.4_

- [ ] 12. Create Hypothesis custom generators and test utilities
  - [ ] 12.1 Implement Hypothesis custom generators
    - Create `tests/generators.py` with OHLCV DataFrame generator (`ohlcv_dataframes`)
    - Create strategy parameter generators (`sma_params`, `bollinger_params`, `rsi_params`)
    - Create trade list generator (`trade_lists`)
    - Create valid and invalid config generators (`valid_configs`, `invalid_configs`)
    - Ensure generators respect data constraints (high >= low, sorted timestamps, valid ranges)
    - _Requirements: 4.7, 7.6_

- [ ] 13. Create project documentation
  - [ ] 13.1 Create README and strategy development guide
    - Create `README.md` with setup instructions, execution examples, project structure overview
    - Document strategy interface specification (inputs, outputs, required methods)
    - Create strategy addition guide with step-by-step instructions
    - Create example strategy configuration files
    - _Requirements: 9.1, 9.3, 9.4_

- [ ] 14. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Property tests validate universal correctness properties from the design document
- Unit tests validate specific examples and edge cases
- The Hypothesis custom generators (task 12.1) should ideally be created early if property tests are executed, but are listed separately for clarity
- All code uses Python 3.11+ with type hints throughout

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1"] },
    { "id": 1, "tasks": ["1.2", "1.3", "12.1"] },
    { "id": 2, "tasks": ["2.1", "2.5"] },
    { "id": 3, "tasks": ["2.2", "2.3", "2.4", "2.6"] },
    { "id": 4, "tasks": ["4.1", "4.2", "4.3", "8.1"] },
    { "id": 5, "tasks": ["4.4", "4.5", "4.6", "4.7", "4.8", "5.1", "8.2", "8.3"] },
    { "id": 6, "tasks": ["5.2", "5.3", "5.4", "5.5", "7.1"] },
    { "id": 7, "tasks": ["7.2", "7.3", "9.1"] },
    { "id": 8, "tasks": ["9.2", "9.3"] },
    { "id": 9, "tasks": ["11.1"] },
    { "id": 10, "tasks": ["11.2", "13.1"] }
  ]
}
```
