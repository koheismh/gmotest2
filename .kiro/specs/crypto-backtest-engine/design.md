# Design Document

## Overview

本設計書は、GMOコインAPIを活用した暗号資産バックテスト基盤（Phase 1）の技術設計を定義する。システムはPythonで実装し、ローカル環境で動作するCLIベースのバックテストエンジンを構築する。

### 設計目標

- **AI連携容易性**: 明確なインターフェース定義と型ヒントにより、AIツールが新戦略を生成しやすい構造
- **拡張性**: Phase 2（ペーパートレード）、Phase 3（本番運用）への段階的移行を見据えた設計
- **再現性**: 同一設定・データで常に同一結果を生成するバックテスト
- **先読みバイアス防止**: 各時点で利用可能なデータのみを参照する厳密な時系列処理

### 技術スタック

| カテゴリ | 技術 | 理由 |
|---------|------|------|
| 言語 | Python 3.11+ | データ分析エコシステムの充実、型ヒント対応 |
| データ操作 | pandas, numpy | 時系列データ処理のデファクトスタンダード |
| HTTP | httpx | 非同期対応、リトライ機能、型安全性 |
| 可視化 | plotly | インタラクティブHTMLチャート生成 |
| CLI | click | 宣言的コマンド定義、型変換サポート |
| 設定 | YAML (PyYAML) | 人間可読、階層構造対応 |
| テスト | pytest, hypothesis | プロパティベーステスト対応 |
| データ保存 | Parquet (pyarrow) | 列指向圧縮、pandas直接読込対応 |

## Architecture

### システム構成図

```mermaid
graph TB
    CLI[CLI Interface<br/>click] --> Engine[Backtest Engine]
    CLI --> Fetcher[Data Fetcher]
    
    Fetcher --> API[GMO Coin API<br/>Public /v1/klines]
    Fetcher --> Store[Data Store<br/>Parquet files]
    
    Engine --> Store
    Engine --> Strategy[Strategy<br/>Abstract Interface]
    Engine --> Metrics[Metrics Calculator]
    Engine --> Visualizer[Visualizer<br/>HTML Report]
    
    Strategy --> SMA[SMA Crossover]
    Strategy --> BB[Bollinger Bands]
    Strategy --> RSI[RSI Mean Reversion]
    
    Config[Config Manager<br/>YAML] --> Engine
    Config --> Fetcher
    Config --> Strategy
```

### レイヤー構成

```
┌─────────────────────────────────────────┐
│         Presentation Layer (CLI)         │
├─────────────────────────────────────────┤
│         Application Layer (Engine)       │
├─────────────┬───────────┬───────────────┤
│ Data Layer  │ Strategy  │ Output Layer  │
│ (Fetcher,   │ Layer     │ (Metrics,     │
│  Store)     │           │  Visualizer)  │
└─────────────┴───────────┴───────────────┘
```

### データフロー

```mermaid
sequenceDiagram
    participant User
    participant CLI
    participant Engine
    participant Store
    participant Strategy
    participant Metrics
    participant Visualizer

    User->>CLI: backtest run --strategy sma --config config.yaml
    CLI->>Engine: execute(strategy, config)
    Engine->>Store: load_data(symbol, interval, period)
    Store-->>Engine: DataFrame[OHLCV]
    
    loop 各時点t
        Engine->>Strategy: generate_signal(data[:t])
        Strategy-->>Engine: Signal(BUY/SELL/HOLD)
        Engine->>Engine: execute_trade(signal)
    end
    
    Engine->>Metrics: calculate(trades, equity_curve)
    Metrics-->>Engine: MetricsResult
    Engine->>Visualizer: generate_report(trades, metrics, data)
    Visualizer-->>Engine: report_path
    Engine-->>CLI: BacktestResult
    CLI-->>User: Summary + Report path
```

## Components and Interfaces

### 1. Data Fetcher (`data_fetcher.py`)

```python
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

class Symbol(Enum):
    BTC_JPY = "BTC_JPY"
    ETH_JPY = "ETH_JPY"

class Interval(Enum):
    MIN_5 = "5min"
    MIN_15 = "15min"

@dataclass
class FetchConfig:
    symbol: Symbol
    interval: Interval
    start_date: datetime
    end_date: datetime
    max_retries: int = 3
    rate_limit_wait: float = 1.0  # seconds

class DataFetcher:
    """GMOコインAPIからOHLCVデータを取得する"""
    
    BASE_URL = "https://api.coin.z.com/public/v1/klines"
    
    async def fetch(self, config: FetchConfig) -> pd.DataFrame:
        """指定条件のOHLCVデータを取得"""
        ...
    
    async def _fetch_single_day(self, symbol: Symbol, interval: Interval, date: str) -> list[dict]:
        """1日分のデータを取得（内部メソッド）"""
        ...
    
    async def _handle_rate_limit(self, response: httpx.Response) -> None:
        """レート制限対応"""
        ...
```

### 2. Data Store (`data_store.py`)

```python
@dataclass
class StoreConfig:
    base_dir: Path = Path("data")

class DataStore:
    """OHLCVデータのParquetベース永続化"""
    
    def save(self, df: pd.DataFrame, symbol: Symbol, interval: Interval) -> Path:
        """データを保存（重複排除付き）"""
        ...
    
    def load(self, symbol: Symbol, interval: Interval, 
             start: datetime | None = None, end: datetime | None = None) -> pd.DataFrame:
        """指定期間のデータを読み込み"""
        ...
    
    def get_available_range(self, symbol: Symbol, interval: Interval) -> tuple[datetime, datetime] | None:
        """保存済みデータの期間を返す"""
        ...
    
    def validate(self, symbol: Symbol, interval: Interval) -> bool:
        """データ整合性を検証"""
        ...
```

### 3. Strategy Interface (`strategy/base.py`)

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any

class SignalType(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"

@dataclass
class Signal:
    signal_type: SignalType
    timestamp: datetime
    price: float
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class ParameterDef:
    name: str
    type: type
    default: Any
    description: str

class BaseStrategy(ABC):
    """戦略の基底クラス。新しい戦略はこのクラスを継承して実装する。"""
    
    @abstractmethod
    def name(self) -> str:
        """戦略名を返す"""
        ...
    
    @classmethod
    @abstractmethod
    def parameters(cls) -> list[ParameterDef]:
        """パラメータ定義を返す"""
        ...
    
    @abstractmethod
    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """現在時点までのデータから売買シグナルを生成する
        
        Args:
            data: 現在時点までのOHLCVデータ（未来データなし）
        
        Returns:
            Signal: 売買シグナル
        """
        ...
    
    def initialize(self, params: dict[str, Any]) -> None:
        """パラメータで初期化"""
        ...
    
    def to_dict(self) -> dict:
        """シリアライズ"""
        ...
    
    @classmethod
    def from_dict(cls, data: dict) -> "BaseStrategy":
        """デシリアライズ"""
        ...
```

### 4. Strategy Implementations

#### SMA Crossover (`strategy/sma_crossover.py`)

```python
class SmaCrossoverStrategy(BaseStrategy):
    """短期・長期SMAのクロスで売買シグナルを生成"""
    
    def __init__(self, short_period: int = 5, long_period: int = 20):
        self.short_period = short_period
        self.long_period = long_period
    
    @classmethod
    def parameters(cls) -> list[ParameterDef]:
        return [
            ParameterDef("short_period", int, 5, "短期移動平均の期間"),
            ParameterDef("long_period", int, 20, "長期移動平均の期間"),
        ]
    
    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """ゴールデンクロス=BUY, デッドクロス=SELL, それ以外=HOLD"""
        ...
```

#### Bollinger Bands (`strategy/bollinger_bands.py`)

```python
class BollingerBandsStrategy(BaseStrategy):
    """ボリンジャーバンドによる平均回帰戦略"""
    
    def __init__(self, period: int = 20, num_std: float = 2.0):
        self.period = period
        self.num_std = num_std
    
    @classmethod
    def parameters(cls) -> list[ParameterDef]:
        return [
            ParameterDef("period", int, 20, "移動平均の期間"),
            ParameterDef("num_std", float, 2.0, "標準偏差の倍数"),
        ]
    
    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """下バンド接触=BUY, 上バンド接触=SELL"""
        ...
```

#### RSI Mean Reversion (`strategy/rsi_mean_reversion.py`)

```python
class RsiMeanReversionStrategy(BaseStrategy):
    """RSIベースの逆張り戦略"""
    
    def __init__(self, period: int = 14, oversold: float = 30.0, overbought: float = 70.0):
        self.period = period
        self.oversold = oversold
        self.overbought = overbought
    
    @classmethod
    def parameters(cls) -> list[ParameterDef]:
        return [
            ParameterDef("period", int, 14, "RSI計算期間"),
            ParameterDef("oversold", float, 30.0, "売られすぎ閾値"),
            ParameterDef("overbought", float, 70.0, "買われすぎ閾値"),
        ]
    
    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """RSI < oversold = BUY, RSI > overbought = SELL"""
        ...
```

### 5. Backtest Engine (`engine.py`)

```python
@dataclass
class Trade:
    entry_time: datetime
    exit_time: datetime | None
    entry_price: float
    exit_price: float | None
    side: SignalType  # BUY or SELL
    pnl: float | None
    fee: float
    spread_cost: float

@dataclass
class BacktestConfig:
    initial_capital: float
    symbol: Symbol
    interval: Interval
    start_date: datetime
    end_date: datetime
    fee_rate: float  # e.g., 0.0005 for 0.05%
    spread: float    # e.g., 100.0 for 100 JPY
    
@dataclass
class BacktestResult:
    trades: list[Trade]
    equity_curve: pd.Series
    metrics: "MetricsResult"
    config: BacktestConfig
    strategy_name: str

class BacktestEngine:
    """バックテスト実行エンジン"""
    
    def run(self, strategy: BaseStrategy, data: pd.DataFrame, config: BacktestConfig) -> BacktestResult:
        """バックテストを実行する
        
        時系列順にデータを処理し、先読みバイアスを防止する。
        """
        ...
    
    def _execute_trade(self, signal: Signal, current_price: float, config: BacktestConfig) -> Trade | None:
        """取引を実行（手数料・スプレッド適用）"""
        ...
    
    def _manage_position(self, signal: Signal, current_position: Trade | None) -> None:
        """ポジション管理"""
        ...
```

### 6. Metrics Calculator (`metrics.py`)

```python
@dataclass
class MetricsResult:
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    total_trades: int
    avg_profit: float
    avg_loss: float
    annual_return: float
    total_pnl: float
    no_trades: bool = False

class MetricsCalculator:
    """バックテスト結果の評価指標を算出"""
    
    def calculate(self, trades: list[Trade], equity_curve: pd.Series, 
                  trading_days: int = 365) -> MetricsResult:
        """全指標を一括算出"""
        ...
    
    def sharpe_ratio(self, returns: pd.Series, risk_free_rate: float = 0.0) -> float:
        """シャープレシオ = (平均リターン - 無リスク金利) / リターンの標準偏差"""
        ...
    
    def max_drawdown(self, equity_curve: pd.Series) -> float:
        """最大ドローダウン = (ピーク - ボトム) / ピーク"""
        ...
    
    def profit_factor(self, trades: list[Trade]) -> float:
        """プロフィットファクター = 総利益 / 総損失"""
        ...
```

### 7. Visualizer (`visualizer.py`)

```python
class Visualizer:
    """HTMLレポート生成"""
    
    def generate_report(self, result: BacktestResult, ohlcv_data: pd.DataFrame,
                        output_dir: Path = Path("reports")) -> Path:
        """スタンドアロンHTMLレポートを生成"""
        ...
    
    def _plot_equity_curve(self, equity_curve: pd.Series) -> str:
        """損益曲線のplotly HTMLを生成"""
        ...
    
    def _plot_trades_on_chart(self, ohlcv: pd.DataFrame, trades: list[Trade]) -> str:
        """価格チャート上にエントリー/エグジットをプロット"""
        ...
    
    def _plot_drawdown(self, equity_curve: pd.Series) -> str:
        """ドローダウン推移グラフ"""
        ...
    
    def _render_metrics_table(self, metrics: MetricsResult) -> str:
        """指標一覧テーブル"""
        ...
    
    def compare_strategies(self, results: list[BacktestResult], output_dir: Path) -> Path:
        """複数戦略の比較レポートを生成"""
        ...
```

### 8. Config Manager (`config.py`)

```python
@dataclass
class CommonConfig:
    initial_capital: float
    symbol: Symbol
    interval: Interval
    start_date: datetime
    end_date: datetime
    fee_rate: float
    spread: float

class ConfigManager:
    """YAML設定ファイルの読み書き・バリデーション"""
    
    def load_common(self, path: Path) -> CommonConfig:
        """共通設定を読み込み"""
        ...
    
    def load_strategy(self, path: Path, strategy_cls: type[BaseStrategy]) -> dict[str, Any]:
        """戦略固有設定を読み込み"""
        ...
    
    def validate(self, config: dict) -> list[str]:
        """設定値のバリデーション。エラーメッセージのリストを返す"""
        ...
    
    def save(self, config: CommonConfig, path: Path) -> None:
        """設定をYAMLに書き出し"""
        ...
    
    @staticmethod
    def from_yaml(path: Path) -> dict:
        """YAML読み込み"""
        ...
    
    @staticmethod
    def to_yaml(data: dict, path: Path) -> None:
        """YAML書き出し"""
        ...
```

## Data Models

### OHLCV DataFrame スキーマ

| カラム | 型 | 説明 |
|--------|-----|------|
| timestamp | datetime64[ns, UTC] | ローソク足の開始時刻 |
| open | float64 | 始値 |
| high | float64 | 高値 |
| low | float64 | 安値 |
| close | float64 | 終値 |
| volume | float64 | 出来高 |

- インデックス: `timestamp`（ソート済み、重複なし）
- タイムゾーン: UTC（GMO Coin APIの応答に合わせて変換）

### ファイルストレージ構造

```
data/
├── BTC_JPY/
│   ├── 5min/
│   │   └── data.parquet
│   └── 15min/
│       └── data.parquet
└── ETH_JPY/
    ├── 5min/
    │   └── data.parquet
    └── 15min/
        └── data.parquet
```

### 設定ファイル構造

**共通設定 (`config/common.yaml`)**:
```yaml
backtest:
  initial_capital: 1000000  # JPY
  symbol: BTC_JPY
  interval: 5min
  start_date: "2024-01-01"
  end_date: "2024-06-30"
  fee_rate: 0.0005  # 0.05%
  spread: 100       # JPY

data:
  base_dir: "./data"
  
report:
  output_dir: "./reports"
```

**戦略設定 (`config/strategies/sma_crossover.yaml`)**:
```yaml
strategy:
  name: sma_crossover
  parameters:
    short_period: 5
    long_period: 20
```

### HTMLレポート出力

```
reports/
├── sma_crossover_BTC_JPY_5min_20240101_20240630_20240701_120000.html
└── comparison_20240701_120000.html
```



## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Data Store Round Trip

*For any* valid OHLCV DataFrame, saving it to the Data Store and then loading it back should produce a DataFrame with identical values (timestamps, OHLCV columns) within floating-point tolerance.

**Validates: Requirements 2.1**

### Property 2: Data Deduplication on Merge

*For any* two OHLCV DataFrames with overlapping timestamp ranges, saving both to the same symbol/interval store should produce a merged dataset with no duplicate timestamps, and the total unique timestamps should equal the union of both input timestamp sets.

**Validates: Requirements 2.3**

### Property 3: Date Range Filtering

*For any* stored OHLCV dataset and any valid sub-range [start, end], loading data with that range should return only rows where start <= timestamp <= end, and all such rows from the stored data should be present.

**Validates: Requirements 2.5**

### Property 4: Chronological Trade Execution

*For any* valid OHLCV data and strategy, all trades produced by the backtest engine should have entry timestamps in strictly non-decreasing order, consistent with the chronological order of the input data.

**Validates: Requirements 3.1**

### Property 5: Trade Cost Calculation Invariant

*For any* trade produced by the backtest engine, the recorded fee should equal the trade's notional value multiplied by the configured fee_rate, and the recorded spread_cost should equal the configured spread value (both within floating-point tolerance).

**Validates: Requirements 3.2, 3.3**

### Property 6: No Look-Ahead Bias

*For any* backtest execution, for each signal generated at time t, the strategy should have received only data with timestamps <= t. Specifically, the length of the data slice passed to `generate_signal` at position i should equal i+1 (only historical data up to and including the current bar).

**Validates: Requirements 3.5**

### Property 7: Complete Trade Records

*For any* completed trade in the backtest result, all fields (entry_time, exit_time, entry_price, exit_price, pnl, fee, spread_cost) should be non-null, and the PnL should be consistent with the formula: pnl = (exit_price - entry_price) * direction - fee - spread_cost, where direction is +1 for long and -1 for short.

**Validates: Requirements 3.6**

### Property 8: Strategy Signal Validity

*For any* valid OHLCV DataFrame with sufficient data points, calling `generate_signal` on any strategy implementation should return a Signal with signal_type in {BUY, SELL, HOLD} and never raise an exception.

**Validates: Requirements 4.2**

### Property 9: SMA Crossover Signal Consistency

*For any* OHLCV data where the short-period SMA crosses above the long-period SMA (golden cross), the SMA Crossover strategy should generate a BUY signal; where it crosses below (dead cross), it should generate a SELL signal.

**Validates: Requirements 4.3**

### Property 10: Bollinger Bands Signal Consistency

*For any* OHLCV data where the close price touches or falls below the lower Bollinger Band, the strategy should generate a BUY signal; where it touches or exceeds the upper band, it should generate a SELL signal.

**Validates: Requirements 4.4**

### Property 11: RSI Signal Consistency

*For any* OHLCV data where the calculated RSI falls below the oversold threshold, the RSI strategy should generate a BUY signal; where it exceeds the overbought threshold, it should generate a SELL signal.

**Validates: Requirements 4.5**

### Property 12: Strategy Serialization Round Trip

*For any* strategy instance with valid parameters, serializing via `to_dict()` and then deserializing via `from_dict()` should produce a strategy that generates identical signals for the same input data.

**Validates: Requirements 4.7**

### Property 13: Metrics Calculation Correctness

*For any* non-empty list of trades with known PnL values and equity curve, the MetricsCalculator should produce results where: sharpe_ratio = (mean_return - rf) / std_return * sqrt(annualization), max_drawdown = max((peak - value) / peak), win_rate = winning_trades / total_trades, profit_factor = sum(profits) / abs(sum(losses)), and annual_return = (final_equity / initial_equity)^(365/days) - 1, all within floating-point tolerance.

**Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.5, 5.6**

### Property 14: HTML Report Completeness and Self-Containedness

*For any* valid BacktestResult, the generated HTML report should contain sections for equity curve, trade history, drawdown chart, and metrics table, and should contain no external resource links (all JavaScript and CSS must be inline/embedded).

**Validates: Requirements 6.1, 6.6**

### Property 15: Report Filename Convention

*For any* strategy name and backtest execution timestamp, the generated report filename should match the pattern `{strategy}_{symbol}_{interval}_{start}_{end}_{timestamp}.html` with all components present.

**Validates: Requirements 6.4**

### Property 16: Config Validation Rejects Invalid Values

*For any* configuration with at least one invalid value (negative initial_capital, end_date before start_date, negative fee_rate, etc.), the ConfigManager's validate method should return a non-empty list of error messages.

**Validates: Requirements 7.4**

### Property 17: Config Serialization Round Trip

*For any* valid CommonConfig object, saving it to YAML and then loading it back should produce an equivalent configuration object with all fields matching the original.

**Validates: Requirements 7.6**

## Error Handling

### エラーハンドリング戦略

| レイヤー | エラー種別 | 対処方法 |
|---------|-----------|---------|
| Data Fetcher | APIレート制限 (429) | 指数バックオフでリトライ（最大3回） |
| Data Fetcher | APIエラー (4xx/5xx) | ログ記録 + 設定回数リトライ後に例外 |
| Data Fetcher | ネットワークタイムアウト | 設定回数リトライ後に例外 |
| Data Store | ファイル破損 | エラー報告 + 再取得促進メッセージ |
| Data Store | ディスク容量不足 | 明確なエラーメッセージで停止 |
| Engine | データ不足 | 必要最小期間チェック、不足時にメッセージ表示 |
| Engine | 取引不成立 | 正常完了（no_trades=True） |
| Config | バリデーション失敗 | 具体的エラーメッセージ一覧を表示して停止 |
| Config | ファイル未存在 | パス表示付きエラーメッセージ |
| Strategy | 計算不能（データ不足） | HOLD シグナルを返却 |
| Metrics | ゼロ除算 | no_trades フラグを設定、デフォルト値を返却 |
| Visualizer | レポート生成失敗 | ログ記録、メトリクスのみ stdout に出力 |

### カスタム例外階層

```python
class BacktestError(Exception):
    """バックテストシステムの基底例外"""
    pass

class DataFetchError(BacktestError):
    """データ取得に関するエラー"""
    pass

class RateLimitError(DataFetchError):
    """APIレート制限エラー"""
    pass

class DataStoreError(BacktestError):
    """データ永続化に関するエラー"""
    pass

class CorruptedDataError(DataStoreError):
    """データ破損エラー"""
    pass

class ConfigError(BacktestError):
    """設定に関するエラー"""
    pass

class ValidationError(ConfigError):
    """バリデーションエラー"""
    errors: list[str]

class InsufficientDataError(BacktestError):
    """データ不足エラー"""
    pass
```

### ロギング設計

```python
import logging

# モジュールごとのロガー
logger = logging.getLogger("backtest")

# ログレベル設計
# DEBUG: 各時点のシグナル、個別取引詳細
# INFO: バックテスト開始/完了、データ取得進捗
# WARNING: リトライ発生、データギャップ検出
# ERROR: API障害、ファイル破損
```

## Testing Strategy

### テストフレームワーク

- **pytest**: テストランナー、フィクスチャ管理
- **hypothesis**: プロパティベーステスト（ランダム入力生成）
- **pytest-asyncio**: 非同期テスト対応
- **pytest-cov**: カバレッジ計測

### テスト構成

```
tests/
├── conftest.py              # 共有フィクスチャ
├── generators.py            # Hypothesis カスタムジェネレータ
├── unit/
│   ├── test_data_store.py
│   ├── test_engine.py
│   ├── test_metrics.py
│   ├── test_strategies.py
│   ├── test_config.py
│   └── test_visualizer.py
├── property/
│   ├── test_data_store_props.py
│   ├── test_engine_props.py
│   ├── test_metrics_props.py
│   ├── test_strategies_props.py
│   ├── test_config_props.py
│   └── test_visualizer_props.py
└── integration/
    ├── test_cli.py
    └── test_data_fetch.py
```

### プロパティベーステスト設定

- **ライブラリ**: Hypothesis (Python)
- **最小イテレーション数**: 100回/プロパティ
- **タグ形式**: `# Feature: crypto-backtest-engine, Property {number}: {title}`
- 各プロパティテストは設計書の対応するプロパティを1対1で実装する

### カスタムジェネレータ

```python
from hypothesis import strategies as st
from hypothesis.extra.pandas import columns, data_frames, column

# OHLCV DataFrame ジェネレータ
def ohlcv_dataframes(min_rows=10, max_rows=500):
    """有効なOHLCV DataFrameを生成"""
    return data_frames(
        columns=[
            column("open", dtype=float, elements=st.floats(min_value=100, max_value=20000000)),
            column("high", dtype=float, elements=st.floats(min_value=100, max_value=20000000)),
            column("low", dtype=float, elements=st.floats(min_value=100, max_value=20000000)),
            column("close", dtype=float, elements=st.floats(min_value=100, max_value=20000000)),
            column("volume", dtype=float, elements=st.floats(min_value=0, max_value=1000)),
        ],
        index=...,  # sorted datetime index
    ).filter(lambda df: (df["high"] >= df["low"]).all())

# 戦略パラメータジェネレータ
def sma_params():
    return st.fixed_dictionaries({
        "short_period": st.integers(min_value=2, max_value=50),
        "long_period": st.integers(min_value=10, max_value=200),
    }).filter(lambda p: p["short_period"] < p["long_period"])

# 取引リストジェネレータ
def trade_lists(min_trades=1, max_trades=100):
    """ランダムな取引リストを生成"""
    ...

# 設定ジェネレータ
def valid_configs():
    """有効なCommonConfigを生成"""
    ...

def invalid_configs():
    """少なくとも1つの不正値を含む設定を生成"""
    ...
```

### ユニットテスト（例示ベース）

| テスト対象 | テスト内容 |
|-----------|-----------|
| DataFetcher | APIモック応答の正常パース |
| DataFetcher | レート制限リトライ動作 |
| DataStore | ファイル破損検出 |
| Engine | ポジション管理シナリオ |
| Engine | データ不足時のエラーメッセージ |
| Strategies | 各戦略のパラメータ宣言 |
| Metrics | 取引なしケース（ゼロ除算防止） |
| Visualizer | HTML内のセクション存在確認 |
| Config | YAML読み込み正常系 |
| CLI | コマンド引数パース |

### 統合テスト

| テスト対象 | テスト内容 |
|-----------|-----------|
| CLI → Engine | フルパイプライン実行 |
| DataFetcher → Store | APIデータ取得→保存→読込 |
| Engine → Metrics → Visualizer | バックテスト実行→指標算出→レポート生成 |

### テスト実行コマンド

```bash
# 全テスト実行
pytest tests/ -v

# プロパティテストのみ
pytest tests/property/ -v

# ユニットテストのみ
pytest tests/unit/ -v

# カバレッジ付き
pytest tests/ --cov=src --cov-report=html
```
