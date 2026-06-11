# 暗号資産バックテスト基盤

GMOコインAPIを活用した暗号資産バックテスト基盤（Phase 1）。ローカルPython環境で過去の価格データを用いてトレーディング戦略の有効性を検証するシステムです。

## 特徴

- **GMOコイン公開API対応**: BTC/JPY、ETH/JPYのOHLCVデータを自動取得
- **複数戦略サポート**: SMAクロス、ボリンジャーバンド、RSI平均回帰の3戦略を内蔵
- **拡張容易な設計**: 明確な戦略インターフェースにより、新戦略の追加が容易
- **AI連携前提**: 型ヒント・docstring・インターフェース仕様が明確で、AIツールによる戦略生成に最適
- **HTMLレポート出力**: Plotlyによるインタラクティブなバックテスト結果レポート
- **プロパティベーステスト**: Hypothesisによる堅牢なテスト基盤

## セットアップ

### 動作要件

- Python 3.11以上
- pip (パッケージマネージャー)

### インストール

```bash
# リポジトリをクローン
git clone <repository-url>
cd crypto-backtest-engine

# 仮想環境を作成・有効化
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# 開発用依存を含めてインストール
pip install -e ".[dev]"
```

### 依存パッケージ

主要な依存パッケージ（`pyproject.toml`で管理）:

| パッケージ | 用途 |
|-----------|------|
| pandas | データ操作・時系列処理 |
| numpy | 数値計算 |
| httpx | GMOコインAPIへの非同期HTTPリクエスト |
| plotly | HTMLレポートのインタラクティブグラフ |
| click | CLIインターフェース |
| pyyaml | YAML設定ファイル管理 |
| pyarrow | Parquetファイル読み書き |

開発用:

| パッケージ | 用途 |
|-----------|------|
| pytest | テストランナー |
| hypothesis | プロパティベーステスト |
| pytest-asyncio | 非同期テスト |
| pytest-cov | カバレッジ計測 |

## 使い方

### データ取得

GMOコインAPIから価格データを取得してローカルに保存します:

```bash
# BTC/JPYの5分足データを取得（2024年上半期）
backtest fetch --symbol BTC_JPY --interval 5min --start 2024-01-01 --end 2024-06-30

# ETH/JPYの15分足データを取得
backtest fetch --symbol ETH_JPY --interval 15min --start 2024-01-01 --end 2024-06-30
```

### バックテスト実行

```bash
# SMAクロス戦略でバックテスト実行（デフォルト設定）
backtest run --strategy sma_crossover

# ボリンジャーバンド戦略（設定ファイル指定）
backtest run --strategy bollinger_bands --config config/common.yaml

# RSI平均回帰戦略（戦略固有の設定も指定）
backtest run --strategy rsi_mean_reversion --strategy-config config/strategies/rsi_mean_reversion.yaml
```

### 出力例

```
=== Backtest Results ===
Strategy:       sma_crossover
Symbol:         BTC_JPY
Interval:       5min
Period:         2024-01-01 to 2024-06-30
Initial Capital: ¥1,000,000

Total PnL:      ¥125,000
Total Trades:   48
Win Rate:       54.2%
Profit Factor:  1.35
Sharpe Ratio:   0.892
Max Drawdown:   8.50%
Annual Return:  25.00%
Avg Profit:     ¥8,500
Avg Loss:       ¥5,200

Report generated: reports/sma_crossover_BTC_JPY_5min_20240101_20240630_20240701_120000.html
```

## プロジェクト構成

```
crypto-backtest-engine/
├── src/                          # ソースコード
│   ├── __init__.py
│   ├── cli.py                    # CLIエントリーポイント（click）
│   ├── models.py                 # 共通データモデル（Signal, Trade, Config等）
│   ├── exceptions.py             # カスタム例外クラス
│   ├── config/                   # 設定管理
│   │   └── manager.py           # YAML設定の読込・バリデーション
│   ├── data_fetcher/             # データ取得
│   │   └── fetcher.py           # GMOコインAPI連携
│   ├── data_store/               # データ永続化
│   │   └── store.py             # Parquetベースのストレージ
│   ├── engine/                   # バックテストエンジン
│   │   └── engine.py            # シミュレーション実行ロジック
│   ├── metrics/                  # 評価指標
│   │   └── calculator.py        # シャープレシオ、最大DD等の算出
│   ├── strategy/                 # 戦略モジュール
│   │   ├── base.py              # BaseStrategy 抽象基底クラス
│   │   ├── sma_crossover.py     # SMAクロス戦略
│   │   ├── bollinger_bands.py   # ボリンジャーバンド戦略
│   │   └── rsi_mean_reversion.py # RSI平均回帰戦略
│   └── visualizer/               # 結果可視化
│       └── visualizer.py        # HTMLレポート生成
├── tests/                        # テストコード
│   ├── conftest.py              # 共有フィクスチャ
│   ├── generators.py            # Hypothesisカスタムジェネレータ
│   ├── unit/                    # ユニットテスト
│   ├── property/                # プロパティベーステスト
│   └── integration/             # 統合テスト
├── config/                       # 設定ファイル
│   ├── common.yaml              # 共通設定テンプレート
│   └── strategies/              # 戦略別設定
│       ├── sma_crossover.yaml
│       ├── bollinger_bands.yaml
│       └── rsi_mean_reversion.yaml
├── data/                         # 価格データ保存先（Parquet）
├── reports/                      # HTMLレポート出力先
└── pyproject.toml                # プロジェクト設定・依存管理
```

## 設定ファイル

### 共通設定 (`config/common.yaml`)

```yaml
backtest:
  initial_capital: 1000000  # 初期資金（JPY）
  symbol: BTC_JPY           # 通貨ペア（BTC_JPY / ETH_JPY）
  interval: 5min            # 時間足（5min / 15min）
  start_date: "2024-01-01"  # バックテスト開始日
  end_date: "2024-06-30"    # バックテスト終了日
  fee_rate: 0.0005          # 取引手数料率（0.05%）
  spread: 100               # スプレッド（JPY）

data:
  base_dir: "./data"        # データ保存ディレクトリ

report:
  output_dir: "./reports"   # レポート出力ディレクトリ
```

### 戦略設定 (`config/strategies/sma_crossover.yaml`)

```yaml
strategy:
  name: sma_crossover
  parameters:
    short_period: 5    # 短期移動平均の期間
    long_period: 20    # 長期移動平均の期間
```

## 戦略インターフェース仕様

新しいトレーディング戦略を追加するには、`BaseStrategy` 抽象基底クラスを継承します。

### BaseStrategy ABC

```python
from abc import ABC, abstractmethod
from typing import Any
import pandas as pd
from src.models import Signal, SignalType, ParameterDef

class BaseStrategy(ABC):

    @abstractmethod
    def name(self) -> str:
        """戦略の一意な識別名を返す（snake_case）"""
        ...

    @classmethod
    @abstractmethod
    def parameters(cls) -> list[ParameterDef]:
        """設定可能なパラメータ定義のリストを返す"""
        ...

    @abstractmethod
    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """現在時点までのOHLCVデータから売買シグナルを生成する"""
        ...

    # 以下は具象メソッド（自動で動作）
    def initialize(self, params: dict[str, Any]) -> None: ...
    def to_dict(self) -> dict[str, Any]: ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BaseStrategy": ...
```

### 入力仕様

`generate_signal()` メソッドに渡されるDataFrame:

| カラム | 型 | 説明 |
|--------|-----|------|
| open | float64 | 始値 |
| high | float64 | 高値 |
| low | float64 | 安値 |
| close | float64 | 終値 |
| volume | float64 | 出来高 |

- **インデックス**: `DatetimeIndex`（UTC、ソート済み、`timestamp`という名前）
- **先読みバイアス防止**: 各時点で現在時点までのデータのみが渡される（未来データなし）
- **最低1行**: 常に1行以上のデータが保証される

### 出力仕様

`generate_signal()` の返り値は `Signal` データクラス:

```python
@dataclass
class Signal:
    signal_type: SignalType  # BUY / SELL / HOLD
    timestamp: datetime      # 現在バーのタイムスタンプ
    price: float             # 現在バーの終値
    metadata: dict[str, Any] = field(default_factory=dict)  # 任意の追加情報
```

- `SignalType.BUY`: 買いシグナル
- `SignalType.SELL`: 売りシグナル
- `SignalType.HOLD`: ホールド（何もしない）

### ParameterDef

パラメータ定義:

```python
@dataclass
class ParameterDef:
    name: str          # パラメータ名（属性名と一致させる）
    type: type         # 型（int, float等）
    default: Any       # デフォルト値
    description: str   # 説明文（日本語可）
```

## 新しい戦略の追加手順

### ステップ 1: 戦略ファイルを作成

`src/strategy/` ディレクトリに新しいPythonファイルを作成します:

```python
# src/strategy/my_strategy.py
"""My Strategy - 戦略の概要説明.

パラメータ:
    threshold (float): シグナル判定の閾値（デフォルト: 0.5）

シグナル生成ロジック:
    - 条件Aを満たす場合: BUY
    - 条件Bを満たす場合: SELL
    - それ以外: HOLD

使用例:
    strategy = MyStrategy(threshold=0.8)
    signal = strategy.generate_signal(ohlcv_data)
"""

from __future__ import annotations

import pandas as pd

from src.models import ParameterDef, Signal, SignalType
from src.strategy.base import BaseStrategy


class MyStrategy(BaseStrategy):
    """カスタム戦略の実装例."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def name(self) -> str:
        return "my_strategy"

    @classmethod
    def parameters(cls) -> list[ParameterDef]:
        return [
            ParameterDef("threshold", float, 0.5, "シグナル判定の閾値"),
        ]

    def generate_signal(self, data: pd.DataFrame) -> Signal:
        last_row = data.iloc[-1]
        timestamp = last_row.name
        price = last_row["close"]

        # データ不足時はHOLDを返す
        if len(data) < 10:
            return Signal(SignalType.HOLD, timestamp, price)

        # シグナル生成ロジックを実装
        # ...

        return Signal(SignalType.HOLD, timestamp, price)
```

### ステップ 2: CLIに登録

`src/cli.py` の `STRATEGY_MAP` に戦略を追加します:

```python
from src.strategy.my_strategy import MyStrategy

STRATEGY_MAP: dict[str, type[BaseStrategy]] = {
    "sma_crossover": SmaCrossoverStrategy,
    "bollinger_bands": BollingerBandsStrategy,
    "rsi_mean_reversion": RsiMeanReversionStrategy,
    "my_strategy": MyStrategy,  # ← 追加
}
```

### ステップ 3: 設定ファイルを作成

`config/strategies/my_strategy.yaml` を作成:

```yaml
strategy:
  name: my_strategy
  parameters:
    threshold: 0.8
```

### ステップ 4: テストを作成

`tests/unit/test_strategies.py` または新規ファイルにテストを追加:

```python
import pandas as pd
from src.strategy.my_strategy import MyStrategy
from src.models import SignalType


def test_my_strategy_name():
    strategy = MyStrategy()
    assert strategy.name() == "my_strategy"


def test_my_strategy_parameters():
    params = MyStrategy.parameters()
    assert len(params) >= 1
    assert params[0].name == "threshold"


def test_my_strategy_generate_signal(sample_ohlcv_df):
    strategy = MyStrategy(threshold=0.5)
    signal = strategy.generate_signal(sample_ohlcv_df)
    assert signal.signal_type in (SignalType.BUY, SignalType.SELL, SignalType.HOLD)
```

### ステップ 5: 動作確認

```bash
# テストを実行
pytest tests/unit/test_strategies.py -v

# バックテストを実行
backtest run --strategy my_strategy --strategy-config config/strategies/my_strategy.yaml
```

## テストの実行

```bash
# 全テスト実行
pytest tests/ -v

# ユニットテストのみ
pytest tests/unit/ -v

# プロパティベーステストのみ
pytest tests/property/ -v

# 統合テストのみ
pytest tests/integration/ -v

# カバレッジ付き実行
pytest tests/ --cov=src --cov-report=html

# 特定のテストファイルを実行
pytest tests/unit/test_strategies.py -v
```

## AIによる試行錯誤シミュレーションの依頼方法

このプロジェクトはAI（Kiro等）との対話を前提に設計されています。チャットで以下のように依頼すると、AIが自律的にパラメータや条件を変えながらシミュレーションを繰り返します。

### 依頼テンプレート

**パターン1: パラメータ最適化**
```
ボリンジャーバンド戦略でパラメータを変えながら10パターン試して、
一番成績の良い組み合わせを探してほしい。
period=10〜50、num_std=1.5〜3.0の範囲で。
```

**パターン2: 条件を変えて比較**
```
15分足でもデータ取得してバックテストし、5分足と結果を比較してほしい。
ETH/JPYもやってみて。
```

**パターン3: 戦略改善の反復**
```
今の結果を見ると取引回数が多すぎる。フィルター条件を追加して
シグナル頻度を下げた改良版戦略を実装し、再度バックテストして比較してほしい。
```

**パターン4: 探索的（自由度高め）**
```
利益が出る設定を見つけたい。戦略・パラメータ・時間足・通貨ペアを
自由に組み合わせて試行し、PFが1.0を超える条件があれば報告して。
```

### 依頼のコツ

効果的に試行錯誤を進めるために、以下の3要素を含めると良いです:

| 要素 | 説明 | 例 |
|------|------|-----|
| **目標** | 何を改善/発見したいか | 「利益が出る設定を探す」「ドローダウンを10%以下に抑える」 |
| **探索範囲** | 何を変えてよいか | 「パラメータのみ」「戦略自体も新規作成OK」「時間足も変更可」 |
| **終了条件** | どこで止めるか | 「10パターン試したら報告」「PF > 1.2になったら終了」 |

### 実行結果の例

AIはシミュレーション結果を以下のように報告します:

```
| # | 戦略 | パラメータ | 取引数 | 勝率 | PF | シャープ | 最大DD |
|---|------|-----------|--------|------|-----|---------|--------|
| 1 | BB   | p=20,s=2.0| 466   | 61.8%| 0.93| 0.129  | 168%   |
| 2 | BB   | p=40,s=2.5| 234   | 58.1%| 1.12| 0.342  | 45%    |
| 3 | BB   | p=30,s=3.0| 156   | 55.2%| 1.05| 0.278  | 38%    |
...
```

## ライセンス

MIT License
