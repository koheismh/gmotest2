"""共有テストフィクスチャ"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timezone


@pytest.fixture
def sample_ohlcv_df() -> pd.DataFrame:
    """テスト用のサンプルOHLCV DataFrame"""
    timestamps = pd.date_range(
        start="2024-01-01",
        periods=100,
        freq="5min",
        tz="UTC",
    )
    np.random.seed(42)
    base_price = 5000000.0  # 5M JPY (BTC price)
    prices = base_price + np.cumsum(np.random.randn(100) * 10000)

    df = pd.DataFrame(
        {
            "open": prices,
            "high": prices + np.abs(np.random.randn(100) * 5000),
            "low": prices - np.abs(np.random.randn(100) * 5000),
            "close": prices + np.random.randn(100) * 3000,
            "volume": np.abs(np.random.randn(100) * 10),
        },
        index=timestamps,
    )
    df.index.name = "timestamp"
    return df
