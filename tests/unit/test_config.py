"""Unit tests for ConfigManager."""

import tempfile
from datetime import datetime
from pathlib import Path

import pytest

from src.config.manager import ConfigManager
from src.exceptions import ConfigError, ValidationError
from src.models import CommonConfig, Interval, Symbol


@pytest.fixture
def config_manager():
    return ConfigManager()


@pytest.fixture
def valid_common_yaml(tmp_path):
    content = """
backtest:
  initial_capital: 1000000
  symbol: BTC_JPY
  interval: 5min
  start_date: "2024-01-01"
  end_date: "2024-06-30"
  fee_rate: 0.0005
  spread: 100
"""
    path = tmp_path / "common.yaml"
    path.write_text(content)
    return path


@pytest.fixture
def valid_strategy_yaml(tmp_path):
    content = """
strategy:
  name: sma_crossover
  parameters:
    short_period: 5
    long_period: 20
"""
    path = tmp_path / "strategy.yaml"
    path.write_text(content)
    return path


class TestLoadCommon:
    def test_load_valid_config(self, config_manager, valid_common_yaml):
        config = config_manager.load_common(valid_common_yaml)

        assert isinstance(config, CommonConfig)
        assert config.initial_capital == 1000000.0
        assert config.symbol == Symbol.BTC_JPY
        assert config.interval == Interval.MIN_5
        assert config.start_date == datetime(2024, 1, 1)
        assert config.end_date == datetime(2024, 6, 30)
        assert config.fee_rate == 0.0005
        assert config.spread == 100.0

    def test_load_missing_file(self, config_manager, tmp_path):
        with pytest.raises(ConfigError, match="見つかりません"):
            config_manager.load_common(tmp_path / "nonexistent.yaml")

    def test_load_missing_backtest_section(self, config_manager, tmp_path):
        path = tmp_path / "empty.yaml"
        path.write_text("data:\n  base_dir: ./data\n")
        with pytest.raises(ConfigError, match="backtest"):
            config_manager.load_common(path)

    def test_load_invalid_values_raises_validation_error(
        self, config_manager, tmp_path
    ):
        content = """
backtest:
  initial_capital: -1000
  symbol: BTC_JPY
  interval: 5min
  start_date: "2024-01-01"
  end_date: "2024-06-30"
  fee_rate: 0.0005
  spread: 100
"""
        path = tmp_path / "invalid.yaml"
        path.write_text(content)
        with pytest.raises(ValidationError) as exc_info:
            config_manager.load_common(path)
        assert "initial_capital must be positive" in exc_info.value.errors


class TestLoadStrategy:
    def test_load_valid_strategy(self, config_manager, valid_strategy_yaml):
        params = config_manager.load_strategy(valid_strategy_yaml, type)
        assert params == {"short_period": 5, "long_period": 20}

    def test_load_missing_strategy_section(self, config_manager, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text("other:\n  key: value\n")
        with pytest.raises(ConfigError, match="strategy"):
            config_manager.load_strategy(path, type)


class TestValidate:
    def test_valid_config(self, config_manager):
        config = {
            "initial_capital": 1000000,
            "symbol": "BTC_JPY",
            "interval": "5min",
            "start_date": "2024-01-01",
            "end_date": "2024-06-30",
            "fee_rate": 0.0005,
            "spread": 100,
        }
        errors = config_manager.validate(config)
        assert errors == []

    def test_negative_initial_capital(self, config_manager):
        config = {"initial_capital": -100}
        errors = config_manager.validate(config)
        assert any("initial_capital must be positive" in e for e in errors)

    def test_zero_initial_capital(self, config_manager):
        config = {"initial_capital": 0}
        errors = config_manager.validate(config)
        assert any("initial_capital must be positive" in e for e in errors)

    def test_negative_fee_rate(self, config_manager):
        config = {"fee_rate": -0.01}
        errors = config_manager.validate(config)
        assert any("fee_rate must be non-negative" in e for e in errors)

    def test_zero_fee_rate_is_valid(self, config_manager):
        config = {"fee_rate": 0.0}
        errors = config_manager.validate(config)
        assert not any("fee_rate" in e for e in errors)

    def test_negative_spread(self, config_manager):
        config = {"spread": -50}
        errors = config_manager.validate(config)
        assert any("spread must be non-negative" in e for e in errors)

    def test_zero_spread_is_valid(self, config_manager):
        config = {"spread": 0}
        errors = config_manager.validate(config)
        assert not any("spread" in e for e in errors)

    def test_invalid_symbol(self, config_manager):
        config = {"symbol": "INVALID_PAIR"}
        errors = config_manager.validate(config)
        assert any("symbol must be one of" in e for e in errors)

    def test_invalid_interval(self, config_manager):
        config = {"interval": "1hour"}
        errors = config_manager.validate(config)
        assert any("interval must be one of" in e for e in errors)

    def test_end_date_before_start_date(self, config_manager):
        config = {
            "start_date": "2024-06-30",
            "end_date": "2024-01-01",
        }
        errors = config_manager.validate(config)
        assert any("end_date must be after start_date" in e for e in errors)

    def test_end_date_equals_start_date(self, config_manager):
        config = {
            "start_date": "2024-01-01",
            "end_date": "2024-01-01",
        }
        errors = config_manager.validate(config)
        assert any("end_date must be after start_date" in e for e in errors)

    def test_multiple_errors(self, config_manager):
        config = {
            "initial_capital": -100,
            "fee_rate": -0.01,
            "symbol": "INVALID",
            "interval": "1hour",
            "start_date": "2024-06-30",
            "end_date": "2024-01-01",
        }
        errors = config_manager.validate(config)
        assert len(errors) >= 4


class TestSave:
    def test_save_and_reload(self, config_manager, tmp_path):
        config = CommonConfig(
            initial_capital=500000.0,
            symbol=Symbol.ETH_JPY,
            interval=Interval.MIN_15,
            start_date=datetime(2024, 3, 1),
            end_date=datetime(2024, 9, 30),
            fee_rate=0.001,
            spread=50.0,
        )
        path = tmp_path / "output.yaml"
        config_manager.save(config, path)

        loaded = config_manager.load_common(path)
        assert loaded.initial_capital == config.initial_capital
        assert loaded.symbol == config.symbol
        assert loaded.interval == config.interval
        assert loaded.start_date == config.start_date
        assert loaded.end_date == config.end_date
        assert loaded.fee_rate == config.fee_rate
        assert loaded.spread == config.spread

    def test_save_creates_parent_dirs(self, config_manager, tmp_path):
        config = CommonConfig(
            initial_capital=1000000.0,
            symbol=Symbol.BTC_JPY,
            interval=Interval.MIN_5,
            start_date=datetime(2024, 1, 1),
            end_date=datetime(2024, 6, 30),
            fee_rate=0.0005,
            spread=100.0,
        )
        path = tmp_path / "sub" / "dir" / "output.yaml"
        config_manager.save(config, path)
        assert path.exists()


class TestFromYaml:
    def test_load_existing_file(self, tmp_path):
        path = tmp_path / "test.yaml"
        path.write_text("key: value\nnested:\n  a: 1\n")
        result = ConfigManager.from_yaml(path)
        assert result == {"key": "value", "nested": {"a": 1}}

    def test_load_nonexistent_file(self, tmp_path):
        with pytest.raises(ConfigError, match="見つかりません"):
            ConfigManager.from_yaml(tmp_path / "missing.yaml")

    def test_load_empty_file(self, tmp_path):
        path = tmp_path / "empty.yaml"
        path.write_text("")
        result = ConfigManager.from_yaml(path)
        assert result == {}

    def test_load_invalid_yaml(self, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text("key: [invalid\n")
        with pytest.raises(ConfigError, match="パースエラー"):
            ConfigManager.from_yaml(path)


class TestToYaml:
    def test_write_and_read_back(self, tmp_path):
        data = {"backtest": {"initial_capital": 1000000, "symbol": "BTC_JPY"}}
        path = tmp_path / "out.yaml"
        ConfigManager.to_yaml(data, path)

        loaded = ConfigManager.from_yaml(path)
        assert loaded == data

    def test_creates_parent_dirs(self, tmp_path):
        data = {"key": "value"}
        path = tmp_path / "a" / "b" / "c.yaml"
        ConfigManager.to_yaml(data, path)
        assert path.exists()
