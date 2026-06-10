"""Property-based tests for ConfigManager validation.

# Feature: crypto-backtest-engine, Property 16: Config Validation Rejects Invalid Values
"""

from hypothesis import given, settings

from src.config.manager import ConfigManager
from tests.generators import invalid_configs


# Feature: crypto-backtest-engine, Property 16: Config Validation Rejects Invalid Values
@settings(max_examples=100)
@given(config=invalid_configs())
def test_config_validation_rejects_invalid_values(config):
    """For any configuration with at least one invalid value (negative initial_capital,
    end_date before start_date, negative fee_rate, etc.), the ConfigManager's validate
    method should return a non-empty list of error messages.

    **Validates: Requirements 7.4**
    """
    # Convert CommonConfig to dict format expected by ConfigManager.validate()
    config_dict = {
        "initial_capital": config.initial_capital,
        "symbol": config.symbol.value,
        "interval": config.interval.value,
        "start_date": config.start_date.strftime("%Y-%m-%d"),
        "end_date": config.end_date.strftime("%Y-%m-%d"),
        "fee_rate": config.fee_rate,
        "spread": config.spread,
    }

    manager = ConfigManager()
    errors = manager.validate(config_dict)

    assert len(errors) > 0, (
        f"Expected validation errors for invalid config but got none. "
        f"Config: {config_dict}"
    )


# ---------------------------------------------------------------------------
# Property 17: Config Serialization Round Trip
# ---------------------------------------------------------------------------

import tempfile
from pathlib import Path

from tests.generators import valid_configs


# Feature: crypto-backtest-engine, Property 17: Config Serialization Round Trip
@settings(max_examples=100)
@given(config=valid_configs())
def test_config_serialization_round_trip(config):
    """For any valid CommonConfig object, saving it to YAML and then loading
    it back should produce an equivalent configuration object with all fields
    matching the original.

    **Validates: Requirements 7.6**
    """
    manager = ConfigManager()

    with tempfile.TemporaryDirectory() as tmpdir:
        yaml_path = Path(tmpdir) / "test_config.yaml"

        # Save config to YAML
        manager.save(config, yaml_path)

        # Load config back from YAML
        loaded = manager.load_common(yaml_path)

        # Assert all fields match
        assert loaded.initial_capital == config.initial_capital
        assert loaded.symbol == config.symbol
        assert loaded.interval == config.interval
        assert loaded.fee_rate == config.fee_rate
        assert loaded.spread == config.spread

        # Dates lose timezone info when stored as "YYYY-MM-DD" strings,
        # so compare date components only
        assert loaded.start_date.date() == config.start_date.date()
        assert loaded.end_date.date() == config.end_date.date()
