import unittest
from pathlib import Path

import tests  # noqa: F401

from power_trading_research.config import load_project_config
from power_trading_research.features import default_feature_registry, validate_feature_registry


class FeatureRegistryTests(unittest.TestCase):
    def test_registry_separates_safe_and_retrospective_features(self) -> None:
        root = Path(__file__).resolve().parents[1]
        config = load_project_config(root / 'configs' / 'project.toml')
        registry = default_feature_registry(config)

        self.assertEqual(validate_feature_registry(registry), [])
        self.assertIn('DK_1_load_forecast_entsoe_transparency', registry.forecast_safe_raw_columns)
        self.assertIn('DK_1_solar_generation_forecast_entsoe', registry.forecast_safe_raw_columns)
        self.assertIn('DK_1_wind_generation_actual', registry.analysis_only_raw_columns)
        self.assertIn('target_realized_volatility_30d', registry.regime_features)
        self.assertFalse(any(column.endswith('_actual') for column in registry.forecast_safe_raw_columns))


if __name__ == '__main__':
    unittest.main()
