import unittest
from pathlib import Path

import tests  # noqa: F401

from power_trading_research.config import load_project_config


class ConfigLoaderTests(unittest.TestCase):
    def test_default_config_matches_fixed_plan(self) -> None:
        root = Path(__file__).resolve().parents[1]
        config = load_project_config(root / 'configs' / 'project.toml')

        self.assertEqual(config.market.zone, 'DK_1')
        self.assertEqual(config.dataset.target_column, 'DK_1_price_day_ahead')
        self.assertEqual(config.data_sources.entsoe.area_eic, '10YDK-1--------W')
        self.assertIn('DK_1_solar_generation_forecast_entsoe', config.dataset.forecast_safe_columns)
        self.assertIn('DK_1_load_actual_entsoe_transparency', config.dataset.analysis_only_columns)
        self.assertEqual(config.split.train.start.isoformat(), '2015-01-01')
        self.assertEqual(config.split.validation.end.isoformat(), '2019-06-30')
        self.assertEqual(config.split.test.end.isoformat(), '2019-12-31')
        self.assertEqual(config.split.stress_test.end.isoformat(), '2020-06-30')
        self.assertEqual(config.battery.terminal_soc_policy, 'equal_to_initial')
        self.assertEqual(config.backtest.default_risk_strategy, 'quantile_conservative')
        self.assertEqual(config.backtest.degradation_cost_eur_per_mwh, 25.0)
        self.assertTrue(config.paths.figures_dir.name.endswith('figures'))


if __name__ == '__main__':
    unittest.main()
