import unittest
from pathlib import Path

import tests  # noqa: F401

from power_trading_research.config import load_project_config
from tests.helpers import workspace_tempdir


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
        self.assertEqual(config.backtest.degradation_accounting_mode, 'discharge_only')
        self.assertEqual(config.backtest.degradation_cost_source, 'manual')
        self.assertEqual(config.backtest.degradation_cost_eur_per_mwh, 15.0)
        self.assertEqual(config.backtest.degradation_capex_eur_per_kwh, 200.0)
        self.assertEqual(config.backtest.degradation_cycle_life_efc, 4000.0)
        self.assertEqual(config.backtest.degradation_eol_soh, 0.8)
        self.assertEqual(config.backtest.degradation_replacement_fraction, 1.0)
        self.assertEqual(config.forecast.lag_hours, (1, 2, 3, 6, 12, 24, 48, 72, 168))
        self.assertEqual(config.forecast.rolling_windows, (6, 12, 24, 48, 168))
        self.assertEqual(config.forecast.rolling_statistics, ('mean', 'std', 'min', 'max'))
        self.assertEqual(config.forecast.ramp_hours, (1, 24))
        self.assertTrue(config.forecast.enable_cyclical_time_features)
        self.assertEqual(config.forecast.negative_price_threshold_eur_per_mwh, 0.0)
        self.assertEqual(config.forecast.low_price_threshold_eur_per_mwh, 5.0)
        self.assertEqual(config.forecast.profitable_label_horizon_hours, 48)
        self.assertEqual(config.forecast.profitable_label_margin_eur_per_mwh, 5.0)
        self.assertEqual(config.forecast.profitable_side_threshold_objective, 'f0_5')
        self.assertEqual(config.forecast.scenario_quantiles, (0.1, 0.3, 0.5, 0.7, 0.9))
        self.assertEqual(config.forecast.conformal_interval_levels, (0.8, 0.9))
        self.assertEqual(config.forecast.spike_window_hours, 720)
        self.assertEqual(config.forecast.spike_tail_probability, 0.05)
        self.assertEqual(config.forecast.ensemble_linear_weight, 0.4)
        self.assertEqual(config.forecast.lgbm_num_boost_round, 1000)
        self.assertEqual(config.forecast.lgbm_early_stopping_rounds, 50)
        self.assertEqual(config.forecast.point_selection_metric, 'net_profit_after_degradation')
        self.assertEqual(config.forecast.quantile_selection_metric, 'net_profit_after_degradation')
        self.assertEqual(config.forecast.lgbm_tuning_grid.num_leaves, (15, 31, 63))
        self.assertEqual(config.backtest.tuning_split, 'validation')
        self.assertEqual(config.backtest.planning_horizon_hours, 48)
        self.assertEqual(config.backtest.execution_horizon_hours, 24)
        self.assertEqual(config.backtest.risk_multiplier_grid, (0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 0.75, 1.0))
        self.assertEqual(
            config.backtest.spread_threshold_grid_eur_per_mwh,
            (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0),
        )
        self.assertEqual(
            config.backtest.deployable_strategy_ids,
            ('quantile_conservative', 'spread_threshold', 'spread_capture_dispatch', 'cycle_spread_dispatch', 'scenario_cvar_dispatch', 'price_band_dispatch', 'opportunity_gated_band_dispatch'),
        )
        self.assertEqual(config.backtest.cvar_lambda_grid, (0.0, 0.25, 0.5, 1.0))
        self.assertEqual(config.backtest.price_band_margin_grid_eur_per_mwh, (0.0, 5.0, 10.0))
        self.assertEqual(config.backtest.opportunity_score_gate_grid, (0.4, 0.5, 0.6, 0.7))
        self.assertEqual(config.backtest.charge_opportunity_score_gate_grid, (0.4, 0.5, 0.6, 0.7))
        self.assertEqual(config.backtest.sell_opportunity_score_gate_grid, (0.4, 0.5, 0.6, 0.7))
        self.assertEqual(config.backtest.dispatch_power_scale_grid, (0.5, 0.75, 1.0))
        self.assertEqual(config.backtest.regime_min_validation_days, 20)
        self.assertEqual(config.backtest.opportunity_soft_gate_delta, 0.15)
        self.assertEqual(config.backtest.cycle_signal_bias_eur_per_mwh, 5.0)
        self.assertEqual(config.backtest.adaptive_interval_width_quantile, 0.9)
        self.assertEqual(config.backtest.strategy_selection_metric, 'net_profit_after_degradation')
        self.assertTrue(config.paths.figures_dir.name.endswith('figures'))
        self.assertIsNone(config.experiment_id)

    def test_old_config_without_new_degradation_fields_still_loads(self) -> None:
        root = Path(__file__).resolve().parents[1]
        raw_config = (root / 'configs' / 'project.toml').read_text(encoding='utf-8')
        trimmed = raw_config
        for snippet in (
            'degradation_accounting_mode = "discharge_only"\n',
            'degradation_cost_source = "manual"\n',
            'degradation_capex_eur_per_kwh = 200.0\n',
            'degradation_cycle_life_efc = 4000.0\n',
            'degradation_eol_soh = 0.8\n',
            'degradation_replacement_fraction = 1.0\n',
        ):
            trimmed = trimmed.replace(snippet, '')

        with workspace_tempdir() as temp_root:
            config_path = temp_root / 'project.toml'
            config_path.write_text(trimmed, encoding='utf-8')
            config = load_project_config(config_path)

        self.assertEqual(config.backtest.degradation_accounting_mode, 'discharge_only')
        self.assertEqual(config.backtest.degradation_cost_source, 'manual')
        self.assertEqual(config.backtest.degradation_capex_eur_per_kwh, 200.0)
        self.assertEqual(config.backtest.degradation_cycle_life_efc, 4000.0)

    def test_experiment_id_only_namespaces_downstream_outputs(self) -> None:
        root = Path(__file__).resolve().parents[1]
        config = load_project_config(root / 'configs' / 'project.toml', experiment_id='daily-selector')

        self.assertEqual(config.experiment_id, 'daily-selector')
        self.assertTrue(str(config.backtest.output_dir).endswith('data\\processed\\experiments\\daily-selector\\backtest'))
        self.assertTrue(str(config.paths.tables_dir).endswith('reports\\experiments\\daily-selector\\tables'))
        self.assertTrue(str(config.paths.notes_dir).endswith('reports\\experiments\\daily-selector\\notes'))
        self.assertTrue(str(config.paths.figures_dir).endswith('reports\\experiments\\daily-selector\\figures'))
        self.assertTrue(str(config.dataset.processed_dir).endswith('data\\processed'))
        self.assertTrue(str(config.forecast_output_root).endswith('data\\processed\\forecast'))
        self.assertTrue(str(config.data_sources.output_dir).endswith('data\\processed\\source_data'))
        self.assertTrue(str(config.data_sources.comparison_report).endswith('data\\processed\\source_data\\source_comparison.json'))


if __name__ == '__main__':
    unittest.main()
