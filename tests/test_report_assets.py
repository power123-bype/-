import json
import unittest

import tests  # noqa: F401

from power_trading_research.analysis import generate_report_assets
from power_trading_research.backtest import run_backtest
from power_trading_research.config import load_project_config
from power_trading_research.data import build_master_dataset, prepare_dataset
from power_trading_research.features import build_feature_dataset
from power_trading_research.forecast import train_forecast_models
from tests.helpers import create_temp_project, workspace_tempdir


class ReportAssetTests(unittest.TestCase):
    def test_generate_report_assets_writes_updated_narrative_and_summary(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)
            config = load_project_config(config_path)

            build_master_dataset(config)
            prepare_dataset(config)
            build_feature_dataset(config)
            train_forecast_models(config)
            run_backtest(config)
            result = generate_report_assets(config)

            thesis_outline = (temp_root / 'reports' / 'notes' / 'thesis_outline.md').read_text(encoding='utf-8')
            stress_diagnosis = (temp_root / 'reports' / 'notes' / 'stress_test_diagnosis.md').read_text(encoding='utf-8')
            summary = json.loads(result.summary_path.read_text(encoding='utf-8'))

            self.assertIn('Danish west price zone (DK_1), not Danish east.', thesis_outline)
            self.assertIn('OPSD baseline plus ENTSO-E enhanced data', thesis_outline)
            self.assertIn('degradation mode `discharge_only`', thesis_outline)
            self.assertIn('configured cost 15.0 EUR/MWh', thesis_outline)
            self.assertIn('DK_1_solar_generation_forecast_entsoe', thesis_outline)
            self.assertIn('receding-horizon battery scheduler', thesis_outline)
            self.assertIn('forecast_metric_profit_ranking_summary.csv', thesis_outline)
            self.assertIn('trade_concentration_summary.csv', thesis_outline)
            self.assertIn('deployable_regime_parameter_summary.csv', thesis_outline)
            self.assertIn('Stress Test 脆弱性诊断', stress_diagnosis)
            self.assertIn('核心结论', stress_diagnosis)
            self.assertIn('相对 spread_threshold', stress_diagnosis)
            self.assertIn('下一轮可执行方向', stress_diagnosis)
            self.assertIn('deployable_regime_parameter_summary.csv 与 selected 日级 active 参数 一致。', stress_diagnosis)

            self.assertIn('best_test_deployable_strategy', summary)
            self.assertIn('data_source_summary', summary)
            self.assertIn('deployable_strategy_summary.csv', summary['table_files'])
            self.assertIn('forecast_metric_profit_ranking_summary.csv', summary['table_files'])
            self.assertIn('strategy_regime_summary.csv', summary['table_files'])
            self.assertIn('low_price_utilization_summary.csv', summary['table_files'])
            self.assertIn('profit_delta_by_regime.csv', summary['table_files'])
            self.assertIn('trade_concentration_summary.csv', summary['table_files'])
            self.assertIn('deployable_regime_parameter_summary.csv', summary['table_files'])
            self.assertTrue(any(path.endswith('stress_test_diagnosis.md') for path in summary['note_files']))
            self.assertEqual(summary['data_source_summary']['selection_strategy'], 'entsoe_preferred_with_opsd_fallback')
            self.assertEqual(summary['best_test_forecast_model']['split'], 'test')
            self.assertIsNotNone(summary['best_test_deployable_strategy'])
            self.assertIn('Validation-selected deployable strategy', thesis_outline)
            self.assertIn('low_price_utilization_summary.csv', thesis_outline)
            self.assertIn('oracle_gap_decomposition', summary)
            self.assertIn('robustness_summary', summary)


if __name__ == '__main__':
    unittest.main()
