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
            summary = json.loads(result.summary_path.read_text(encoding='utf-8'))

            self.assertIn('Danish west price zone (DK_1), not Danish east.', thesis_outline)
            self.assertIn('OPSD baseline plus ENTSO-E enhanced data', thesis_outline)
            self.assertIn('degradation cost 25.0 EUR/MWh', thesis_outline)
            self.assertIn('DK_1_solar_generation_forecast_entsoe', thesis_outline)

            self.assertIn('best_test_deployable_strategy', summary)
            self.assertIn('data_source_summary', summary)
            self.assertEqual(summary['data_source_summary']['selection_strategy'], 'entsoe_preferred_with_opsd_fallback')
            self.assertEqual(summary['best_test_forecast_model']['split'], 'test')
            self.assertIsNotNone(summary['best_test_deployable_strategy'])


if __name__ == '__main__':
    unittest.main()
