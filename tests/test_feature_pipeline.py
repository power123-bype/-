import csv
import json
import unittest

import tests  # noqa: F401

from power_trading_research.config import load_project_config
from power_trading_research.data import prepare_dataset
from power_trading_research.features import build_feature_dataset
from tests.helpers import create_temp_project, workspace_tempdir


class FeaturePipelineTests(unittest.TestCase):
    def test_build_feature_dataset_writes_model_ready_outputs(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)
            config = load_project_config(config_path)
            prepare_dataset(config)

            result = build_feature_dataset(config)

            self.assertTrue(result.feature_table_path.exists())
            self.assertTrue(result.forecast_dataset_path.exists())
            self.assertTrue((result.split_dir / 'train_features.csv').exists())
            self.assertTrue((result.split_dir / 'validation_features.csv').exists())
            self.assertTrue((result.split_dir / 'test_features.csv').exists())
            self.assertTrue(result.summary_path.exists())
            self.assertGreater(result.total_rows, 0)
            self.assertGreater(result.model_ready_rows, 0)
            self.assertGreater(result.split_counts['train'], 0)
            self.assertGreater(result.split_counts['validation'], 0)
            self.assertGreater(result.split_counts['test'], 0)
            self.assertNotIn('DK_1_wind_generation_actual', result.feature_columns)
            self.assertIn('DK_1_solar_generation_forecast_entsoe', result.feature_columns)
            self.assertIn('target_lag_168h', result.feature_columns)

            with result.forecast_dataset_path.open('r', encoding='utf-8', newline='') as handle:
                reader = csv.DictReader(handle)
                first_row = next(reader)
                self.assertNotEqual(first_row['DK_1_load_forecast_entsoe_transparency'], '')
                self.assertNotEqual(first_row['DK_1_solar_generation_forecast_entsoe'], '')
                self.assertNotEqual(first_row['DK_1_wind_generation_forecast_entsoe'], '')
                self.assertNotEqual(first_row['target_lag_24h'], '')
                self.assertNotEqual(first_row['target_lag_168h'], '')
                self.assertEqual(first_row.get('DK_1_wind_generation_actual'), None)

            summary = json.loads(result.summary_path.read_text(encoding='utf-8'))
            self.assertEqual(summary['model_ready_rows'], result.model_ready_rows)


if __name__ == '__main__':
    unittest.main()
