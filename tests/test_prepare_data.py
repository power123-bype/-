import csv
import json
import unittest

import tests  # noqa: F401

from power_trading_research.config import load_project_config
from power_trading_research.data import SPLIT_COLUMN, prepare_dataset
from tests.helpers import create_temp_project, workspace_tempdir


class PrepareDataPipelineTests(unittest.TestCase):
    def test_prepare_dataset_writes_modeling_and_split_files(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)
            config = load_project_config(config_path)

            result = prepare_dataset(config)

            self.assertTrue(result.modeling_table_path.exists())
            self.assertTrue((result.split_dir / 'train.csv').exists())
            self.assertTrue((result.split_dir / 'validation.csv').exists())
            self.assertTrue((result.split_dir / 'test.csv').exists())
            self.assertTrue(result.summary_path.exists())
            self.assertGreater(result.total_rows, 0)
            self.assertGreater(result.split_counts['train'], 0)
            self.assertGreater(result.split_counts['validation'], 0)
            self.assertGreater(result.split_counts['test'], 0)

            with result.modeling_table_path.open('r', encoding='utf-8', newline='') as handle:
                reader = csv.DictReader(handle)
                first_row = next(reader)
                self.assertIn(SPLIT_COLUMN, first_row)
                self.assertEqual(first_row[SPLIT_COLUMN], 'train')
                self.assertIn('DK_1_solar_generation_forecast_entsoe', first_row)

            summary = json.loads(result.summary_path.read_text(encoding='utf-8'))
            self.assertEqual(summary['total_rows'], result.total_rows)
            self.assertEqual(summary['split_row_counts']['test'], result.split_counts['test'])


if __name__ == '__main__':
    unittest.main()
