import csv
import json
import unittest

import tests  # noqa: F401

from power_trading_research.config import load_project_config
from power_trading_research.data import build_master_dataset
from tests.helpers import create_temp_project, workspace_tempdir


class MasterDataBuildTests(unittest.TestCase):
    def test_build_master_dataset_writes_all_outputs(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)
            config = load_project_config(config_path)

            result = build_master_dataset(config)

            self.assertTrue(result.opsd_baseline_path.exists())
            self.assertTrue(result.entsoe_standardized_path.exists())
            self.assertTrue(result.master_dataset_path.exists())
            self.assertTrue(result.comparison_report_path.exists())
            self.assertTrue(result.summary_path.exists())
            self.assertGreater(result.opsd_row_count, 0)
            self.assertGreater(result.entsoe_row_count, 0)
            self.assertGreater(result.master_row_count, 0)

            with result.master_dataset_path.open('r', encoding='utf-8', newline='') as handle:
                first_row = next(csv.DictReader(handle))
            self.assertIn('DK_1_solar_generation_forecast_entsoe', first_row)
            self.assertNotEqual(first_row['DK_1_wind_generation_forecast_entsoe'], '')

            report = json.loads(result.comparison_report_path.read_text(encoding='utf-8'))
            self.assertIn('entsoe_new_fields_vs_opsd', report)
            self.assertIn('DK_1_solar_generation_forecast_entsoe', report['entsoe_new_fields_vs_opsd'])
            self.assertTrue(report['sources']['master']['supports_thesis_chain'])


if __name__ == '__main__':
    unittest.main()
