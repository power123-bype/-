import unittest

import tests  # noqa: F401

from power_trading_research.config import load_project_config
from power_trading_research.data import build_dataset_contract, inspect_csv_contract
from tests.helpers import create_temp_project, workspace_tempdir


class DatasetContractTests(unittest.TestCase):
    def test_valid_dataset_passes_contract_checks(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)
            config = load_project_config(config_path)
            contract = build_dataset_contract(config)
            report = inspect_csv_contract(config.dataset.raw_file, contract)

            self.assertTrue(report.ok)
            self.assertIn('Validated', report.messages[0])

    def test_missing_required_column_fails(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)
            raw_file = temp_root / 'data' / 'processed' / 'source_data' / 'dk1_master_dataset.csv'
            broken_csv = raw_file.read_text(encoding='utf-8').replace(
                ',DK_1_wind_offshore_generation_actual', ''
            )
            raw_file.write_text(broken_csv, encoding='utf-8')

            config = load_project_config(config_path)
            contract = build_dataset_contract(config)
            report = inspect_csv_contract(config.dataset.raw_file, contract)

            self.assertFalse(report.ok)
            self.assertTrue(any('Missing required column' in message for message in report.messages))


if __name__ == '__main__':
    unittest.main()
