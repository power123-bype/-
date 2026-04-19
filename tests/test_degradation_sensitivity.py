import csv
import json
import unittest
from unittest.mock import patch

import tests  # noqa: F401

from power_trading_research.analysis import run_degradation_sensitivity
from power_trading_research.analysis import degradation_sensitivity as degradation_sensitivity_module
from power_trading_research.config import load_project_config
from power_trading_research.data import prepare_dataset
from power_trading_research.features import build_feature_dataset
from power_trading_research.forecast import train_forecast_models
from tests.helpers import create_temp_project, workspace_tempdir


class DegradationSensitivityTests(unittest.TestCase):
    def test_run_degradation_sensitivity_writes_summary_artifacts(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)
            config = load_project_config(config_path)
            prepare_dataset(config)
            build_feature_dataset(config)
            train_forecast_models(config)

            scenario_root = config.backtest.output_dir / 'degradation_sensitivity'
            scenarios = [
                degradation_sensitivity_module._scenario_config(
                    config=config,
                    scenario_root=scenario_root,
                    scenario_id='discharge_only_manual_15',
                    scenario_label='discharge_only manual 15 EUR/MWh',
                    accounting_mode='discharge_only',
                    cost_source='manual',
                    configured_cost=15.0,
                ),
                degradation_sensitivity_module._scenario_config(
                    config=config,
                    scenario_root=scenario_root,
                    scenario_id='both_side_manual_25',
                    scenario_label='both_side_throughput manual 25 EUR/MWh',
                    accounting_mode='both_side_throughput',
                    cost_source='manual',
                    configured_cost=25.0,
                ),
            ]

            with patch.object(degradation_sensitivity_module, "_build_scenarios", return_value=scenarios):
                result = run_degradation_sensitivity(config)

            self.assertTrue(result.summary_table_path.exists())
            self.assertTrue(result.summary_json_path.exists())
            self.assertTrue(result.note_path.exists())
            self.assertEqual(result.scenario_count, 2)

            with result.summary_table_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertIn("scenario_id", rows[0])
            self.assertIn("selected_deployable_strategy", rows[0])
            self.assertIn("test_net_profit_after_degradation", rows[0])

            payload = json.loads(result.summary_json_path.read_text(encoding="utf-8"))
            self.assertIn("recommended_base_case", payload)
            self.assertEqual(payload["recommended_base_case"]["scenario_id"], "discharge_only_manual_15")


if __name__ == "__main__":
    unittest.main()
