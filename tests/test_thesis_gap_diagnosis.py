import csv
import json
import unittest
from unittest.mock import patch

import tests  # noqa: F401

from power_trading_research.analysis import run_thesis_gap_diagnosis
from power_trading_research.analysis import thesis_gap_diagnosis as thesis_gap_module
from power_trading_research.config import load_project_config
from power_trading_research.data import prepare_dataset
from power_trading_research.features import build_feature_dataset
from power_trading_research.forecast import train_forecast_models
from tests.helpers import create_temp_project, workspace_tempdir


class ThesisGapDiagnosisTests(unittest.TestCase):
    def test_run_thesis_gap_diagnosis_writes_artifacts(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)
            config = load_project_config(config_path)
            prepare_dataset(config)
            build_feature_dataset(config)
            train_forecast_models(config)

            scenarios = [
                thesis_gap_module.thesis_core_eval._scenario(
                    config,
                    "base_case",
                    "discharge_only + 15 EUR/MWh",
                    "discharge_only",
                    "manual",
                    15.0,
                ),
                thesis_gap_module.thesis_core_eval._scenario(
                    config,
                    "upper_bound",
                    "discharge_only + 0 EUR/MWh",
                    "discharge_only",
                    "manual",
                    0.0,
                ),
            ]

            def fake_selection(strategy_id: str, parameter_name: str, parameter_value: str) -> dict[str, str]:
                return {
                    "strategy_id": strategy_id,
                    "parameter_name": parameter_name,
                    "parameter_value": parameter_value,
                    "profit_per_traded_mwh": "1.0",
                }

            def fake_evaluate_strategy_parameter(*, split_name: str, config, **kwargs):
                if float(config.backtest.degradation_cost_eur_per_mwh) == 0.0:
                    profits = {"validation": "300.0", "test": "280.0", "stress_test": "260.0"}
                    degradation = {"validation": "0.0", "test": "0.0", "stress_test": "0.0"}
                    throughput = {"validation": "30.0", "test": "28.0", "stress_test": "26.0"}
                    traded_days = {"validation": "9", "test": "8", "stress_test": "7"}
                    missed_low = {"validation": "12", "test": "10", "stress_test": "8"}
                    low_util = {"validation": "0.60", "test": "0.55", "stress_test": "0.50"}
                else:
                    profits = {"validation": "120.0", "test": "110.0", "stress_test": "100.0"}
                    degradation = {"validation": "60.0", "test": "55.0", "stress_test": "50.0"}
                    throughput = {"validation": "15.0", "test": "14.0", "stress_test": "13.0"}
                    traded_days = {"validation": "5", "test": "4", "stress_test": "4"}
                    missed_low = {"validation": "20", "test": "18", "stress_test": "17"}
                    low_util = {"validation": "0.30", "test": "0.25", "stress_test": "0.20"}
                return {
                    "net_profit_after_degradation": profits[split_name],
                    "gross_profit_before_degradation": profits[split_name],
                    "total_degradation_cost": degradation[split_name],
                    "throughput_mwh": throughput[split_name],
                    "profit_per_traded_mwh": "8.0",
                    "traded_hours": "12",
                    "traded_days": traded_days[split_name],
                    "charged_hours_actual_lt_0": "1",
                    "charged_hours_actual_le_5": "2",
                    "charged_energy_actual_lt_0_mwh": "0.5",
                    "charged_energy_actual_le_5_mwh": "1.0",
                    "missed_negative_price_hours": "3",
                    "missed_low_price_hours": missed_low[split_name],
                    "negative_price_utilization": "0.1",
                    "low_price_utilization": low_util[split_name],
                }

            with patch.object(thesis_gap_module.thesis_core_eval, "_scenario", side_effect=scenarios):
                with patch.object(
                    thesis_gap_module.thesis_core_eval,
                    "_select_thesis_head_deployable",
                    return_value=(fake_selection("spread_threshold", "spread_threshold_eur_per_mwh", "5"), "quantile_conservative,spread_threshold"),
                ):
                    with patch.object(
                        thesis_gap_module.backtest_pipeline,
                        "_evaluate_strategy_parameter",
                        side_effect=fake_evaluate_strategy_parameter,
                    ):
                        result = run_thesis_gap_diagnosis(config)

            self.assertTrue(result.scenario_summary_table_path.exists())
            self.assertTrue(result.gap_table_path.exists())
            self.assertTrue(result.summary_json_path.exists())
            self.assertTrue(result.note_path.exists())
            self.assertEqual(result.scenario_count, 2)

            with result.gap_table_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertIn("profit_gap", rows[0])
            self.assertIn("primary_gap_driver", rows[0])

            payload = json.loads(result.summary_json_path.read_text(encoding="utf-8"))
            self.assertIn("recommendation", payload)
            self.assertTrue(payload["recommendation"]["focus"])


if __name__ == "__main__":
    unittest.main()
