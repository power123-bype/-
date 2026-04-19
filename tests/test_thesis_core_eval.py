import csv
import json
import unittest
from unittest.mock import patch

import tests  # noqa: F401

from power_trading_research.analysis import run_thesis_core_eval
from power_trading_research.analysis import thesis_core_eval as thesis_core_eval_module
from power_trading_research.config import load_project_config
from power_trading_research.data import prepare_dataset
from power_trading_research.features import build_feature_dataset
from power_trading_research.forecast import train_forecast_models
from tests.helpers import create_temp_project, workspace_tempdir


class ThesisCoreEvalTests(unittest.TestCase):
    def test_run_thesis_core_eval_writes_summary_artifacts(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)
            config = load_project_config(config_path)
            prepare_dataset(config)
            build_feature_dataset(config)
            train_forecast_models(config)

            scenarios = [
                thesis_core_eval_module._scenario(
                    config,
                    "base_case",
                    "discharge_only + 15 EUR/MWh",
                    "discharge_only",
                    "manual",
                    15.0,
                ),
                thesis_core_eval_module._scenario(
                    config,
                    "conservative_case",
                    "both_side_throughput + 25 EUR/MWh",
                    "both_side_throughput",
                    "manual",
                    25.0,
                ),
            ]

            def fake_evaluate_strategy_parameter(*, split_name: str, config, **kwargs):
                if config.backtest.degradation_accounting_mode == "discharge_only":
                    profits = {
                        "validation": "120.0",
                        "test": "110.0",
                        "stress_test": "100.0",
                    }
                    degradation = {
                        "validation": "60.0",
                        "test": "55.0",
                        "stress_test": "50.0",
                    }
                else:
                    profits = {
                        "validation": "40.0",
                        "test": "30.0",
                        "stress_test": "20.0",
                    }
                    degradation = {
                        "validation": "20.0",
                        "test": "15.0",
                        "stress_test": "10.0",
                    }
                return {
                    "net_profit_after_degradation": profits[split_name],
                    "total_degradation_cost": degradation[split_name],
                    "throughput_mwh": "10.0",
                    "profit_per_traded_mwh": str(float(profits[split_name]) / 10.0),
                }

            def fake_selection(strategy_id: str, parameter_name: str, parameter_value: str) -> dict[str, str]:
                return {
                    "strategy_id": strategy_id,
                    "parameter_name": parameter_name,
                    "parameter_value": parameter_value,
                    "profit_per_traded_mwh": "1.0",
                }

            with patch.object(thesis_core_eval_module, "_build_scenarios", return_value=scenarios):
                with patch.object(
                    thesis_core_eval_module.backtest_pipeline,
                    "_evaluate_strategy_parameter",
                    side_effect=fake_evaluate_strategy_parameter,
                ):
                    with patch.object(
                        thesis_core_eval_module.backtest_pipeline,
                        "_select_quantile_parameter",
                        return_value=fake_selection("quantile_conservative", "risk_multiplier", "1.0"),
                    ):
                        with patch.object(
                            thesis_core_eval_module.backtest_pipeline,
                            "_select_spread_threshold_parameter",
                            return_value=fake_selection("spread_threshold", "spread_threshold_eur_per_mwh", "5"),
                        ):
                            with patch.object(
                                thesis_core_eval_module.backtest_pipeline,
                                "_select_cycle_spread_parameter",
                                return_value=fake_selection("cycle_spread_dispatch", "spread_threshold_eur_per_mwh", "5"),
                            ):
                                with patch.object(
                                    thesis_core_eval_module.backtest_pipeline,
                                    "_select_cvar_parameter",
                                    return_value=fake_selection("scenario_cvar_dispatch", "cvar_lambda", "1.0"),
                                ):
                                    with patch.object(
                                        thesis_core_eval_module.backtest_pipeline,
                                        "_select_price_band_parameter",
                                        return_value=fake_selection("price_band_dispatch", "price_band_margin_eur_per_mwh", "0"),
                                    ):
                                        with patch.object(
                                            thesis_core_eval_module.backtest_pipeline,
                                            "_select_opportunity_gated_parameter",
                                            return_value={
                                                **fake_selection("opportunity_gated_band_dispatch", "charge_opportunity_score_gate", "0.4"),
                                                "charge_opportunity_score_gate": "0.4",
                                                "sell_opportunity_score_gate": "0.5",
                                                "dispatch_power_scale": "1.0",
                                                "price_band_margin_eur_per_mwh": "0.0",
                                                "max_inventory_days": "2",
                                            },
                                        ):
                                            with patch.object(
                                                thesis_core_eval_module.backtest_pipeline,
                                                "_attach_regime_specific_opportunity_parameters",
                                                side_effect=lambda **kwargs: kwargs["global_selection"],
                                            ):
                                                with patch.object(
                                                    thesis_core_eval_module.backtest_pipeline,
                                                    "_select_deployable_strategy",
                                                    return_value=fake_selection("spread_threshold", "spread_threshold_eur_per_mwh", "5"),
                                                ):
                                                    result = run_thesis_core_eval(config)

            self.assertTrue(result.summary_table_path.exists())
            self.assertTrue(result.summary_json_path.exists())
            self.assertTrue(result.note_path.exists())
            self.assertEqual(result.scenario_count, 2)

            with result.summary_table_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertIn("scenario_id", rows[0])
            self.assertIn("selected_deployable_strategy", rows[0])
            self.assertIn("stress_test_net_profit_after_degradation", rows[0])

            payload = json.loads(result.summary_json_path.read_text(encoding="utf-8"))
            self.assertIn("recommendation", payload)
            self.assertEqual(payload["recommendation"]["recommended_scenario"], "base_case")


if __name__ == "__main__":
    unittest.main()
