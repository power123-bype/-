import csv
import json
import unittest

import tests  # noqa: F401

from power_trading_research.backtest import run_backtest
from power_trading_research.backtest import pipeline as backtest_pipeline
from power_trading_research.config import load_project_config
from power_trading_research.config.models import BatterySpec
from power_trading_research.data import prepare_dataset
from power_trading_research.degradation import degradation_penalty, resolve_degradation_spec
from power_trading_research.features import build_feature_dataset
from power_trading_research.forecast import train_forecast_models
from tests.helpers import create_temp_project, workspace_tempdir


class BacktestPipelineTests(unittest.TestCase):
    @staticmethod
    def _state_value_rows(train_hours: int, validation_hours: int = 0, validation_actual: float = 999.0) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        total_hours = train_hours + validation_hours
        for hour_index in range(total_hours):
            split = "train" if hour_index < train_hours else "validation"
            actual = 20.0 if split == "train" else validation_actual
            date = f"2020-01-{hour_index // 24 + 1:02d}"
            hour = hour_index % 24
            rows.append(
                {
                    "dataset_split": split,
                    "date": date,
                    "hour": str(hour),
                    "utc_timestamp": f"{date}T{hour:02d}:00:00Z",
                    "cet_cest_timestamp": f"{date}T{hour + 1:02d}:00:00+01:00",
                    "actual": str(actual),
                    "point_prediction": str(actual),
                    "prediction_q10": str(actual - 10.0),
                    "prediction_q30": str(actual - 5.0),
                    "prediction_q50": str(actual),
                    "prediction_q70": str(actual + 5.0),
                    "prediction_q90": str(actual + 10.0),
                    "interval_lower_80": str(actual - 10.0),
                    "interval_upper_80": str(actual + 10.0),
                    "interval_lower_90": str(actual - 15.0),
                    "interval_upper_90": str(actual + 15.0),
                    "side_low_price_score": "0.0",
                    "side_negative_price_score": "0.0",
                    "side_profitable_cycle_score": "0.0",
                    "side_profitable_sell_score": "0.0",
                    "side_bottom3_score": "0.0",
                    "side_top3_score": "0.0",
                    "side_positive_spike_score": "0.0",
                    "side_negative_spike_score": "0.0",
                }
            )
        return rows

    def test_run_backtest_writes_dispatch_and_summary_artifacts(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)
            config = load_project_config(config_path)
            prepare_dataset(config)
            build_feature_dataset(config)
            train_forecast_models(config)

            result = run_backtest(config)

            self.assertTrue(result.hourly_dispatch_path.exists())
            self.assertTrue(result.daily_results_path.exists())
            self.assertTrue(result.strategy_summary_path.exists())
            self.assertTrue(result.risk_sensitivity_path.exists())
            self.assertTrue(result.battery_sensitivity_path.exists())
            self.assertTrue(result.summary_path.exists())
            self.assertGreater(result.dispatch_rows, 0)
            self.assertGreater(result.daily_rows, 0)
            self.assertGreaterEqual(result.summary_rows, 24)
            self.assertEqual(result.skipped_days, 0)

            with result.strategy_summary_path.open("r", encoding="utf-8", newline="") as handle:
                summary_rows = list(csv.DictReader(handle))
            self.assertEqual(
                {row["strategy_id"] for row in summary_rows},
                {
                    "oracle",
                    "point_forecast",
                    "quantile_conservative",
                    "spread_threshold",
                    "spread_capture_dispatch",
                    "cycle_spread_dispatch",
                    "scenario_cvar_dispatch",
                    "price_band_dispatch",
                    "opportunity_gated_band_dispatch",
                },
            )
            self.assertIn("traded_days", summary_rows[0])
            self.assertIn("throughput_mwh", summary_rows[0])
            self.assertIn("degradation_cost_share", summary_rows[0])
            self.assertIn("profit_per_traded_mwh", summary_rows[0])
            self.assertIn("charged_hours_actual_le_5", summary_rows[0])
            self.assertIn("missed_low_price_hours", summary_rows[0])
            self.assertIn("low_price_utilization", summary_rows[0])
            self.assertIn("opportunity_fallback_days", summary_rows[0])
            self.assertIn("charge_opportunity_score_gate", summary_rows[0])
            self.assertIn("sell_opportunity_score_gate", summary_rows[0])
            self.assertIn("dispatch_power_scale", summary_rows[0])
            self.assertIn("max_inventory_days", summary_rows[0])
            self.assertIn("regime_parameter_source", summary_rows[0])
            self.assertIn("degradation_accounting_mode", summary_rows[0])
            self.assertIn("degradation_cost_source", summary_rows[0])
            self.assertIn("resolved_degradation_cost_eur_per_mwh", summary_rows[0])
            self.assertIn("resolved_degradation_cost_per_cycle_eur", summary_rows[0])
            self.assertIn("resolved_degradation_cost_per_mwh_out_eur", summary_rows[0])

            with result.daily_results_path.open("r", encoding="utf-8", newline="") as handle:
                daily_rows = list(csv.DictReader(handle))
            self.assertIn("planning_horizon_hours", daily_rows[0])
            self.assertIn("execution_horizon_hours", daily_rows[0])
            self.assertIn("soc_start", daily_rows[0])
            self.assertIn("soc_end", daily_rows[0])
            self.assertIn("adaptive_risk_triggered", daily_rows[0])
            self.assertIn("actual_daily_spread", daily_rows[0])
            self.assertIn("opportunity_score_gate", daily_rows[0])
            self.assertIn("charge_opportunity_score_gate", daily_rows[0])
            self.assertIn("sell_opportunity_score_gate", daily_rows[0])
            self.assertIn("dispatch_power_scale", daily_rows[0])
            self.assertIn("max_inventory_days", daily_rows[0])
            self.assertIn("active_max_inventory_days", daily_rows[0])
            self.assertIn("inventory_episode_days", daily_rows[0])
            self.assertIn("inventory_age_limit_triggered", daily_rows[0])
            self.assertIn("opportunity_fallback_triggered", daily_rows[0])
            self.assertIn("degradation_accounting_mode", daily_rows[0])
            self.assertIn("degradation_cost_source", daily_rows[0])
            self.assertIn("resolved_degradation_cost_eur_per_mwh", daily_rows[0])
            self.assertIn("degradation_billed_energy_mwh", daily_rows[0])
            self.assertIn("charged_hours_actual_lt_0", daily_rows[0])
            self.assertIn("false_charge_hours_gt_10", daily_rows[0])
            self.assertIn("regime_parameter_source", daily_rows[0])
            self.assertIn("regime_bucket", daily_rows[0])

            payload = json.loads(result.summary_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["market"], "DK_1")
            self.assertGreater(payload["daily_row_count"], 0)
            self.assertIsNotNone(payload["best_test_strategy"])
            self.assertIn("selected_deployable_strategy", payload)
            self.assertNotEqual(payload["selected_deployable_strategy"], "oracle")
            self.assertIn("selected_parameter", payload)
            self.assertIn("spread_threshold_eur_per_mwh", payload["selected_parameter"])
            self.assertIn("max_inventory_days", payload["selected_parameter"])
            self.assertEqual(payload["degradation_accounting_mode"], "discharge_only")
            self.assertEqual(payload["degradation_cost_source"], "manual")
            self.assertIn("resolved_degradation_cost_eur_per_mwh", payload)
            self.assertIn("resolved_degradation_cost_per_cycle_eur", payload)
            self.assertIn("resolved_degradation_cost_per_mwh_out_eur", payload)
            self.assertEqual(payload["planning_horizon_hours"], 48)
            self.assertEqual(payload["execution_horizon_hours"], 24)
            self.assertIn(
                payload["selected_deployable_strategy"],
                {
                    "quantile_conservative",
                    "spread_threshold",
                    "spread_capture_dispatch",
                    "cycle_spread_dispatch",
                    "scenario_cvar_dispatch",
                    "price_band_dispatch",
                    "opportunity_gated_band_dispatch",
                },
            )
            self.assertIn("adaptive_interval_width_threshold", payload)
            self.assertIn("regime_thresholds", payload)
            self.assertIn("oracle_gap_decomposition", payload)
            opportunity_selection = payload["validation_selection"]["opportunity_gated_band_dispatch"]
            self.assertEqual(opportunity_selection["parameter_value"], opportunity_selection["charge_opportunity_score_gate"])
            validation_opportunity_row = next(
                row for row in summary_rows
                if row["split"] == "validation"
                and row["strategy_id"] == "opportunity_gated_band_dispatch"
                and row["parameter_value"] == opportunity_selection["parameter_value"]
                and row["charge_opportunity_score_gate"] == opportunity_selection["charge_opportunity_score_gate"]
                and row["sell_opportunity_score_gate"] == opportunity_selection["sell_opportunity_score_gate"]
                and row["price_band_margin_eur_per_mwh"] == opportunity_selection["price_band_margin_eur_per_mwh"]
                and row["dispatch_power_scale"] == opportunity_selection["dispatch_power_scale"]
            )
            self.assertEqual(
                validation_opportunity_row["net_profit_after_degradation"],
                opportunity_selection["net_profit_after_degradation"],
            )
            self.assertEqual(validation_opportunity_row["traded_days"], opportunity_selection["traded_days"])
            self.assertEqual(validation_opportunity_row["max_inventory_days"], opportunity_selection["max_inventory_days"])

    def test_degradation_penalty_respects_accounting_mode(self) -> None:
        self.assertEqual(degradation_penalty(0.5, 0.45, 25.0, "both_side_throughput"), 23.75)
        self.assertEqual(degradation_penalty(0.5, 0.45, 25.0, "discharge_only"), 11.25)

    def test_resolve_degradation_spec_supports_manual_and_capex_derived(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)
            config = load_project_config(config_path)

            manual_spec = resolve_degradation_spec(config.backtest, config.battery)
            self.assertEqual(manual_spec.accounting_mode, "discharge_only")
            self.assertEqual(manual_spec.cost_source, "manual")
            self.assertEqual(manual_spec.resolved_cost_eur_per_mwh, 15.0)

            capex_backtest = config.backtest.__class__(
                **{
                    **config.backtest.__dict__,
                    "degradation_cost_source": "capex_derived",
                }
            )
            capex_spec = resolve_degradation_spec(capex_backtest, config.battery)
            self.assertEqual(capex_spec.cost_source, "capex_derived")
            self.assertGreater(capex_spec.resolved_cost_eur_per_mwh, 0.0)

    def test_opportunity_gated_band_dispatch_uses_soft_gate_to_bias_prices(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )

        decision_buy_prices, decision_sell_prices = backtest_pipeline._build_opportunity_gated_band_decision_prices(
            point_prices=[5.0, 120.0, 100.0],
            q30_prices=[8.0, 12.0, 40.0],
            q50_prices=[6.0, 13.0, 42.0],
            q70_prices=[18.0, 95.0, 120.0],
            charge_opportunity_scores=[0.42, 0.1, 0.0],
            sell_opportunity_scores=[0.0, 0.42, 0.0],
            sell_bias_scores=[0.0, 0.42, 0.0],
            low_price_threshold=5.0,
            battery_spec=battery_spec,
            initial_soc_mwh=0.5,
            degradation_cost=25.0,
            spread_threshold=5.0,
            charge_gate=0.5,
            sell_gate=0.5,
            soft_gate_delta=0.15,
            margin=0.0,
            bias_scale=5.0,
        )

        self.assertLess(decision_buy_prices[0], 7.5)
        self.assertGreater(decision_sell_prices[1], 117.5)
        self.assertGreater(decision_buy_prices[1], 122.0)
        self.assertGreater(decision_sell_prices[2], 90.0)

    def test_opportunity_gated_band_dispatch_can_sell_initial_inventory(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )

        _, decision_sell_prices = backtest_pipeline._build_opportunity_gated_band_decision_prices(
            point_prices=[80.0, 40.0],
            q30_prices=[20.0, 50.0],
            q50_prices=[22.0, 52.0],
            q70_prices=[80.0, 40.0],
            charge_opportunity_scores=[0.0, 0.0],
            sell_opportunity_scores=[0.7, 0.0],
            sell_bias_scores=[0.7, 0.0],
            low_price_threshold=5.0,
            battery_spec=battery_spec,
            initial_soc_mwh=0.5,
            degradation_cost=25.0,
            spread_threshold=5.0,
            charge_gate=0.6,
            sell_gate=0.6,
            soft_gate_delta=0.1,
            margin=0.0,
            bias_scale=5.0,
        )

        self.assertGreater(decision_sell_prices[0], 70.0)

    def test_opportunity_gated_band_dispatch_blocks_soft_charge_without_future_sell_support(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )

        decision_buy_prices, decision_sell_prices = backtest_pipeline._build_opportunity_gated_band_decision_prices(
            point_prices=[10.0, 18.0, 16.0],
            q30_prices=[6.0, 14.0, 13.0],
            q50_prices=[7.0, 16.0, 14.0],
            q70_prices=[18.0, 19.0, 18.0],
            charge_opportunity_scores=[0.42, 0.0, 0.0],
            sell_opportunity_scores=[0.0, 0.2, 0.1],
            sell_bias_scores=[0.0, 0.2, 0.1],
            low_price_threshold=5.0,
            battery_spec=battery_spec,
            initial_soc_mwh=0.5,
            degradation_cost=25.0,
            spread_threshold=5.0,
            charge_gate=0.5,
            sell_gate=0.5,
            soft_gate_delta=0.15,
            margin=0.0,
            bias_scale=5.0,
        )

        self.assertGreater(decision_buy_prices[0], 1000.0)
        self.assertLess(decision_sell_prices[1], 20.0)

    def test_spread_capture_dispatch_biases_buy_side_more_than_sell_side(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )

        decision_buy_prices, decision_sell_prices = backtest_pipeline._build_spread_capture_decision_prices(
            point_prices=[20.0, 35.0, 55.0],
            charge_signal_scores=[0.8, 0.1, 0.0],
            sell_signal_scores=[0.0, 0.2, 0.9],
            battery_spec=battery_spec,
            initial_soc_mwh=0.5,
            degradation_cost=15.0,
            spread_threshold=5.0,
            bias_scale=5.0,
            degradation_accounting_mode="discharge_only",
        )

        self.assertLessEqual(decision_buy_prices[0], 18.5)
        self.assertGreater(decision_buy_prices[1], 30.0)
        self.assertGreater(decision_sell_prices[2], 52.5)
        self.assertLess(decision_sell_prices[2], 56.0)

    def test_opportunity_gated_band_keeps_cycle_filter_as_price_modifier(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )

        decision_buy_prices, _ = backtest_pipeline._build_opportunity_gated_band_decision_prices(
            point_prices=[8.0, 9.0, 9.5, 10.0],
            q30_prices=[1.0, 2.0, 3.0, 4.0],
            q50_prices=[2.0, 3.0, 4.0, 5.0],
            q70_prices=[10.0, 11.0, 11.5, 12.0],
            charge_opportunity_scores=[0.9, 0.8, 0.2, 0.0],
            sell_opportunity_scores=[0.0, 0.1, 0.1, 0.1],
            sell_bias_scores=[0.0, 0.1, 0.1, 0.1],
            low_price_threshold=5.0,
            battery_spec=battery_spec,
            initial_soc_mwh=0.5,
            degradation_cost=25.0,
            spread_threshold=5.0,
            charge_gate=0.6,
            sell_gate=0.6,
            soft_gate_delta=0.15,
            margin=0.0,
            bias_scale=5.0,
            regime_bucket="uncertain_stress",
        )

        self.assertLess(decision_buy_prices[0], 1000.0)
        self.assertLess(decision_buy_prices[1], 1000.0)

    def test_opportunity_gated_band_keeps_global_behavior_outside_uncertain_stress(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )

        decision_buy_prices, _ = backtest_pipeline._build_opportunity_gated_band_decision_prices(
            point_prices=[8.0, 9.0, 9.5, 10.0],
            q30_prices=[1.0, 2.0, 3.0, 4.0],
            q50_prices=[2.0, 3.0, 4.0, 5.0],
            q70_prices=[10.0, 11.0, 11.5, 12.0],
            charge_opportunity_scores=[0.9, 0.8, 0.2, 0.0],
            sell_opportunity_scores=[0.0, 0.1, 0.1, 0.1],
            sell_bias_scores=[0.0, 0.1, 0.1, 0.1],
            low_price_threshold=5.0,
            battery_spec=battery_spec,
            initial_soc_mwh=0.5,
            degradation_cost=25.0,
            spread_threshold=5.0,
            charge_gate=0.6,
            sell_gate=0.6,
            soft_gate_delta=0.15,
            margin=0.0,
            bias_scale=5.0,
            regime_bucket="negative_price_heavy",
        )

        self.assertLess(decision_buy_prices[0], 8.0)
        self.assertLess(decision_buy_prices[1], 9.0)

    def test_partial_inventory_does_not_soft_recharge_before_hard_sell_window(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )

        decision_buy_prices, decision_sell_prices = backtest_pipeline._build_opportunity_gated_band_decision_prices(
            point_prices=[26.35, 42.17, 85.53],
            q30_prices=[26.04, 39.85, 70.95],
            q50_prices=[26.32, 43.44, 80.91],
            q70_prices=[26.93, 45.83, 90.95],
            charge_opportunity_scores=[0.245, 0.0, 0.0],
            sell_opportunity_scores=[0.0, 1.0, 1.0],
            sell_bias_scores=[0.0, 1.0, 1.0],
            low_price_threshold=5.0,
            battery_spec=battery_spec,
            initial_soc_mwh=0.05,
            degradation_cost=25.0,
            spread_threshold=5.0,
            charge_gate=0.4,
            sell_gate=0.5,
            soft_gate_delta=0.15,
            margin=0.0,
            bias_scale=5.0,
            regime_bucket="negative_price_heavy",
        )

        self.assertGreater(decision_buy_prices[0], 1000.0)
        self.assertLess(decision_sell_prices[1], 45.0)

    def test_partial_inventory_can_recharge_on_hard_charge_signal(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )

        decision_buy_prices, _ = backtest_pipeline._build_opportunity_gated_band_decision_prices(
            point_prices=[-2.0, 42.17, 85.53],
            q30_prices=[-5.5, 39.85, 70.95],
            q50_prices=[-4.0, 43.44, 80.91],
            q70_prices=[-1.0, 45.83, 90.95],
            charge_opportunity_scores=[0.1, 0.0, 0.0],
            sell_opportunity_scores=[0.0, 1.0, 1.0],
            sell_bias_scores=[0.0, 1.0, 1.0],
            low_price_threshold=5.0,
            battery_spec=battery_spec,
            initial_soc_mwh=0.05,
            degradation_cost=25.0,
            spread_threshold=5.0,
            charge_gate=0.4,
            sell_gate=0.5,
            soft_gate_delta=0.15,
            margin=0.0,
            bias_scale=5.0,
            regime_bucket="negative_price_heavy",
        )

        self.assertLess(decision_buy_prices[0], 5.0)

    def test_inventory_age_exit_pressure_blocks_new_charge_only_after_limit(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )

        inactive_buy, inactive_sell, inactive_triggered = backtest_pipeline._apply_inventory_age_exit_pressure(
            decision_buy_prices=[5.0, 6.0, 4.0, 3.0],
            decision_sell_prices=[30.0, 32.0, 28.0, 26.0],
            battery_spec=battery_spec,
            initial_soc_mwh=0.8,
            execution_horizon_hours=2,
            degradation_cost=25.0,
            spread_threshold=5.0,
            margin=0.0,
            bias_scale=5.0,
            inventory_episode_days=1,
            max_inventory_days=2,
        )
        active_buy, active_sell, active_triggered = backtest_pipeline._apply_inventory_age_exit_pressure(
            decision_buy_prices=[5.0, 6.0, 4.0, 3.0],
            decision_sell_prices=[30.0, 32.0, 28.0, 26.0],
            battery_spec=battery_spec,
            initial_soc_mwh=0.8,
            execution_horizon_hours=2,
            degradation_cost=25.0,
            spread_threshold=5.0,
            margin=0.0,
            bias_scale=5.0,
            inventory_episode_days=2,
            max_inventory_days=2,
        )

        self.assertFalse(inactive_triggered)
        self.assertEqual(inactive_buy, [5.0, 6.0, 4.0, 3.0])
        self.assertEqual(inactive_sell, [30.0, 32.0, 28.0, 26.0])
        self.assertTrue(active_triggered)
        self.assertGreater(active_buy[0], 1000.0)
        self.assertGreater(active_buy[1], 1000.0)
        self.assertGreater(active_sell[0], 30.0)
        self.assertGreater(active_sell[1], 32.0)
        self.assertEqual(active_buy[2:], [4.0, 3.0])
        self.assertEqual(active_sell[2:], [28.0, 26.0])

    def test_profitable_sell_score_flows_into_opportunity_discharge_signal(self) -> None:
        signal_scores = backtest_pipeline._build_strategy_signal_scores(
            rows=[
                {
                    "side_low_price_score": "0.0",
                    "side_negative_price_score": "0.0",
                    "side_profitable_cycle_score": "0.0",
                    "side_profitable_sell_score": "0.8",
                    "side_bottom3_score": "0.0",
                    "side_top3_score": "0.0",
                    "side_positive_spike_score": "0.0",
                    "side_negative_spike_score": "0.0",
                }
            ],
            thresholds={
                "side_low_price_score": 0.5,
                "side_negative_price_score": 0.5,
                "side_profitable_cycle_score": 0.5,
                "side_profitable_sell_score": 0.5,
            },
        )

        self.assertEqual(signal_scores["charge_opportunity_scores"], [0.0])
        self.assertGreater(signal_scores["discharge_gate_scores"][0], 0.9)
        self.assertGreater(signal_scores["discharge_bias_scores"][0], 0.9)

    def test_cycle_aware_opportunity_does_not_hard_block_low_price_cycle_candidates(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )

        decision_buy_prices, _ = backtest_pipeline._build_opportunity_gated_band_decision_prices(
            point_prices=[4.0, 7.0, 8.0, 9.0],
            q30_prices=[1.0, 5.0, 6.0, 7.0],
            q50_prices=[3.0, 6.5, 7.5, 8.5],
            q70_prices=[5.0, 7.5, 8.5, 9.5],
            charge_opportunity_scores=[0.9, 0.1, 0.0, 0.0],
            sell_opportunity_scores=[0.0, 0.1, 0.1, 0.05],
            sell_bias_scores=[0.0, 0.1, 0.1, 0.05],
            low_price_threshold=5.0,
            battery_spec=battery_spec,
            initial_soc_mwh=0.5,
            degradation_cost=25.0,
            spread_threshold=5.0,
            charge_gate=0.6,
            sell_gate=0.6,
            soft_gate_delta=0.15,
            margin=0.0,
            bias_scale=5.0,
        )

        self.assertLess(decision_buy_prices[0], 1000.0)

    def test_cycle_metrics_add_tail_continuation_premium_when_tail_highs_dominate(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )

        flat_metrics = backtest_pipeline._build_opportunity_cycle_metrics(
            point_prices=[20.0, 22.0, 24.0, 26.0, 27.0],
            q30_prices=[18.0, 20.0, 22.0, 24.0, 25.0],
            q50_prices=[20.0, 22.0, 24.0, 26.0, 27.0],
            q70_prices=[21.0, 23.0, 25.0, 27.0, 28.0],
            charge_opportunity_scores=[0.6, 0.4, 0.2, 0.1, 0.0],
            sell_opportunity_scores=[0.0, 0.0, 0.2, 0.2, 0.2],
            sell_bias_scores=[0.0, 0.0, 0.2, 0.2, 0.2],
            low_price_threshold=5.0,
            battery_spec=battery_spec,
            degradation_cost=15.0,
            spread_threshold=5.0,
            charge_gate=0.6,
            sell_gate=0.6,
            soft_gate_delta=0.15,
            margin=0.0,
            bias_scale=5.0,
        )
        tail_metrics = backtest_pipeline._build_opportunity_cycle_metrics(
            point_prices=[20.0, 22.0, 24.0, 26.0, 27.0],
            q30_prices=[18.0, 20.0, 22.0, 24.0, 25.0],
            q50_prices=[20.0, 22.0, 24.0, 26.0, 27.0],
            q70_prices=[21.0, 23.0, 25.0, 38.0, 42.0],
            charge_opportunity_scores=[0.6, 0.4, 0.2, 0.1, 0.0],
            sell_opportunity_scores=[0.0, 0.0, 0.2, 0.2, 0.2],
            sell_bias_scores=[0.0, 0.0, 0.2, 0.2, 0.2],
            low_price_threshold=5.0,
            battery_spec=battery_spec,
            degradation_cost=15.0,
            spread_threshold=5.0,
            charge_gate=0.6,
            sell_gate=0.6,
            soft_gate_delta=0.15,
            margin=0.0,
            bias_scale=5.0,
        )

        self.assertGreater(tail_metrics["tail_continuation_premiums"][2], flat_metrics["tail_continuation_premiums"][2])
        self.assertGreater(tail_metrics["tail_continuation_premiums"][3], 0.0)

    def test_cycle_metrics_compare_sell_now_against_waiting_for_future_exit(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )

        immediate_peak_metrics = backtest_pipeline._build_opportunity_cycle_metrics(
            point_prices=[80.0, 50.0, 45.0],
            q30_prices=[76.0, 46.0, 41.0],
            q50_prices=[79.0, 49.0, 44.0],
            q70_prices=[82.0, 52.0, 47.0],
            charge_opportunity_scores=[0.0, 0.0, 0.0],
            sell_opportunity_scores=[0.8, 0.1, 0.1],
            sell_bias_scores=[0.8, 0.1, 0.1],
            low_price_threshold=5.0,
            battery_spec=battery_spec,
            degradation_cost=15.0,
            spread_threshold=5.0,
            charge_gate=0.6,
            sell_gate=0.6,
            soft_gate_delta=0.15,
            margin=0.0,
            bias_scale=5.0,
        )
        delayed_peak_metrics = backtest_pipeline._build_opportunity_cycle_metrics(
            point_prices=[45.0, 80.0, 82.0],
            q30_prices=[41.0, 76.0, 78.0],
            q50_prices=[44.0, 79.0, 81.0],
            q70_prices=[47.0, 83.0, 85.0],
            charge_opportunity_scores=[0.0, 0.0, 0.0],
            sell_opportunity_scores=[0.8, 0.7, 0.8],
            sell_bias_scores=[0.8, 0.7, 0.8],
            low_price_threshold=5.0,
            battery_spec=battery_spec,
            degradation_cost=15.0,
            spread_threshold=5.0,
            charge_gate=0.6,
            sell_gate=0.6,
            soft_gate_delta=0.15,
            margin=0.0,
            bias_scale=5.0,
        )

        self.assertGreater(immediate_peak_metrics["sell_now_advantages"][0], 0.6)
        self.assertLess(delayed_peak_metrics["sell_now_advantages"][0], immediate_peak_metrics["sell_now_advantages"][0])

    def test_terminal_soc_value_allows_cycle_dispatch_to_carry_inventory(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )
        rows = [
            {
                "dataset_split": "validation",
                "date": "2020-01-01",
                "hour": str(hour),
                "utc_timestamp": f"2020-01-01T{hour:02d}:00:00Z",
                "cet_cest_timestamp": f"2020-01-01T{hour + 1:02d}:00:00+01:00",
            }
            for hour in range(2)
        ]
        states = backtest_pipeline._build_state_grid(
            battery_spec.energy_capacity_mwh,
            backtest_pipeline._infer_resolution(battery_spec),
        )
        terminal_soc_values = {state: state * 100.0 for state in states}

        dispatch_rows, ending_soc = backtest_pipeline._optimize_dispatch_window(
            rows=rows,
            actual_prices=[0.0, 0.0],
            decision_buy_prices=[0.0, 0.0],
            decision_sell_prices=[-100.0, -100.0],
            battery_spec=battery_spec,
            initial_soc_mwh=0.5,
            execution_horizon_hours=1,
            planning_horizon_hours=2,
            strategy_id="opportunity_gated_band_dispatch",
            battery_label="base",
            risk_multiplier=1.0,
            spread_threshold=0.0,
            cvar_lambda=0.0,
            price_band_margin=0.0,
            opportunity_score_gate=0.0,
            market_zone="DK_1",
            degradation_cost=0.0,
            degradation_accounting_mode="discharge_only",
            parameter_name="charge_opportunity_score_gate",
            parameter_value=0.0,
            adaptive_triggered=False,
            terminal_soc_values=terminal_soc_values,
        )

        self.assertGreater(float(dispatch_rows[0]["charge"]), 0.0)
        self.assertGreater(ending_soc, battery_spec.initial_soc_mwh)

    def test_terminal_soc_monotonicity_postprocess_corrects_non_monotone_curve(self) -> None:
        corrected_values, correction_count = backtest_pipeline._enforce_terminal_value_monotonicity(
            {0.0: 0.0, 0.5: 10.0, 1.0: 8.0}
        )

        self.assertEqual(corrected_values, {0.0: 0.0, 0.5: 10.0, 1.0: 10.0})
        self.assertEqual(correction_count, 1)

    def test_oracle_continuation_values_are_normalized_to_zero_soc_reference(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=1.0,
            discharge_efficiency=1.0,
            initial_soc_mwh=0.0,
            terminal_soc_policy="equal_to_initial",
        )

        continuation_values = backtest_pipeline._compute_oracle_continuation_values(
            actual_prices=[100.0, 100.0],
            battery_spec=battery_spec,
            degradation_cost=0.0,
            degradation_accounting_mode="discharge_only",
            reference_soc_mwh=0.0,
        )

        self.assertAlmostEqual(continuation_values[0.0], 0.0)
        self.assertGreater(continuation_values[0.5], continuation_values[0.0])
        self.assertGreater(continuation_values[1.0], continuation_values[0.5])

    def test_marginal_soc_values_round_trip_to_terminal_curve(self) -> None:
        terminal_curve = {0.0: 0.0, 0.5: 12.0, 1.0: 20.0}

        marginal_values = backtest_pipeline._terminal_soc_values_to_marginals(terminal_curve)
        rebuilt_curve = backtest_pipeline._marginal_values_to_terminal_soc_values(
            marginal_values,
            reference_soc_mwh=0.0,
            reference_value=0.0,
        )

        self.assertEqual(marginal_values, {0.5: 12.0, 1.0: 8.0})
        self.assertEqual(rebuilt_curve, terminal_curve)

    def test_state_value_training_examples_skip_continuation_that_crosses_train_split(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=1.0,
            discharge_efficiency=1.0,
            initial_soc_mwh=0.0,
            terminal_soc_policy="equal_to_initial",
        )
        rows = self._state_value_rows(train_hours=72, validation_hours=48, validation_actual=1000.0)

        examples, diagnostics = backtest_pipeline._build_state_value_training_examples(
            rows=rows,
            battery_spec=battery_spec,
            planning_horizon_hours=48,
            continuation_horizon_hours=48,
            degradation_cost=0.0,
            degradation_accounting_mode="discharge_only",
        )

        self.assertEqual(examples, [])
        self.assertGreaterEqual(diagnostics["skipped_cross_split"], 1)

    def test_learned_terminal_resolver_falls_back_when_quality_gate_fails(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )
        q70_prices = [10.0, 50.0, 80.0, 70.0]
        expected_handcrafted = backtest_pipeline._build_terminal_soc_values(
            q70_prices=q70_prices,
            battery_spec=battery_spec,
            degradation_cost=15.0,
            spread_threshold=5.0,
            margin=0.0,
            degradation_accounting_mode="discharge_only",
        )

        resolved_values, diagnostics = backtest_pipeline._resolve_terminal_soc_values(
            q70_prices=q70_prices,
            battery_spec=battery_spec,
            degradation_cost=15.0,
            spread_threshold=5.0,
            margin=0.0,
            degradation_accounting_mode="discharge_only",
            state_value_context={"quality_passed": False, "fallback_reason": "low_oof_correlation"},
        )

        self.assertEqual(resolved_values, expected_handcrafted)
        self.assertEqual(diagnostics["source"], "handcrafted")
        self.assertEqual(diagnostics["fallback_reason"], "low_oof_correlation")

    def test_learned_terminal_curve_uses_existing_dp_to_carry_inventory(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )
        rows = [
            {
                "dataset_split": "validation",
                "date": "2020-01-01",
                "hour": str(hour),
                "utc_timestamp": f"2020-01-01T{hour:02d}:00:00Z",
                "cet_cest_timestamp": f"2020-01-01T{hour + 1:02d}:00:00+01:00",
            }
            for hour in range(2)
        ]
        states = backtest_pipeline._build_state_grid(
            battery_spec.energy_capacity_mwh,
            backtest_pipeline._infer_resolution(battery_spec),
        )
        learned_terminal_curve = {state: state * 100.0 for state in states}
        terminal_soc_values, diagnostics = backtest_pipeline._resolve_terminal_soc_values(
            q70_prices=[0.0, 0.0],
            battery_spec=battery_spec,
            degradation_cost=0.0,
            spread_threshold=0.0,
            margin=0.0,
            degradation_accounting_mode="discharge_only",
            state_value_context={"quality_passed": True, "terminal_soc_values": learned_terminal_curve},
        )

        dispatch_rows, ending_soc = backtest_pipeline._optimize_dispatch_window(
            rows=rows,
            actual_prices=[0.0, 0.0],
            decision_buy_prices=[0.0, 0.0],
            decision_sell_prices=[-100.0, -100.0],
            battery_spec=battery_spec,
            initial_soc_mwh=0.5,
            execution_horizon_hours=1,
            planning_horizon_hours=2,
            strategy_id="opportunity_gated_band_dispatch",
            battery_label="base",
            risk_multiplier=1.0,
            spread_threshold=0.0,
            cvar_lambda=0.0,
            price_band_margin=0.0,
            opportunity_score_gate=0.0,
            market_zone="DK_1",
            degradation_cost=0.0,
            degradation_accounting_mode="discharge_only",
            parameter_name="charge_opportunity_score_gate",
            parameter_value=0.0,
            adaptive_triggered=False,
            terminal_soc_values=terminal_soc_values,
        )

        self.assertEqual(diagnostics["source"], "learned")
        self.assertGreater(float(dispatch_rows[0]["charge"]), 0.0)
        self.assertGreater(ending_soc, battery_spec.initial_soc_mwh)

    def test_state_value_online_gate_failure_disables_learned_terminal_curve(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )
        q70_prices = [10.0, 50.0, 80.0, 70.0]
        context = backtest_pipeline.StateValueContext(
            enabled=True,
            quality_passed=True,
            source="handcrafted",
            fallback_reason="online_gate_failed",
            model=object(),
            online_gate_passed=False,
        )
        expected_handcrafted = backtest_pipeline._build_terminal_soc_values(
            q70_prices=q70_prices,
            battery_spec=battery_spec,
            degradation_cost=15.0,
            spread_threshold=5.0,
            margin=0.0,
            degradation_accounting_mode="discharge_only",
        )

        resolved_values, diagnostics = backtest_pipeline._resolve_terminal_soc_values(
            q70_prices=q70_prices,
            battery_spec=battery_spec,
            degradation_cost=15.0,
            spread_threshold=5.0,
            margin=0.0,
            degradation_accounting_mode="discharge_only",
            state_value_context=context,
        )

        self.assertEqual(resolved_values, expected_handcrafted)
        self.assertEqual(diagnostics["source"], "handcrafted")
        self.assertEqual(diagnostics["fallback_reason"], "online_gate_failed")

    def test_forecast_dispatch_day_metrics_capture_rank_and_extreme_hits(self) -> None:
        rows = []
        for hour in range(24):
            price = float(hour)
            rows.append(
                {
                    "dataset_split": "validation",
                    "date": "2020-01-01",
                    "hour": str(hour),
                    "utc_timestamp": f"2020-01-01T{hour:02d}:00:00Z",
                    "cet_cest_timestamp": f"2020-01-01T{hour + 1:02d}:00:00+01:00",
                    "actual": str(price),
                    "point_prediction": str(price),
                    "prediction_q30": str(price),
                    "prediction_q70": str(price),
                    "interval_lower_80": str(price - 1.0),
                    "interval_upper_80": str(price + 1.0),
                    "side_negative_price_score": "0.0",
                    "side_low_price_score": "0.0",
                    "side_profitable_cycle_score": "0.5",
                    "side_profitable_sell_score": "0.5",
                }
            )

        with workspace_tempdir() as temp_root:
            metric_row = backtest_pipeline._build_daily_forecast_metric_row(
                "validation",
                "2020-01-01",
                rows,
                {
                    "side_negative_price_score": 0.5,
                    "side_low_price_score": 0.5,
                },
                load_project_config(create_temp_project(temp_root)),
            )

        self.assertEqual(metric_row["top1_hit"], "1")
        self.assertEqual(metric_row["bottom1_hit"], "1")
        self.assertAlmostEqual(float(metric_row["daily_rank_correlation"]), 1.0)
        self.assertAlmostEqual(float(metric_row["spread_capture_ratio"]), 1.0)

    def test_forecast_dispatch_bucket_audit_groups_without_public_schema(self) -> None:
        bucket_rows = backtest_pipeline._build_forecast_dispatch_bucket_audit_rows(
            [
                {
                    "split": "validation",
                    "regime_bucket": "normal",
                    "fallback_used": "1",
                    "carry_used": "0",
                    "missed_spread_opportunity": "1",
                    "forecast_quality_bucket": "low",
                    "daily_profit": "-1.0",
                    "traded": "0",
                    "throughput_mwh": "0",
                    "daily_rank_correlation": "0.1",
                    "spread_capture_ratio": "0.2",
                    "interval_width_mean": "10",
                    "average_hold_hours_proxy": "0",
                    "profitable_cycle_score_mean": "0.2",
                    "profitable_sell_score_mean": "0.3",
                    "low_score_mean": "0.4",
                    "negative_score_mean": "0.5",
                }
            ]
        )

        self.assertEqual(bucket_rows[0]["day_count"], "1")
        self.assertEqual(bucket_rows[0]["forecast_quality_bucket"], "low")
        self.assertIn("mean_daily_profit", bucket_rows[0])

    def test_learned_vs_handcrafted_audit_skips_without_state_context(self) -> None:
        with workspace_tempdir() as temp_root:
            config = load_project_config(create_temp_project(temp_root), experiment_id="daily-selector")
            rows = backtest_pipeline._build_forecast_dispatch_learned_vs_handcrafted_rows(
                split_market={},
                forecast_metrics={},
                config=config,
                regime_context=None,
                state_value_context=None,
                spread_selection={},
                opportunity_selection={},
                adaptive_interval_width_threshold=0.0,
                side_signal_thresholds={},
                degradation_cost=0.0,
                degradation_accounting_mode="discharge_only",
            )

        self.assertEqual(rows[0]["status"], "skipped")
        self.assertIn("quality", rows[0]["reason"])

    def test_forecast_dispatch_audit_note_contains_required_sections(self) -> None:
        note = backtest_pipeline._build_forecast_dispatch_audit_note(
            day_rows=[],
            bucket_rows=[],
            learned_rows=[],
            state_value_context=None,
        )

        self.assertIn("Forecast Pattern", note)
        self.assertIn("Learned Terminal Failure", note)
        self.assertIn("Next Recommendation", note)

    def test_bottom3_rank_alone_does_not_unlock_charge_opportunity(self) -> None:
        signal_scores = backtest_pipeline._build_strategy_signal_scores(
            rows=[
                {
                    "side_low_price_score": "0.02",
                    "side_negative_price_score": "0.0",
                    "side_profitable_cycle_score": "0.0",
                    "side_profitable_sell_score": "0.0",
                    "side_bottom3_score": "0.9",
                    "side_top3_score": "0.0",
                    "side_positive_spike_score": "0.0",
                    "side_negative_spike_score": "0.0",
                }
            ],
            thresholds={
                "side_low_price_score": 0.5,
                "side_negative_price_score": 0.5,
                "side_profitable_cycle_score": 0.5,
                "side_profitable_sell_score": 0.5,
            },
        )

        self.assertLess(signal_scores["charge_opportunity_scores"][0], 0.5)

    def test_fallback_trigger_detects_low_price_trap_window(self) -> None:
        triggered = backtest_pipeline._should_fallback_to_spread_threshold(
            point_prices=[20.0, 18.0, 12.0, 10.0, 22.0, 25.0],
            q30_prices=[4.0, 3.5, 2.0, 6.0, 18.0, 20.0],
            charge_opportunity_scores=[0.8, 0.9, 0.7, 0.65, 0.1, 0.0],
            sell_opportunity_scores=[0.0, 0.0, 0.1, 0.0, 0.2, 0.1],
            charge_gate=0.6,
            sell_gate=0.6,
            low_price_threshold=5.0,
            required_cycle_margin=5.0,
            execution_horizon_hours=6,
        )
        not_triggered = backtest_pipeline._should_fallback_to_spread_threshold(
            point_prices=[10.0, 18.0, 35.0, 55.0, 60.0, 58.0],
            q30_prices=[2.0, 3.0, 10.0, 25.0, 35.0, 30.0],
            charge_opportunity_scores=[0.8, 0.75, 0.2, 0.0, 0.0, 0.0],
            sell_opportunity_scores=[0.0, 0.0, 0.65, 0.8, 0.85, 0.7],
            charge_gate=0.6,
            sell_gate=0.6,
            low_price_threshold=5.0,
            required_cycle_margin=5.0,
            execution_horizon_hours=6,
        )

        self.assertTrue(triggered)
        self.assertFalse(not_triggered)

    def test_fallback_trigger_detects_thin_cycle_margin_even_with_sell_windows(self) -> None:
        triggered = backtest_pipeline._should_fallback_to_spread_threshold(
            point_prices=[21.0, 19.0, 18.0, 22.0, 23.0, 24.0],
            q30_prices=[4.0, 3.0, 4.5, 19.0, 20.0, 21.0],
            charge_opportunity_scores=[0.8, 0.75, 0.7, 0.0, 0.0, 0.0],
            sell_opportunity_scores=[0.0, 0.0, 0.0, 0.65, 0.75, 0.8],
            charge_gate=0.6,
            sell_gate=0.6,
            low_price_threshold=5.0,
            required_cycle_margin=8.0,
            execution_horizon_hours=6,
        )
        not_triggered = backtest_pipeline._should_fallback_to_spread_threshold(
            point_prices=[21.0, 18.0, 16.0, 29.0, 34.0, 36.0],
            q30_prices=[4.0, 3.0, 4.5, 20.0, 24.0, 26.0],
            charge_opportunity_scores=[0.8, 0.75, 0.7, 0.0, 0.0, 0.0],
            sell_opportunity_scores=[0.0, 0.0, 0.0, 0.65, 0.75, 0.8],
            charge_gate=0.6,
            sell_gate=0.6,
            low_price_threshold=5.0,
            required_cycle_margin=8.0,
            execution_horizon_hours=6,
        )

        self.assertTrue(triggered)
        self.assertFalse(not_triggered)

    def test_uncertain_stress_guardrail_does_not_loosen_global_opportunity_parameters(self) -> None:
        guarded = backtest_pipeline._apply_opportunity_regime_guardrails(
            regime_bucket="uncertain_stress",
            charge_gate=0.4,
            sell_gate=0.4,
            margin=0.0,
            dispatch_power_scale=1.0,
            max_inventory_days=0,
            base_charge_gate=0.6,
            base_sell_gate=0.5,
            base_margin=5.0,
            base_dispatch_power_scale=0.75,
            base_max_inventory_days=2,
        )
        passthrough = backtest_pipeline._apply_opportunity_regime_guardrails(
            regime_bucket="negative_price_heavy",
            charge_gate=0.4,
            sell_gate=0.4,
            margin=0.0,
            dispatch_power_scale=1.0,
            max_inventory_days=0,
            base_charge_gate=0.6,
            base_sell_gate=0.5,
            base_margin=5.0,
            base_dispatch_power_scale=0.75,
            base_max_inventory_days=2,
        )
        stricter_when_global_unbounded = backtest_pipeline._apply_opportunity_regime_guardrails(
            regime_bucket="uncertain_stress",
            charge_gate=0.7,
            sell_gate=0.7,
            margin=10.0,
            dispatch_power_scale=0.5,
            max_inventory_days=2,
            base_charge_gate=0.6,
            base_sell_gate=0.5,
            base_margin=5.0,
            base_dispatch_power_scale=0.75,
            base_max_inventory_days=0,
        )

        self.assertEqual(guarded, (0.6, 0.5, 5.0, 0.75, 2))
        self.assertEqual(passthrough, (0.4, 0.4, 0.0, 1.0, 0))
        self.assertEqual(stricter_when_global_unbounded, (0.7, 0.7, 10.0, 0.5, 2))

    def test_cycle_spread_dispatch_biases_toward_profitable_charge_and_sell_windows(self) -> None:
        battery_spec = BatterySpec(
            energy_capacity_mwh=1.0,
            power_capacity_mw=0.5,
            charge_efficiency=0.95,
            discharge_efficiency=0.95,
            initial_soc_mwh=0.5,
            terminal_soc_policy="equal_to_initial",
        )

        decision_buy_prices, decision_sell_prices = backtest_pipeline._build_cycle_spread_decision_prices(
            point_prices=[15.0, 100.0, 90.0],
            charge_cycle_scores=[1.0, 0.0, 0.0],
            discharge_cycle_scores=[0.0, 1.0, 0.0],
            battery_spec=battery_spec,
            initial_soc_mwh=0.5,
            degradation_cost=25.0,
            spread_threshold=5.0,
            bias_scale=5.0,
        )

        self.assertLessEqual(decision_buy_prices[0], 12.5)
        self.assertGreater(decision_sell_prices[1], 52.5)
        self.assertGreater(decision_buy_prices[1], 100.0)


if __name__ == "__main__":
    unittest.main()
