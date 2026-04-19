import csv
import json
import unittest

import tests  # noqa: F401

from power_trading_research.config import load_project_config
from power_trading_research.data import prepare_dataset
from power_trading_research.features import build_feature_dataset
from power_trading_research.forecast import train_forecast_models
from tests.helpers import create_temp_project, workspace_tempdir


class ForecastPipelineTests(unittest.TestCase):
    def test_train_forecast_models_writes_artifacts_for_all_fixed_model_ids(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)
            config = load_project_config(config_path)
            prepare_dataset(config)
            build_feature_dataset(config)

            result = train_forecast_models(config)

            self.assertTrue(result.summary_path.exists())
            self.assertIn("target_lag_24h", result.feature_columns)
            self.assertIn("target_lag_168h", result.feature_columns)
            self.assertEqual(len(result.model_results), 5)

            by_model = {item.model_id: item for item in result.model_results}
            self.assertIn(
                by_model["lightgbm_point"].backend,
                {"fallback_linear_regression", "lightgbm_regression", "lightgbm_regression_blend"},
            )
            self.assertIn(by_model["lightgbm_quantile"].backend, {"fallback_residual_quantile", "lightgbm_quantile"})

            for model_id, model_result in by_model.items():
                self.assertTrue(model_result.prediction_file.exists(), msg=model_id)
                self.assertTrue(model_result.metrics_file.exists(), msg=model_id)
                self.assertGreater(model_result.row_count, 0, msg=model_id)

            quantile_metrics = json.loads(by_model["lightgbm_quantile"].metrics_file.read_text(encoding="utf-8"))
            self.assertIn("pinball_loss", quantile_metrics["split_metrics"]["validation"])
            self.assertIsNotNone(quantile_metrics["split_metrics"]["validation"]["pinball_loss"])
            self.assertIn("daily_top3_hit_rate", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("daily_rank_corr_mean", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("daily_top1_hit_rate", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("daily_spread_sign_accuracy", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("daily_spread_capture_ratio", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("coverage_80", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("coverage_90", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("interval_width_mean", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("negative_price_precision", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("negative_price_f1", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("low_price_precision", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("low_price_f1", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("negative_price_hour_share", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("low_price_hour_share", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("profitable_cycle_precision", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("profitable_cycle_recall", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("profitable_cycle_pr_auc", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("profitable_cycle_brier_score", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("profitable_sell_precision", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("profitable_sell_recall", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("profitable_sell_pr_auc", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("profitable_sell_brier_score", quantile_metrics["split_metrics"]["validation"])
            self.assertIn("net_profit_after_degradation", quantile_metrics["split_metrics"]["validation"])

            point_metrics = json.loads(by_model["linear_baseline"].metrics_file.read_text(encoding="utf-8"))
            self.assertIsNotNone(point_metrics["split_metrics"]["test"]["mae"])
            self.assertIsNone(point_metrics["split_metrics"]["test"]["pinball_loss"])
            self.assertIn("daily_spread_mae", point_metrics["split_metrics"]["test"])
            self.assertIn("positive_spike_precision", point_metrics["split_metrics"]["test"])

            summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
            point_summary = next(item for item in summary["models"] if item["model_id"] == "lightgbm_point")
            quantile_summary = next(item for item in summary["models"] if item["model_id"] == "lightgbm_quantile")
            self.assertIn("selected_params", point_summary)
            self.assertIn("candidate_runs", point_summary)
            self.assertIn("best_iteration", quantile_summary)
            self.assertIn("side_models", summary)
            self.assertIn("side_feature_columns", summary)
            self.assertIn("conformal_calibration", quantile_summary)
            self.assertEqual(point_summary["selection_metric"], "net_profit_after_degradation")
            if point_summary["backend"] != "fallback_linear_regression":
                self.assertIn("regime_router", point_summary)
            if quantile_summary["backend"] != "fallback_residual_quantile":
                self.assertIn("regime_router", quantile_summary)
            self.assertIn("decision_threshold", summary["side_models"]["side_negative_price_score"])
            self.assertIn("decision_threshold", summary["side_models"]["side_low_price_score"])
            self.assertIn("decision_threshold", summary["side_models"]["side_profitable_cycle_score"])
            self.assertIn("decision_threshold", summary["side_models"]["side_profitable_sell_score"])
            self.assertEqual(summary["side_models"]["side_profitable_cycle_score"]["selection_objective"], "f0_5")
            self.assertEqual(summary["side_models"]["side_profitable_sell_score"]["selection_objective"], "f0_5")
            self.assertLessEqual(summary["side_models"]["side_low_price_score"]["decision_threshold"], 0.5)
            self.assertLessEqual(summary["side_models"]["side_negative_price_score"]["decision_threshold"], 0.5)

            with by_model["lightgbm_quantile"].prediction_file.open("r", encoding="utf-8", newline="") as handle:
                first_row = next(csv.DictReader(handle))
            self.assertLessEqual(float(first_row["prediction_q10"]), float(first_row["prediction_q50"]))
            self.assertLessEqual(float(first_row["prediction_q50"]), float(first_row["prediction_q90"]))
            self.assertIn("prediction_q30", first_row)
            self.assertIn("prediction_q70", first_row)
            self.assertIn("interval_lower_80", first_row)
            self.assertIn("interval_upper_90", first_row)

            with by_model["lightgbm_point"].prediction_file.open("r", encoding="utf-8", newline="") as handle:
                point_row = next(csv.DictReader(handle))
            self.assertIn("side_top3_score", point_row)
            self.assertIn("prediction_source", point_row)
            if by_model["lightgbm_point"].backend != "fallback_linear_regression":
                self.assertIn("regime_score", point_row)
                self.assertIn("regime_route_flag", point_row)
            self.assertIn("side_negative_price_score", point_row)
            self.assertIn("side_low_price_score", point_row)
            self.assertIn("side_profitable_cycle_score", point_row)
            self.assertIn("side_profitable_sell_score", point_row)


if __name__ == "__main__":
    unittest.main()
