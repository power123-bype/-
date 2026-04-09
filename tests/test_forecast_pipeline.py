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
            self.assertIn(by_model["lightgbm_point"].backend, {"fallback_linear_regression", "lightgbm_regression"})
            self.assertIn(by_model["lightgbm_quantile"].backend, {"fallback_residual_quantile", "lightgbm_quantile"})

            for model_id, model_result in by_model.items():
                self.assertTrue(model_result.prediction_file.exists(), msg=model_id)
                self.assertTrue(model_result.metrics_file.exists(), msg=model_id)
                self.assertGreater(model_result.row_count, 0, msg=model_id)

            quantile_metrics = json.loads(by_model["lightgbm_quantile"].metrics_file.read_text(encoding="utf-8"))
            self.assertIn("pinball_loss", quantile_metrics["split_metrics"]["validation"])
            self.assertIsNotNone(quantile_metrics["split_metrics"]["validation"]["pinball_loss"])

            point_metrics = json.loads(by_model["linear_baseline"].metrics_file.read_text(encoding="utf-8"))
            self.assertIsNotNone(point_metrics["split_metrics"]["test"]["mae"])
            self.assertIsNone(point_metrics["split_metrics"]["test"]["pinball_loss"])


if __name__ == "__main__":
    unittest.main()
