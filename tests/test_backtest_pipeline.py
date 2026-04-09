import csv
import json
import unittest

import tests  # noqa: F401

from power_trading_research.backtest import run_backtest
from power_trading_research.config import load_project_config
from power_trading_research.data import prepare_dataset
from power_trading_research.features import build_feature_dataset
from power_trading_research.forecast import train_forecast_models
from tests.helpers import create_temp_project, workspace_tempdir


class BacktestPipelineTests(unittest.TestCase):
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
            self.assertEqual(result.dispatch_rows, 576)
            self.assertEqual(result.daily_rows, 24)
            self.assertEqual(result.summary_rows, 9)
            self.assertEqual(result.skipped_days, 0)

            with result.strategy_summary_path.open("r", encoding="utf-8", newline="") as handle:
                summary_rows = list(csv.DictReader(handle))
            self.assertEqual(len(summary_rows), 9)
            self.assertEqual({row["strategy_id"] for row in summary_rows}, {"oracle", "point_forecast", "quantile_conservative"})

            payload = json.loads(result.summary_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["market"], "DK_1")
            self.assertEqual(payload["daily_row_count"], 24)
            self.assertIsNotNone(payload["best_test_strategy"])


if __name__ == "__main__":
    unittest.main()