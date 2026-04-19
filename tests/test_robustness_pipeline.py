import json
import unittest
from datetime import date

import tests  # noqa: F401

from power_trading_research.config import SplitSpec, TimeWindow, load_project_config
from power_trading_research.backtest import run_backtest
from power_trading_research.data import prepare_dataset
from power_trading_research.features import build_feature_dataset
from power_trading_research.forecast import train_forecast_models
from power_trading_research.robustness import build_rolling_robustness_folds, run_rolling_robustness
from tests.helpers import create_temp_project, workspace_tempdir


class RobustnessPipelineTests(unittest.TestCase):
    def test_build_rolling_robustness_folds_creates_expanding_windows(self) -> None:
        split = SplitSpec(
            train=TimeWindow(start=date(2015, 1, 1), end=date(2018, 12, 31)),
            validation=TimeWindow(start=date(2019, 1, 1), end=date(2019, 6, 30)),
            test=TimeWindow(start=date(2019, 7, 1), end=date(2019, 12, 31)),
            stress_test=TimeWindow(start=date(2020, 1, 1), end=date(2020, 6, 30)),
        )

        folds = build_rolling_robustness_folds(split, max_folds=3)

        self.assertEqual(len(folds), 3)
        self.assertEqual(folds[0].fold_id, "fold_01")
        self.assertEqual(folds[-1].split.validation.start.isoformat(), "2019-01-01")
        self.assertEqual(folds[-1].split.test.start.isoformat(), "2019-07-01")
        self.assertEqual(folds[-1].split.stress_test.start.isoformat(), "2020-01-01")
        self.assertEqual(folds[0].split.train.start.isoformat(), "2015-01-01")
        self.assertLess(folds[0].split.train.end, folds[-1].split.train.end)

    def test_run_rolling_robustness_writes_summary_artifacts(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)
            config = load_project_config(config_path)
            prepare_dataset(config)
            build_feature_dataset(config)
            train_forecast_models(config)
            run_backtest(config)

            result = run_rolling_robustness(config, max_folds=2)

            self.assertTrue(result.fold_results_path.exists())
            self.assertTrue(result.summary_path.exists())
            self.assertTrue(result.note_path.exists())
            self.assertIsNotNone(result.significance_results_path)
            self.assertIsNotNone(result.significance_summary_path)
            self.assertIsNotNone(result.significance_note_path)
            self.assertTrue(result.significance_results_path.exists())
            self.assertTrue(result.significance_summary_path.exists())
            self.assertTrue(result.significance_note_path.exists())
            self.assertGreaterEqual(result.fold_count, 1)

            payload = json.loads(result.summary_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["market"], "DK_1")
            self.assertGreaterEqual(payload["fold_count"], 1)
            self.assertIn("test_outperformance_rate_vs_spread_threshold", payload)
            self.assertIn("fold_results", payload)
            self.assertIn("selected_strategy_counts", payload)
            self.assertIn("selected_regime_specific_day_share", payload)
            self.assertIn("test_regime_delta_summary", payload)

            significance_payload = json.loads(result.significance_summary_path.read_text(encoding="utf-8"))
            self.assertEqual(significance_payload["market"], "DK_1")
            self.assertIn("selected_deployable_strategy", significance_payload)
            self.assertTrue(significance_payload["comparisons"])


if __name__ == "__main__":
    unittest.main()
