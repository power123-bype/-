import io
import unittest
from contextlib import redirect_stderr, redirect_stdout

import tests  # noqa: F401

from power_trading_research.cli import main
from tests.helpers import create_temp_project, workspace_tempdir

COMMANDS = (
    'build-master-data',
    'audit-entsoe-coverage',
    'prepare-data',
    'build-features',
    'train-forecast',
    'run-backtest',
    'make-report-assets',
)


class CLISmokeTests(unittest.TestCase):
    def test_all_cli_commands_smoke(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)

            for command in COMMANDS:
                stdout = io.StringIO()
                stderr = io.StringIO()
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    exit_code = main([command, '--config', str(config_path)])

                self.assertEqual(exit_code, 0, msg=f'Command {command} failed: {stderr.getvalue()}')
                output = stdout.getvalue()
                self.assertIn(f'Command: {command}', output)
                self.assertIn('Next step:', output)

            processed_dir = temp_root / 'data' / 'processed'
            reports_dir = temp_root / 'reports'
            self.assertTrue((processed_dir / 'source_data' / 'opsd_dk1_baseline.csv').exists())
            self.assertTrue((processed_dir / 'audit' / 'entsoe_coverage_audit_2015_2025.csv').exists())
            self.assertTrue((processed_dir / 'audit' / 'entsoe_coverage_report.json').exists())
            self.assertTrue((processed_dir / 'audit' / 'entsoe_coverage_summary.md').exists())
            self.assertTrue((processed_dir / 'source_data' / 'entsoe_dk1_standardized.csv').exists())
            self.assertTrue((processed_dir / 'source_data' / 'dk1_master_dataset.csv').exists())
            self.assertTrue((processed_dir / 'source_data' / 'source_comparison.json').exists())
            self.assertTrue((processed_dir / 'modeling_table.csv').exists())
            self.assertTrue((processed_dir / 'splits' / 'test.csv').exists())
            self.assertTrue((processed_dir / 'features' / 'feature_table.csv').exists())
            self.assertTrue((processed_dir / 'features' / 'forecast_dataset.csv').exists())
            self.assertTrue((processed_dir / 'forecast' / 'train_forecast_summary.json').exists())
            self.assertTrue((processed_dir / 'forecast' / 'naive_24h' / 'predictions.csv').exists())
            self.assertTrue((processed_dir / 'forecast' / 'lightgbm_quantile' / 'metrics.json').exists())
            self.assertTrue((processed_dir / 'backtest' / 'strategy_summary.csv').exists())
            self.assertTrue((processed_dir / 'backtest' / 'risk_sensitivity.csv').exists())
            self.assertTrue((processed_dir / 'backtest' / 'battery_sensitivity.csv').exists())
            self.assertTrue((reports_dir / 'tables' / 'forecast_metrics_summary.csv').exists())
            self.assertTrue((reports_dir / 'tables' / 'strategy_backtest_summary.csv').exists())
            self.assertTrue((reports_dir / 'notes' / 'thesis_outline.md').exists())
            self.assertTrue((reports_dir / 'report_assets_summary.json').exists())

    def test_experiment_id_namespaces_downstream_outputs_only(self) -> None:
        with workspace_tempdir() as temp_root:
            config_path = create_temp_project(temp_root)

            for command in ('build-master-data', 'prepare-data', 'build-features', 'train-forecast'):
                stdout = io.StringIO()
                stderr = io.StringIO()
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    exit_code = main([command, '--config', str(config_path), '--experiment-id', 'daily-selector'])
                self.assertEqual(exit_code, 0, msg=f'Command {command} failed: {stderr.getvalue()}')

            downstream_commands = ('run-backtest', 'make-report-assets')
            for command in downstream_commands:
                stdout = io.StringIO()
                stderr = io.StringIO()
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    exit_code = main([command, '--config', str(config_path), '--experiment-id', 'daily-selector'])
                self.assertEqual(exit_code, 0, msg=f'Command {command} failed: {stderr.getvalue()}')
                self.assertIn('Experiment: daily-selector', stdout.getvalue())

            processed_dir = temp_root / 'data' / 'processed'
            reports_dir = temp_root / 'reports'
            self.assertTrue((processed_dir / 'forecast' / 'train_forecast_summary.json').exists())
            self.assertTrue((processed_dir / 'features' / 'forecast_dataset.csv').exists())
            self.assertTrue((processed_dir / 'experiments' / 'daily-selector' / 'backtest' / 'strategy_summary.csv').exists())
            self.assertTrue((reports_dir / 'experiments' / 'daily-selector' / 'tables' / 'strategy_backtest_summary.csv').exists())
            self.assertTrue((reports_dir / 'experiments' / 'daily-selector' / 'notes' / 'thesis_outline.md').exists())
            self.assertTrue((reports_dir / 'experiments' / 'daily-selector' / 'report_assets_summary.json').exists())
            self.assertFalse((processed_dir / 'backtest' / 'strategy_summary.csv').exists())
            self.assertFalse((reports_dir / 'tables' / 'strategy_backtest_summary.csv').exists())


if __name__ == '__main__':
    unittest.main()
