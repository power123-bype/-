from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .analysis import (
    build_report_asset_manifest,
    generate_report_assets,
    run_thesis_core_eval,
    run_thesis_gap_diagnosis,
)
from .backtest import build_strategy_manifest, run_backtest, validate_backtest_spec
from .config import load_project_config, validate_config_paths
from .data import build_master_dataset, prepare_dataset, run_entsoe_coverage_audit
from .degradation import degradation_label, resolve_degradation_spec
from .features import build_feature_dataset, default_feature_registry, validate_feature_registry
from .forecast import build_forecast_layouts, train_forecast_models, validate_forecast_spec
from .optimization import build_dispatch_schema, validate_battery_spec
from .robustness import run_rolling_robustness

DEFAULT_CONFIG_PATH = Path('configs/project.toml')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='power-trading-research',
        description='CLI for the power trading research pipeline.',
    )
    subparsers = parser.add_subparsers(dest='command', required=True)

    for command_name, help_text in (
        ('build-master-data', 'Build OPSD baseline, ENTSOE standardized data, and the final DK1 master dataset.'),
        ('audit-entsoe-coverage', 'Audit ENTSOE DK1 coverage for the thesis-required columns over 2015-2025.'),
        ('prepare-data', 'Prepare the DK1 market table and split files.'),
        ('build-features', 'Build leakage-safe forecasting features from prepared data.'),
        ('train-forecast', 'Train the fixed forecasting model set.'),
        ('run-backtest', 'Run daily battery arbitrage backtests.'),
        ('run-degradation-sensitivity', 'Run degradation-accounting sensitivity comparisons.'),
        ('run-thesis-core-eval', 'Run a lightweight thesis-stage core comparison without giant backtest artifacts.'),
        ('run-thesis-gap-diagnosis', 'Diagnose the remaining gap between thesis base case and upper bound.'),
        ('run-robustness', 'Run rolling-origin robustness checks across multiple unseen windows.'),
        ('make-report-assets', 'Generate report tables and narrative notes.'),
    ):
        subparser = subparsers.add_parser(command_name, help=help_text)
        subparser.add_argument('--config', default=str(DEFAULT_CONFIG_PATH), help='Path to the TOML config file.')
        subparser.add_argument(
            '--experiment-id',
            default='',
            help='Optional experiment namespace for downstream outputs only.',
        )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_project_config(args.config, experiment_id=args.experiment_id)
    except Exception as exc:  # pragma: no cover - defensive CLI boundary
        print(f'Failed to load config: {exc}', file=sys.stderr)
        return 2

    handlers = {
        'build-master-data': _handle_build_master_data,
        'audit-entsoe-coverage': _handle_audit_entsoe_coverage,
        'prepare-data': _handle_prepare_data,
        'build-features': _handle_build_features,
        'train-forecast': _handle_train_forecast,
        'run-backtest': _handle_run_backtest,
        'run-degradation-sensitivity': _handle_run_degradation_sensitivity,
        'run-thesis-core-eval': _handle_run_thesis_core_eval,
        'run-thesis-gap-diagnosis': _handle_run_thesis_gap_diagnosis,
        'run-robustness': _handle_run_robustness,
        'make-report-assets': _handle_make_report_assets,
    }

    lines, issues = handlers[args.command](config)
    stream = sys.stderr if issues else sys.stdout
    print('\n'.join(lines), file=stream)
    return 1 if issues else 0


def console_build_master_data() -> None:
    raise SystemExit(main(['build-master-data', *sys.argv[1:]]))


def console_audit_entsoe_coverage() -> None:
    raise SystemExit(main(['audit-entsoe-coverage', *sys.argv[1:]]))


def console_prepare_data() -> None:
    raise SystemExit(main(['prepare-data', *sys.argv[1:]]))


def console_build_features() -> None:
    raise SystemExit(main(['build-features', *sys.argv[1:]]))


def console_train_forecast() -> None:
    raise SystemExit(main(['train-forecast', *sys.argv[1:]]))


def console_run_backtest() -> None:
    raise SystemExit(main(['run-backtest', *sys.argv[1:]]))


def console_run_degradation_sensitivity() -> None:
    raise SystemExit(main(['run-degradation-sensitivity', *sys.argv[1:]]))


def console_run_thesis_core_eval() -> None:
    raise SystemExit(main(['run-thesis-core-eval', *sys.argv[1:]]))


def console_run_thesis_gap_diagnosis() -> None:
    raise SystemExit(main(['run-thesis-gap-diagnosis', *sys.argv[1:]]))


def console_run_robustness() -> None:
    raise SystemExit(main(['run-robustness', *sys.argv[1:]]))


def console_make_report_assets() -> None:
    raise SystemExit(main(['make-report-assets', *sys.argv[1:]]))


def _handle_build_master_data(config):
    issues = validate_config_paths(config)
    lines = _header_lines('build-master-data', config)
    lines.append(f'OPSD source path: {config.data_sources.opsd_file}')
    lines.append(f'Master dataset path: {config.data_sources.master_dataset_file}')
    entsoe_mode = 'fixture' if config.data_sources.entsoe.fixture_file is not None else ('enabled' if config.data_sources.entsoe.enabled else 'disabled')
    lines.append(f'ENTSOE mode: {entsoe_mode}')
    if not config.data_sources.opsd_file.exists():
        issues.append(f'Missing OPSD source file: {config.data_sources.opsd_file}')
        lines.append('Build-master-data failed: OPSD source CSV is missing.')
        lines.append('Next step: place the OPSD source file into the configured path and rerun build-master-data.')
        return lines, issues

    try:
        result = build_master_dataset(config)
    except Exception as exc:
        issues.append(str(exc))
        lines.append(f'Build-master-data failed: {exc}')
        lines.append('Next step: fix the ENTSOE access, fixture, or source mapping and rerun build-master-data.')
        return lines, issues

    lines.append(f'OPSD baseline: {result.opsd_baseline_path}')
    lines.append(f'ENTSOE standardized: {result.entsoe_standardized_path}')
    lines.append(f'Master dataset: {result.master_dataset_path}')
    lines.append(f'Comparison report: {result.comparison_report_path}')
    lines.append(f'Summary file: {result.summary_path}')
    lines.append(
        f'Generated rows: opsd={result.opsd_row_count}, entsoe={result.entsoe_row_count}, master={result.master_row_count}'
    )
    lines.append('Next step: run prepare-data to validate and split the final DK1 master dataset.')
    return lines, issues


def _handle_audit_entsoe_coverage(config):
    issues = validate_config_paths(config)
    lines = _header_lines('audit-entsoe-coverage', config)
    lines.append('Audit window: 2015-01-01 to 2025-12-31 (local market dates)')
    lines.append(f'OPSD source path kept unchanged: {config.data_sources.opsd_file}')
    lines.append(f'Baseline master dataset kept unchanged: {config.dataset.raw_file}')
    entsoe_mode = 'fixture' if config.data_sources.entsoe.fixture_file is not None else ('enabled' if config.data_sources.entsoe.enabled else 'disabled')
    lines.append(f'ENTSOE mode: {entsoe_mode}')

    if not config.data_sources.opsd_file.exists():
        issues.append(f'Missing OPSD source file: {config.data_sources.opsd_file}')
        lines.append('Audit-entsoe-coverage failed: OPSD source CSV is missing.')
        lines.append('Next step: restore the OPSD source file and rerun the audit.')
        return lines, issues

    try:
        result = run_entsoe_coverage_audit(config)
    except Exception as exc:
        issues.append(str(exc))
        lines.append(f'Audit-entsoe-coverage failed: {exc}')
        lines.append('Next step: fix ENTSOE access or fixture coverage and rerun the audit.')
        return lines, issues

    lines.append(f'ENTSOE audit table: {result.standardized_path}')
    lines.append(f'Coverage report: {result.report_path}')
    lines.append(f'Coverage summary: {result.summary_path}')
    lines.append(f'Audited rows: {result.row_count}')
    lines.append(f'Overall thesis-chain pass: {result.overall_thesis_chain_pass}')
    lines.append(f'Recommendation: {result.recommendation}')
    lines.append('Next step: inspect the coverage report before deciding whether to open a new 2015-2025 experiment branch.')
    return lines, issues


def _handle_prepare_data(config):
    issues = validate_config_paths(config)
    lines = _header_lines('prepare-data', config)
    lines.append(f'Raw dataset path: {config.dataset.raw_file}')
    if not config.dataset.raw_file.exists():
        issues.append(f'Missing raw dataset file: {config.dataset.raw_file}')
        lines.append('Prepare-data failed: master dataset CSV is missing.')
        lines.append('Next step: run build-master-data to materialize the final DK1 dataset and rerun prepare-data.')
        return lines, issues

    try:
        result = prepare_dataset(config)
    except Exception as exc:
        issues.append(str(exc))
        lines.append(f'Prepare-data failed: {exc}')
        lines.append('Next step: fix the master dataset or config contract and rerun prepare-data.')
        return lines, issues

    lines.append(f'Modeling table: {result.modeling_table_path}')
    lines.append(f'Split directory: {result.split_dir}')
    lines.append(f'Summary file: {result.summary_path}')
    lines.append(f'Prepared rows: {result.total_rows}')
    lines.append(
        'Split row counts: '
        + ', '.join(f'{name}={count}' for name, count in result.split_counts.items())
    )
    lines.append(
        'Missing numeric values: '
        + ', '.join(f'{name}={count}' for name, count in result.missing_value_counts.items())
    )
    lines.append('Next step: run build-features to derive leakage-safe forecast inputs.')
    return lines, issues


def _handle_build_features(config):
    issues = validate_config_paths(config)
    registry = default_feature_registry(config)
    issues.extend(validate_feature_registry(registry))

    lines = _header_lines('build-features', config)
    lines.append('Forecast-safe raw columns: ' + ', '.join(registry.forecast_safe_raw_columns))
    lines.append('Analysis-only raw columns: ' + ', '.join(registry.analysis_only_raw_columns))

    if not issues:
        try:
            result = build_feature_dataset(config)
        except Exception as exc:
            issues.append(str(exc))
            lines.append(f'Build-features failed: {exc}')
            lines.append('Next step: run prepare-data first or fix the prepared modeling table.')
            return lines, issues

        lines.append(f'Feature table: {result.feature_table_path}')
        lines.append(f'Forecast dataset: {result.forecast_dataset_path}')
        lines.append(f'Feature split dir: {result.split_dir}')
        lines.append(f'Feature summary: {result.summary_path}')
        lines.append(f'Rows with generated features: {result.total_rows}')
        lines.append(f'Model-ready rows: {result.model_ready_rows}')
        lines.append(
            'Feature split counts: '
            + ', '.join(f'{name}={count}' for name, count in result.split_counts.items())
        )
    lines.append('Next step: connect train-forecast to the generated forecast dataset.')
    return lines, issues


def _handle_train_forecast(config):
    issues = validate_config_paths(config)
    issues.extend(validate_forecast_spec(config.forecast))
    layouts = build_forecast_layouts(config)

    lines = _header_lines('train-forecast', config)
    lines.append('Registered forecast models: ' + ', '.join(config.forecast.model_ids))
    lines.append(f'Point model id: {config.forecast.point_model}')
    lines.append(f'Quantile model id: {config.forecast.quantile_model}')
    lines.append('Planned artifact roots: ' + ', '.join(str(layout.root_dir) for layout in layouts))

    if not issues:
        try:
            result = train_forecast_models(config)
        except Exception as exc:
            issues.append(str(exc))
            lines.append(f'Train-forecast failed: {exc}')
            lines.append('Next step: run build-features first or fix the forecast dataset.')
            return lines, issues

        lines.append(f'Forecast summary: {result.summary_path}')
        lines.append('Feature columns used: ' + ', '.join(result.feature_columns))
        for model_result in result.model_results:
            lines.append(
                f'Model {model_result.model_id}: backend={model_result.backend}, rows={model_result.row_count}, '
                f'predictions={model_result.prediction_file.name}, metrics={model_result.metrics_file.name}'
            )
    lines.append('Next step: feed the point and quantile forecast artifacts into backtest strategy logic.')
    return lines, issues


def _handle_run_backtest(config):
    issues = validate_config_paths(config)
    issues.extend(validate_battery_spec(config.battery))
    issues.extend(validate_backtest_spec(config))
    dispatch_schema = build_dispatch_schema(config.market.forecast_horizon_hours)
    manifest = build_strategy_manifest(config)

    lines = _header_lines('run-backtest', config)
    degradation_spec = resolve_degradation_spec(config.backtest, config.battery)
    lines.append(
        'Battery spec: '
        f'energy={config.battery.energy_capacity_mwh}MWh, '
        f'power={config.battery.power_capacity_mw}MW, '
        f'initial_soc={config.battery.initial_soc_mwh}MWh, '
        f'degradation={degradation_label(degradation_spec)}'
    )
    lines.append('Strategies: ' + ', '.join(manifest.strategy_ids))
    lines.append('Dispatch fields: ' + ', '.join(dispatch_schema.output_fields))
    lines.append(f'Backtest output dir: {manifest.output_dir}')

    if not issues:
        try:
            result = run_backtest(config)
        except Exception as exc:
            issues.append(str(exc))
            lines.append(f'Run-backtest failed: {exc}')
            lines.append('Next step: run train-forecast first or inspect the backtest input artifacts.')
            return lines, issues

        lines.append(f'Hourly dispatch: {result.hourly_dispatch_path}')
        lines.append(f'Daily results: {result.daily_results_path}')
        lines.append(f'Strategy summary: {result.strategy_summary_path}')
        lines.append(f'Risk sensitivity: {result.risk_sensitivity_path}')
        lines.append(f'Battery sensitivity: {result.battery_sensitivity_path}')
        lines.append(f'Backtest summary: {result.summary_path}')
        lines.append(
            f'Generated rows: dispatch={result.dispatch_rows}, daily={result.daily_rows}, '
            f'summary={result.summary_rows}, skipped_non_24h_days={result.skipped_days}'
        )
    lines.append('Next step: run make-report-assets to materialize tables and thesis notes.')
    return lines, issues


def _handle_run_degradation_sensitivity(config):
    from .analysis.degradation_sensitivity import run_degradation_sensitivity

    issues = validate_config_paths(config)
    issues.extend(validate_battery_spec(config.battery))
    issues.extend(validate_backtest_spec(config))

    lines = _header_lines('run-degradation-sensitivity', config)
    lines.append('Sensitivity scenarios: discharge_only at 0/5/10/15/25, both_side_throughput at 25, plus one CAPEX-derived discharge_only case.')

    if not issues:
        try:
            result = run_degradation_sensitivity(config)
        except Exception as exc:
            issues.append(str(exc))
            lines.append(f'Run-degradation-sensitivity failed: {exc}')
            lines.append('Next step: run train-forecast first or inspect the backtest input artifacts.')
            return lines, issues

        lines.append(f'Sensitivity summary table: {result.summary_table_path}')
        lines.append(f'Sensitivity summary json: {result.summary_json_path}')
        lines.append(f'Sensitivity note: {result.note_path}')
        lines.append(f'Scenarios run: {result.scenario_count}')
    lines.append('Next step: compare thesis base case, conservative case, and no-degradation upper bound.')
    return lines, issues


def _handle_run_thesis_core_eval(config):
    issues = validate_config_paths(config)
    issues.extend(validate_battery_spec(config.battery))
    issues.extend(validate_backtest_spec(config))

    lines = _header_lines('run-thesis-core-eval', config)
    lines.append('Core scenarios: discharge_only 15, both_side_throughput 25, and discharge_only 0.')
    lines.append('Opportunity grid is compressed for fast thesis-stage comparison.')

    if not issues:
        try:
            result = run_thesis_core_eval(config)
        except Exception as exc:
            issues.append(str(exc))
            lines.append(f'Run-thesis-core-eval failed: {exc}')
            lines.append('Next step: run train-forecast first or inspect the forecast artifacts.')
            return lines, issues

        lines.append(f'Core eval summary table: {result.summary_table_path}')
        lines.append(f'Core eval summary json: {result.summary_json_path}')
        lines.append(f'Core eval note: {result.note_path}')
        lines.append(f'Scenarios run: {result.scenario_count}')
    lines.append('Next step: use the lightweight result to decide whether the thesis base case is strong enough before attempting a full backtest rerun.')
    return lines, issues


def _handle_run_thesis_gap_diagnosis(config):
    issues = validate_config_paths(config)
    issues.extend(validate_battery_spec(config.battery))
    issues.extend(validate_backtest_spec(config))

    lines = _header_lines('run-thesis-gap-diagnosis', config)
    lines.append('Gap scenarios: thesis base case versus no-degradation upper bound.')
    lines.append('Opportunity grid is compressed for fast thesis-stage diagnosis.')

    if not issues:
        try:
            result = run_thesis_gap_diagnosis(config)
        except Exception as exc:
            issues.append(str(exc))
            lines.append(f'Run-thesis-gap-diagnosis failed: {exc}')
            lines.append('Next step: run train-forecast first or inspect the forecast artifacts.')
            return lines, issues

        lines.append(f'Gap scenario summary table: {result.scenario_summary_table_path}')
        lines.append(f'Gap comparison table: {result.gap_table_path}')
        lines.append(f'Gap summary json: {result.summary_json_path}')
        lines.append(f'Gap note: {result.note_path}')
        lines.append(f'Scenarios run: {result.scenario_count}')
    lines.append('Next step: use the split-level gap drivers to pick the first strategy change under the fixed base-case cost.')
    return lines, issues


def _handle_make_report_assets(config):
    issues = validate_config_paths(config)
    manifest = build_report_asset_manifest(config)

    lines = _header_lines('make-report-assets', config)
    lines.append(f'Planned figures: {len(manifest.figure_files)}')
    lines.extend(f'Figure asset: {path.name}' for path in manifest.figure_files)
    lines.append(f'Planned tables: {len(manifest.table_files)}')
    lines.extend(f'Table asset: {path.name}' for path in manifest.table_files)
    lines.append(f'Planned notes: {len(manifest.note_files)}')
    lines.extend(f'Note asset: {path.name}' for path in manifest.note_files)

    if not issues:
        try:
            result = generate_report_assets(config)
        except Exception as exc:
            issues.append(str(exc))
            lines.append(f'Make-report-assets failed: {exc}')
            lines.append('Next step: run train-forecast and run-backtest first, then rerun make-report-assets.')
            return lines, issues

        lines.append(f'Report summary: {result.summary_path}')
        lines.append(
            'Generated tables: '
            + ', '.join(f'{name}={count}' for name, count in result.table_row_counts.items())
        )
        lines.append('Generated notes: ' + ', '.join(path.name for path in result.note_files))
    lines.append('Next step: use the generated tables and notes to drive final visualization or writing.')
    return lines, issues


def _handle_run_robustness(config):
    issues = validate_config_paths(config)

    lines = _header_lines('run-robustness', config)
    lines.append(f'Base forecast dataset: {config.dataset.processed_dir / "features" / "forecast_dataset.csv"}')
    lines.append('Robustness mode: expanding-window rolling re-train + deployable-only validation re-selection + unseen fold test evaluation')

    if not issues:
        try:
            result = run_rolling_robustness(config)
        except Exception as exc:
            issues.append(str(exc))
            lines.append(f'Run-robustness failed: {exc}')
            lines.append('Next step: run build-features and run-backtest first, then rerun run-robustness.')
            return lines, issues

        lines.append(f'Robustness fold table: {result.fold_results_path}')
        lines.append(f'Robustness summary: {result.summary_path}')
        lines.append(f'Robustness note: {result.note_path}')
        if result.significance_results_path is not None:
            lines.append(f'Profit-delta significance table: {result.significance_results_path}')
        if result.significance_summary_path is not None:
            lines.append(f'Profit-delta significance summary: {result.significance_summary_path}')
        if result.significance_note_path is not None:
            lines.append(f'Profit-delta significance note: {result.significance_note_path}')
        lines.append(f'Robustness folds run: {result.fold_count}')
    lines.append('Next step: use the robustness table to judge whether deployable gains persist across unseen windows.')
    return lines, issues


def _header_lines(command_name, config) -> list[str]:
    split_text = ', '.join(f'{name} {window.start}..{window.end}' for name, window in config.split.items())
    lines = [
        f'Command: {command_name}',
        f'Project: {config.project_name}',
        f'Market: {config.market.zone}',
        f'Split: {split_text}',
    ]
    if config.experiment_id is not None:
        lines.append(f'Experiment: {config.experiment_id}')
    return lines
