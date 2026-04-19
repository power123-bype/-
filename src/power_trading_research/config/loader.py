from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path
import tomllib

from .models import (
    BacktestSpec,
    BatterySpec,
    DatasetSpec,
    DataSourceSpec,
    EntsoeSourceSpec,
    ForecastSpec,
    LightGBMTuningGrid,
    MarketSpec,
    ProjectConfig,
    ProjectPaths,
    SplitSpec,
    TimeWindow,
)


def load_project_config(
    config_path: str | Path,
    *,
    experiment_id: str | None = None,
) -> ProjectConfig:
    path = Path(config_path).resolve()
    payload = tomllib.loads(path.read_text(encoding='utf-8-sig'))

    project_root = path.parent.parent

    project_block = payload['project']
    market_block = payload['market']
    dataset_block = payload['dataset']
    data_source_block = payload['data_sources']
    entsoe_block = data_source_block.get('entsoe', {})
    split_block = payload['split']
    forecast_block = payload['forecast']
    battery_block = payload['battery']
    backtest_block = payload['backtest']
    paths_block = payload['paths']

    configured_experiment_id = str(project_block.get('experiment_id', '')).strip() or None
    resolved_experiment_id = experiment_id.strip() if isinstance(experiment_id, str) and experiment_id.strip() else configured_experiment_id

    market = MarketSpec(
        zone=market_block['zone'],
        currency=market_block['currency'],
        timezone=market_block['timezone'],
        frequency=market_block['frequency'],
        forecast_horizon_hours=int(market_block['forecast_horizon_hours']),
        target_column=market_block['target_column'],
        load_forecast_column=market_block['load_forecast_column'],
    )

    dataset = DatasetSpec(
        raw_file=_resolve_path(project_root, dataset_block['raw_file']),
        processed_dir=_resolve_path(project_root, dataset_block['processed_dir']),
        utc_column=dataset_block['utc_column'],
        local_column=dataset_block['local_column'],
        target_column=dataset_block['target_column'],
        required_columns=tuple(dataset_block['required_columns']),
        forecast_safe_columns=tuple(dataset_block['forecast_safe_columns']),
        analysis_only_columns=tuple(dataset_block['analysis_only_columns']),
    )

    data_sources = DataSourceSpec(
        opsd_file=_resolve_path(project_root, data_source_block['opsd_file']),
        output_dir=_resolve_path(project_root, data_source_block['output_dir']),
        comparison_report=_resolve_path(project_root, data_source_block['comparison_report']),
        entsoe=EntsoeSourceSpec(
            enabled=bool(entsoe_block.get('enabled', True)),
            base_url=entsoe_block.get('base_url', 'https://web-api.tp.entsoe.eu/api'),
            token_env_var=entsoe_block.get('token_env_var', 'ENTSOE_API_TOKEN'),
            area_eic=entsoe_block.get('area_eic', ''),
            fixture_file=_resolve_optional_path(project_root, entsoe_block.get('fixture_file')),
        ),
    )

    split = SplitSpec(
        train=_parse_window(split_block['train']),
        validation=_parse_window(split_block['validation']),
        test=_parse_window(split_block['test']),
        stress_test=None if 'stress_test' not in split_block else _parse_window(split_block['stress_test']),
    )

    forecast = ForecastSpec(
        model_ids=tuple(forecast_block['model_ids']),
        point_model=forecast_block['point_model'],
        quantile_model=forecast_block['quantile_model'],
        quantiles=tuple(float(value) for value in forecast_block['quantiles']),
        scenario_quantiles=tuple(float(value) for value in forecast_block.get('scenario_quantiles', forecast_block['quantiles'])),
        conformal_interval_levels=tuple(float(value) for value in forecast_block.get('conformal_interval_levels', (0.8, 0.9))),
        calendar_features=tuple(forecast_block['calendar_features']),
        lag_hours=tuple(int(value) for value in forecast_block['lag_hours']),
        rolling_windows=tuple(int(value) for value in forecast_block['rolling_windows']),
        rolling_statistics=tuple(forecast_block.get('rolling_statistics', ('mean', 'std'))),
        ramp_hours=tuple(int(value) for value in forecast_block.get('ramp_hours', ())),
        enable_cyclical_time_features=bool(forecast_block.get('enable_cyclical_time_features', False)),
        negative_price_threshold_eur_per_mwh=float(forecast_block.get('negative_price_threshold_eur_per_mwh', 0.0)),
        low_price_threshold_eur_per_mwh=float(forecast_block.get('low_price_threshold_eur_per_mwh', 5.0)),
        profitable_label_horizon_hours=int(forecast_block.get('profitable_label_horizon_hours', 48)),
        profitable_label_margin_eur_per_mwh=float(forecast_block.get('profitable_label_margin_eur_per_mwh', 5.0)),
        profitable_side_threshold_objective=forecast_block.get('profitable_side_threshold_objective', 'f0_5'),
        spike_window_hours=int(forecast_block.get('spike_window_hours', 24 * 30)),
        spike_tail_probability=float(forecast_block.get('spike_tail_probability', 0.05)),
        ensemble_linear_weight=float(forecast_block.get('ensemble_linear_weight', 0.4)),
        lgbm_num_boost_round=int(forecast_block.get('lgbm_num_boost_round', 200)),
        lgbm_early_stopping_rounds=int(forecast_block.get('lgbm_early_stopping_rounds', 50)),
        point_selection_metric=forecast_block.get('point_selection_metric', 'mae'),
        quantile_selection_metric=forecast_block.get('quantile_selection_metric', 'pinball_loss'),
        lgbm_tuning_grid=LightGBMTuningGrid(
            num_leaves=tuple(int(value) for value in forecast_block.get('lgbm_tuning_grid', {}).get('num_leaves', (31,))),
            min_data_in_leaf=tuple(int(value) for value in forecast_block.get('lgbm_tuning_grid', {}).get('min_data_in_leaf', (20,))),
            feature_fraction=tuple(float(value) for value in forecast_block.get('lgbm_tuning_grid', {}).get('feature_fraction', (1.0,))),
            lambda_l2=tuple(float(value) for value in forecast_block.get('lgbm_tuning_grid', {}).get('lambda_l2', (0.0,))),
            learning_rate=tuple(float(value) for value in forecast_block.get('lgbm_tuning_grid', {}).get('learning_rate', (0.05,))),
        ),
    )

    battery = BatterySpec(
        energy_capacity_mwh=float(battery_block['energy_capacity_mwh']),
        power_capacity_mw=float(battery_block['power_capacity_mw']),
        charge_efficiency=float(battery_block['charge_efficiency']),
        discharge_efficiency=float(battery_block['discharge_efficiency']),
        initial_soc_mwh=float(battery_block['initial_soc_mwh']),
        terminal_soc_policy=battery_block['terminal_soc_policy'],
    )

    backtest = BacktestSpec(
        strategy_ids=tuple(backtest_block['strategy_ids']),
        deployable_strategy_ids=tuple(backtest_block.get('deployable_strategy_ids', ('spread_threshold', 'scenario_cvar_dispatch', 'price_band_dispatch'))),
        default_risk_strategy=backtest_block['default_risk_strategy'],
        risk_quantile=float(backtest_block['risk_quantile']),
        degradation_accounting_mode=backtest_block.get('degradation_accounting_mode', 'discharge_only'),
        degradation_cost_source=backtest_block.get('degradation_cost_source', 'manual'),
        degradation_cost_eur_per_mwh=float(backtest_block.get('degradation_cost_eur_per_mwh', 25.0)),
        degradation_capex_eur_per_kwh=float(backtest_block.get('degradation_capex_eur_per_kwh', 200.0)),
        degradation_cycle_life_efc=float(backtest_block.get('degradation_cycle_life_efc', 4000.0)),
        degradation_eol_soh=float(backtest_block.get('degradation_eol_soh', 0.8)),
        degradation_replacement_fraction=float(backtest_block.get('degradation_replacement_fraction', 1.0)),
        output_dir=_resolve_path(project_root, backtest_block['output_dir']),
        tuning_split=backtest_block.get('tuning_split', 'validation'),
        planning_horizon_hours=int(backtest_block.get('planning_horizon_hours', market.forecast_horizon_hours)),
        execution_horizon_hours=int(backtest_block.get('execution_horizon_hours', market.forecast_horizon_hours)),
        risk_multiplier_grid=tuple(float(value) for value in backtest_block.get('risk_multiplier_grid', (0.0, 0.5, 1.0, 1.5))),
        spread_threshold_grid_eur_per_mwh=tuple(
            float(value) for value in backtest_block.get('spread_threshold_grid_eur_per_mwh', (10.0,))
        ),
        cvar_lambda_grid=tuple(float(value) for value in backtest_block.get('cvar_lambda_grid', (0.0, 0.25, 0.5, 1.0))),
        price_band_margin_grid_eur_per_mwh=tuple(
            float(value) for value in backtest_block.get('price_band_margin_grid_eur_per_mwh', (0.0, 5.0, 10.0))
        ),
        opportunity_score_gate_grid=tuple(
            float(value) for value in backtest_block.get('opportunity_score_gate_grid', (0.4, 0.5, 0.6, 0.7))
        ),
        charge_opportunity_score_gate_grid=tuple(
            float(value) for value in backtest_block.get(
                'charge_opportunity_score_gate_grid',
                backtest_block.get('opportunity_score_gate_grid', (0.4, 0.5, 0.6, 0.7)),
            )
        ),
        sell_opportunity_score_gate_grid=tuple(
            float(value) for value in backtest_block.get(
                'sell_opportunity_score_gate_grid',
                backtest_block.get('opportunity_score_gate_grid', (0.4, 0.5, 0.6, 0.7)),
            )
        ),
        dispatch_power_scale_grid=tuple(
            float(value) for value in backtest_block.get('dispatch_power_scale_grid', (0.5, 0.75, 1.0))
        ),
        max_inventory_days_grid=tuple(
            int(value) for value in backtest_block.get('max_inventory_days_grid', (0, 2, 3))
        ),
        regime_min_validation_days=int(backtest_block.get('regime_min_validation_days', 20)),
        opportunity_soft_gate_delta=float(backtest_block.get('opportunity_soft_gate_delta', 0.15)),
        cycle_signal_bias_eur_per_mwh=float(backtest_block.get('cycle_signal_bias_eur_per_mwh', 5.0)),
        adaptive_interval_width_quantile=float(backtest_block.get('adaptive_interval_width_quantile', 0.9)),
        strategy_selection_metric=backtest_block.get('strategy_selection_metric', 'total_profit'),
    )

    paths = ProjectPaths(
        figures_dir=_resolve_path(project_root, paths_block['figures_dir']),
        tables_dir=_resolve_path(project_root, paths_block['tables_dir']),
        notes_dir=_resolve_path(project_root, paths_block['notes_dir']),
    )

    if resolved_experiment_id is not None:
        backtest = replace(
            backtest,
            output_dir=_namespace_backtest_output_dir(backtest.output_dir, resolved_experiment_id),
        )
        paths = ProjectPaths(
            figures_dir=_namespace_report_output_dir(paths.figures_dir, resolved_experiment_id),
            tables_dir=_namespace_report_output_dir(paths.tables_dir, resolved_experiment_id),
            notes_dir=_namespace_report_output_dir(paths.notes_dir, resolved_experiment_id),
        )

    return ProjectConfig(
        project_root=project_root,
        project_name=project_block['name'],
        encoding=project_block['encoding'],
        experiment_id=resolved_experiment_id,
        market=market,
        dataset=dataset,
        data_sources=data_sources,
        split=split,
        forecast=forecast,
        battery=battery,
        backtest=backtest,
        paths=paths,
    )


def validate_config_paths(config: ProjectConfig) -> list[str]:
    issues: list[str] = []
    required_directories = (
        config.dataset.raw_file.parent,
        config.dataset.processed_dir,
        config.data_sources.opsd_file.parent,
        config.data_sources.output_dir,
        config.data_sources.comparison_report.parent,
    )
    for directory in required_directories:
        if not directory.exists():
            issues.append(f'Missing required directory: {directory}')
    fixture_file = config.data_sources.entsoe.fixture_file
    if fixture_file is not None and not fixture_file.parent.exists():
        issues.append(f'Missing fixture directory: {fixture_file.parent}')
    return issues


def _resolve_path(project_root: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return (project_root / candidate).resolve()


def _resolve_optional_path(project_root: Path, raw_path: str | None) -> Path | None:
    if raw_path in (None, ''):
        return None
    return _resolve_path(project_root, raw_path)


def _namespace_backtest_output_dir(output_dir: Path, experiment_id: str) -> Path:
    return output_dir.parent / 'experiments' / experiment_id / output_dir.name


def _namespace_report_output_dir(output_dir: Path, experiment_id: str) -> Path:
    return output_dir.parent / 'experiments' / experiment_id / output_dir.name


def _parse_window(block: dict[str, str]) -> TimeWindow:
    return TimeWindow(
        start=date.fromisoformat(block['start']),
        end=date.fromisoformat(block['end']),
    )
