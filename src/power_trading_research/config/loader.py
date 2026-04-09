from __future__ import annotations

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
    MarketSpec,
    ProjectConfig,
    ProjectPaths,
    SplitSpec,
    TimeWindow,
)


def load_project_config(config_path: str | Path) -> ProjectConfig:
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
        calendar_features=tuple(forecast_block['calendar_features']),
        lag_hours=tuple(int(value) for value in forecast_block['lag_hours']),
        rolling_windows=tuple(int(value) for value in forecast_block['rolling_windows']),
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
        default_risk_strategy=backtest_block['default_risk_strategy'],
        risk_quantile=float(backtest_block['risk_quantile']),
        degradation_cost_eur_per_mwh=float(backtest_block.get('degradation_cost_eur_per_mwh', 25.0)),
        output_dir=_resolve_path(project_root, backtest_block['output_dir']),
    )

    paths = ProjectPaths(
        figures_dir=_resolve_path(project_root, paths_block['figures_dir']),
        tables_dir=_resolve_path(project_root, paths_block['tables_dir']),
        notes_dir=_resolve_path(project_root, paths_block['notes_dir']),
    )

    return ProjectConfig(
        project_root=project_root,
        project_name=project_block['name'],
        encoding=project_block['encoding'],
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
        config.backtest.output_dir,
        config.paths.figures_dir,
        config.paths.tables_dir,
        config.paths.notes_dir,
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


def _parse_window(block: dict[str, str]) -> TimeWindow:
    return TimeWindow(
        start=date.fromisoformat(block['start']),
        end=date.fromisoformat(block['end']),
    )
