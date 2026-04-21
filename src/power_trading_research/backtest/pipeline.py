from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev

from ..config import BatterySpec, ProjectConfig
from ..degradation import (
    degradation_billed_energy,
    degradation_penalty,
    degradation_reward,
    effective_cycle_margin,
    resolve_degradation_spec,
)
from ..forecast import SUMMARY_FILE_NAME as FORECAST_SUMMARY_FILE_NAME, build_forecast_layouts
from ..optimization import validate_battery_spec

HOURLY_DISPATCH_FILE = 'hourly_dispatch.csv'
DAILY_RESULTS_FILE = 'daily_strategy_results.csv'
STRATEGY_SUMMARY_FILE = 'strategy_summary.csv'
RISK_SENSITIVITY_FILE = 'risk_sensitivity.csv'
BATTERY_SENSITIVITY_FILE = 'battery_sensitivity.csv'
SUMMARY_FILE = 'backtest_summary.json'
ACTION_RESOLUTION_MWH = 0.05
BATTERY_SCALE_FACTORS = (0.5, 1.0, 2.0)
SCENARIO_BEAM_WIDTH = 3


@dataclass(frozen=True)
class BacktestResult:
    hourly_dispatch_path: Path
    daily_results_path: Path
    strategy_summary_path: Path
    risk_sensitivity_path: Path
    battery_sensitivity_path: Path
    summary_path: Path
    dispatch_rows: int
    daily_rows: int
    summary_rows: int
    skipped_days: int


def run_backtest(config: ProjectConfig) -> BacktestResult:
    issues = validate_battery_spec(config.battery)
    if issues:
        raise ValueError('Battery spec validation failed: ' + ' | '.join(issues))

    degradation_spec = resolve_degradation_spec(config.backtest, config.battery)
    point_rows, quantile_rows = _load_prediction_rows(config)
    split_market = _build_split_market_inputs(point_rows, quantile_rows)
    side_signal_thresholds = _load_side_signal_thresholds(config)
    adaptive_interval_width_threshold = _compute_interval_width_threshold(split_market, config)
    regime_context = _build_regime_context(split_market, config)

    output_dir = config.backtest.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    quantile_selection = _select_quantile_parameter(split_market, config)
    spread_selection = _select_spread_threshold_parameter(split_market, config)
    spread_capture_selection = _select_spread_capture_parameter(split_market, config, side_signal_thresholds)
    cycle_spread_selection = _select_cycle_spread_parameter(split_market, config, side_signal_thresholds)
    cvar_selection = _select_cvar_parameter(split_market, config, adaptive_interval_width_threshold)
    price_band_selection = _select_price_band_parameter(split_market, config, adaptive_interval_width_threshold)
    opportunity_selection = _select_opportunity_gated_parameter(
        split_market,
        config,
        adaptive_interval_width_threshold,
        side_signal_thresholds,
        float(spread_selection['parameter_value']),
        float(spread_selection.get('profit_per_traded_mwh', '0') or '0'),
    )
    opportunity_selection = _attach_regime_specific_opportunity_parameters(
        split_market=split_market,
        config=config,
        adaptive_interval_width_threshold=adaptive_interval_width_threshold,
        side_signal_thresholds=side_signal_thresholds,
        base_spread_threshold=float(spread_selection['parameter_value']),
        baseline_profit_per_traded_mwh=float(spread_selection.get('profit_per_traded_mwh', '0') or '0'),
        global_selection=opportunity_selection,
        regime_context=regime_context,
    )
    deployable_selection = _select_deployable_strategy(
        [
            quantile_selection,
            spread_selection,
            spread_capture_selection,
            cycle_spread_selection,
            cvar_selection,
            price_band_selection,
            opportunity_selection,
        ],
        config,
    )

    hourly_dispatch_rows: list[dict[str, str]] = []
    daily_result_rows: list[dict[str, str]] = []

    for split_rows in split_market.values():
        for strategy_id in config.backtest.strategy_ids:
            parameter_name = ''
            parameter_value = 0.0
            risk_multiplier = 1.0
            spread_threshold = 0.0
            cvar_lambda = 0.0
            price_band_margin = 0.0
            opportunity_score_gate = 0.0
            charge_opportunity_score_gate = 0.0
            sell_opportunity_score_gate = 0.0
            dispatch_power_scale = 1.0
            max_inventory_days = 0
            if strategy_id == 'quantile_conservative':
                parameter_name = 'risk_multiplier'
                parameter_value = float(quantile_selection['parameter_value'])
                risk_multiplier = parameter_value
            elif strategy_id == 'spread_threshold':
                parameter_name = 'spread_threshold_eur_per_mwh'
                parameter_value = float(spread_selection['parameter_value'])
                spread_threshold = parameter_value
            elif strategy_id == 'spread_capture_dispatch':
                parameter_name = 'spread_threshold_eur_per_mwh'
                parameter_value = float(spread_capture_selection['parameter_value'])
                spread_threshold = parameter_value
            elif strategy_id == 'cycle_spread_dispatch':
                parameter_name = 'spread_threshold_eur_per_mwh'
                parameter_value = float(cycle_spread_selection['parameter_value'])
                spread_threshold = parameter_value
            elif strategy_id == 'scenario_cvar_dispatch':
                parameter_name = 'cvar_lambda'
                parameter_value = float(cvar_selection['parameter_value'])
                cvar_lambda = parameter_value
            elif strategy_id == 'price_band_dispatch':
                parameter_name = 'price_band_margin_eur_per_mwh'
                parameter_value = float(price_band_selection['parameter_value'])
                price_band_margin = parameter_value
            elif strategy_id == 'opportunity_gated_band_dispatch':
                parameter_name = 'charge_opportunity_score_gate'
                parameter_value = float(opportunity_selection['parameter_value'])
                charge_opportunity_score_gate = parameter_value
                sell_opportunity_score_gate = float(opportunity_selection.get('sell_opportunity_score_gate', '0') or '0')
                dispatch_power_scale = float(opportunity_selection.get('dispatch_power_scale', '1') or '1')
                max_inventory_days = int(float(opportunity_selection.get('max_inventory_days', '0') or '0'))
                opportunity_score_gate = charge_opportunity_score_gate
                price_band_margin = float(opportunity_selection.get('price_band_margin_eur_per_mwh', '0') or '0')
                spread_threshold = float(spread_selection['parameter_value'])

            simulation = _simulate_strategy_split(
                split_rows=split_rows,
                strategy_id=strategy_id,
                battery_spec=config.battery,
                config=config,
                risk_multiplier=risk_multiplier,
                spread_threshold=spread_threshold,
                cvar_lambda=cvar_lambda,
                price_band_margin=price_band_margin,
                opportunity_score_gate=opportunity_score_gate,
                charge_opportunity_score_gate=charge_opportunity_score_gate,
                sell_opportunity_score_gate=sell_opportunity_score_gate,
                dispatch_power_scale=dispatch_power_scale,
                max_inventory_days=max_inventory_days,
                battery_label='base',
                market_zone=config.market.zone,
                degradation_cost=degradation_spec.resolved_cost_eur_per_mwh,
                degradation_accounting_mode=degradation_spec.accounting_mode,
                parameter_name=parameter_name,
                parameter_value=parameter_value,
                adaptive_interval_width_threshold=adaptive_interval_width_threshold,
                side_signal_thresholds=side_signal_thresholds,
                regime_context=regime_context,
                regime_parameters=opportunity_selection.get('regime_parameters') if strategy_id == 'opportunity_gated_band_dispatch' else None,
            )
            hourly_dispatch_rows.extend(simulation['hourly_rows'])
            daily_result_rows.extend(simulation['daily_rows'])

    skipped_days = _count_skipped_days(split_market, config.backtest.execution_horizon_hours)
    strategy_summary_rows = _summarize_daily_results(
        daily_result_rows,
        group_keys=(
            'split',
            'strategy_id',
            'parameter_name',
            'parameter_value',
            'price_band_margin_eur_per_mwh',
            'charge_opportunity_score_gate',
            'sell_opportunity_score_gate',
            'dispatch_power_scale',
            'max_inventory_days',
        ),
    )
    risk_sensitivity_rows = _run_risk_sensitivity(split_market, config, side_signal_thresholds)
    battery_sensitivity_rows = _run_battery_sensitivity(
        split_market,
        config,
        float(cvar_selection['parameter_value']),
        adaptive_interval_width_threshold,
        side_signal_thresholds,
    )

    hourly_dispatch_path = output_dir / HOURLY_DISPATCH_FILE
    daily_results_path = output_dir / DAILY_RESULTS_FILE
    strategy_summary_path = output_dir / STRATEGY_SUMMARY_FILE
    risk_sensitivity_path = output_dir / RISK_SENSITIVITY_FILE
    battery_sensitivity_path = output_dir / BATTERY_SENSITIVITY_FILE
    summary_path = output_dir / SUMMARY_FILE

    _write_csv(hourly_dispatch_path, _fieldnames(hourly_dispatch_rows), hourly_dispatch_rows)
    _write_csv(daily_results_path, _fieldnames(daily_result_rows), daily_result_rows)
    _write_csv(strategy_summary_path, _fieldnames(strategy_summary_rows), strategy_summary_rows)
    _write_csv(risk_sensitivity_path, _fieldnames(risk_sensitivity_rows), risk_sensitivity_rows)
    _write_csv(battery_sensitivity_path, _fieldnames(battery_sensitivity_rows), battery_sensitivity_rows)

    summary_payload = {
        'market': config.market.zone,
        'hourly_dispatch_path': str(hourly_dispatch_path),
        'daily_results_path': str(daily_results_path),
        'strategy_summary_path': str(strategy_summary_path),
        'risk_sensitivity_path': str(risk_sensitivity_path),
        'battery_sensitivity_path': str(battery_sensitivity_path),
        'dispatch_row_count': len(hourly_dispatch_rows),
        'daily_row_count': len(daily_result_rows),
        'strategy_summary_count': len(strategy_summary_rows),
        'risk_sensitivity_count': len(risk_sensitivity_rows),
        'battery_sensitivity_count': len(battery_sensitivity_rows),
        'planning_horizon_hours': config.backtest.planning_horizon_hours,
        'execution_horizon_hours': config.backtest.execution_horizon_hours,
        'skipped_non_24h_days': skipped_days,
        'best_test_strategy': _best_row(strategy_summary_rows, split_name='test', key_name='total_profit'),
        'best_stress_test_strategy': _best_row(strategy_summary_rows, split_name='stress_test', key_name='total_profit'),
        'best_test_deployable_strategy': _best_row(
            strategy_summary_rows,
            split_name='test',
            key_name='net_profit_after_degradation',
            deployable_ids=config.backtest.deployable_strategy_ids,
        ),
        'best_stress_test_deployable_strategy': _best_row(
            strategy_summary_rows,
            split_name='stress_test',
            key_name='net_profit_after_degradation',
            deployable_ids=config.backtest.deployable_strategy_ids,
        ),
        'selected_deployable_strategy': deployable_selection['strategy_id'],
        'selected_parameter': {
            'parameter_name': deployable_selection['parameter_name'],
            'parameter_value': deployable_selection['parameter_value'],
            'spread_threshold_eur_per_mwh': deployable_selection.get('spread_threshold_eur_per_mwh', ''),
            'price_band_margin_eur_per_mwh': deployable_selection.get('price_band_margin_eur_per_mwh', ''),
            'charge_opportunity_score_gate': deployable_selection.get('charge_opportunity_score_gate', ''),
            'sell_opportunity_score_gate': deployable_selection.get('sell_opportunity_score_gate', ''),
            'dispatch_power_scale': deployable_selection.get('dispatch_power_scale', ''),
            'max_inventory_days': deployable_selection.get('max_inventory_days', ''),
            'opportunity_score_gate': deployable_selection.get('opportunity_score_gate', ''),
            'regime_parameters': deployable_selection.get('regime_parameters', {}),
        },
        'adaptive_interval_width_threshold': adaptive_interval_width_threshold,
        'regime_thresholds': regime_context.get('thresholds', {}),
        'validation_selection': {
            'quantile_conservative': quantile_selection,
            'spread_threshold': spread_selection,
            'spread_capture_dispatch': spread_capture_selection,
            'cycle_spread_dispatch': cycle_spread_selection,
            'scenario_cvar_dispatch': cvar_selection,
            'price_band_dispatch': price_band_selection,
            'opportunity_gated_band_dispatch': opportunity_selection,
        },
        'degradation_cost_eur_per_mwh': config.backtest.degradation_cost_eur_per_mwh,
        'degradation_accounting_mode': degradation_spec.accounting_mode,
        'degradation_cost_source': degradation_spec.cost_source,
        'resolved_degradation_cost_eur_per_mwh': degradation_spec.resolved_cost_eur_per_mwh,
        'resolved_degradation_cost_per_cycle_eur': degradation_spec.resolved_degradation_cost_per_cycle_eur,
        'resolved_degradation_cost_per_mwh_out_eur': degradation_spec.resolved_degradation_cost_per_mwh_out_eur,
        'degradation_capex_eur_per_kwh': degradation_spec.capex_eur_per_kwh,
        'degradation_cycle_life_efc': degradation_spec.cycle_life_efc,
        'degradation_eol_soh': degradation_spec.eol_soh,
        'degradation_replacement_fraction': degradation_spec.replacement_fraction,
        'oracle_gap_decomposition': _build_oracle_gap_decomposition(strategy_summary_rows, config),
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding='utf-8')

    return BacktestResult(
        hourly_dispatch_path=hourly_dispatch_path,
        daily_results_path=daily_results_path,
        strategy_summary_path=strategy_summary_path,
        risk_sensitivity_path=risk_sensitivity_path,
        battery_sensitivity_path=battery_sensitivity_path,
        summary_path=summary_path,
        dispatch_rows=len(hourly_dispatch_rows),
        daily_rows=len(daily_result_rows),
        summary_rows=len(strategy_summary_rows),
        skipped_days=skipped_days,
    )


def _load_prediction_rows(config: ProjectConfig) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    layouts = {layout.model_id: layout for layout in build_forecast_layouts(config)}
    point_path = layouts[config.forecast.point_model].prediction_file
    quantile_path = layouts[config.forecast.quantile_model].prediction_file
    if not point_path.exists():
        raise FileNotFoundError(f'Missing point forecast predictions: {point_path}')
    if not quantile_path.exists():
        raise FileNotFoundError(f'Missing quantile forecast predictions: {quantile_path}')
    return _read_csv(point_path), _read_csv(quantile_path)


def _build_split_market_inputs(
    point_rows: list[dict[str, str]],
    quantile_rows: list[dict[str, str]],
) -> dict[str, list[dict[str, str]]]:
    quantile_by_key = {
        (row['utc_timestamp'], row['cet_cest_timestamp'], row['dataset_split']): row
        for row in quantile_rows
    }
    grouped: dict[str, list[dict[str, str]]] = {}

    for point_row in point_rows:
        key = (point_row['utc_timestamp'], point_row['cet_cest_timestamp'], point_row['dataset_split'])
        quantile_row = quantile_by_key.get(key)
        if quantile_row is None:
            continue
        split_name = point_row['dataset_split']
        grouped.setdefault(split_name, []).append(
            {
                'dataset_split': split_name,
                'utc_timestamp': point_row['utc_timestamp'],
                'cet_cest_timestamp': point_row['cet_cest_timestamp'],
                'date': point_row['cet_cest_timestamp'][:10],
                'hour': point_row['cet_cest_timestamp'][11:13],
                'actual': point_row['actual'],
                'point_prediction': point_row['prediction'],
                'prediction_q10': quantile_row.get('prediction_q10', quantile_row.get('prediction', point_row['prediction'])),
                'prediction_q30': quantile_row.get('prediction_q30', quantile_row.get('prediction_q50', quantile_row.get('prediction', point_row['prediction']))),
                'prediction_q50': quantile_row.get('prediction_q50', quantile_row.get('prediction', point_row['prediction'])),
                'prediction_q70': quantile_row.get('prediction_q70', quantile_row.get('prediction_q50', quantile_row.get('prediction', point_row['prediction']))),
                'prediction_q90': quantile_row.get('prediction_q90', quantile_row.get('prediction', point_row['prediction'])),
                'interval_lower_80': quantile_row.get('interval_lower_80', quantile_row.get('prediction_q10', point_row['prediction'])),
                'interval_upper_80': quantile_row.get('interval_upper_80', quantile_row.get('prediction_q90', point_row['prediction'])),
                'interval_lower_90': quantile_row.get('interval_lower_90', quantile_row.get('prediction_q10', point_row['prediction'])),
                'interval_upper_90': quantile_row.get('interval_upper_90', quantile_row.get('prediction_q90', point_row['prediction'])),
                'side_top3_score': quantile_row.get('side_top3_score', point_row.get('side_top3_score', '0')),
                'side_bottom3_score': quantile_row.get('side_bottom3_score', point_row.get('side_bottom3_score', '0')),
                'side_daily_spread_prediction': quantile_row.get('side_daily_spread_prediction', point_row.get('side_daily_spread_prediction', '0')),
                'side_positive_spike_score': quantile_row.get('side_positive_spike_score', point_row.get('side_positive_spike_score', '0')),
                'side_negative_spike_score': quantile_row.get('side_negative_spike_score', point_row.get('side_negative_spike_score', '0')),
                'side_negative_price_score': quantile_row.get('side_negative_price_score', point_row.get('side_negative_price_score', '0')),
                'side_low_price_score': quantile_row.get('side_low_price_score', point_row.get('side_low_price_score', '0')),
                'side_profitable_cycle_score': quantile_row.get('side_profitable_cycle_score', point_row.get('side_profitable_cycle_score', '0')),
                'side_profitable_sell_score': quantile_row.get('side_profitable_sell_score', point_row.get('side_profitable_sell_score', '0')),
            }
        )

    for split_name in list(grouped):
        grouped[split_name] = sorted(grouped[split_name], key=lambda row: row['cet_cest_timestamp'])
    return grouped


def _load_side_signal_thresholds(config: ProjectConfig) -> dict[str, float]:
    thresholds = {
        'side_negative_price_score': 0.5,
        'side_low_price_score': 0.5,
        'side_profitable_cycle_score': 0.5,
        'side_profitable_sell_score': 0.5,
    }
    summary_path = config.forecast_output_root / FORECAST_SUMMARY_FILE_NAME
    if not summary_path.exists():
        return thresholds

    payload = json.loads(summary_path.read_text(encoding='utf-8'))
    side_models = payload.get('side_models', {})
    if not isinstance(side_models, dict):
        return thresholds

    for feature_name in tuple(thresholds):
        feature_payload = side_models.get(feature_name, {})
        if isinstance(feature_payload, dict) and feature_payload.get('decision_threshold') is not None:
            thresholds[feature_name] = float(feature_payload['decision_threshold'])
    return thresholds


def _simulate_strategy_split(
    split_rows: list[dict[str, str]],
    strategy_id: str,
    battery_spec: BatterySpec,
    config: ProjectConfig,
    risk_multiplier: float,
    spread_threshold: float,
    cvar_lambda: float,
    price_band_margin: float,
    opportunity_score_gate: float,
    battery_label: str,
    market_zone: str,
    degradation_cost: float,
    degradation_accounting_mode: str,
    parameter_name: str,
    parameter_value: float,
    adaptive_interval_width_threshold: float,
    side_signal_thresholds: dict[str, float] | None = None,
    charge_opportunity_score_gate: float = 0.0,
    sell_opportunity_score_gate: float = 0.0,
    dispatch_power_scale: float = 1.0,
    max_inventory_days: int = 0,
    regime_context: dict[str, object] | None = None,
    regime_parameters: dict[str, dict[str, str]] | None = None,
) -> dict[str, list[dict[str, str]]]:
    degradation_spec = resolve_degradation_spec(config.backtest, battery_spec)
    day_blocks = _build_day_blocks(split_rows)
    current_soc = battery_spec.initial_soc_mwh
    inventory_episode_days = 0
    hourly_rows: list[dict[str, str]] = []
    daily_rows: list[dict[str, str]] = []

    for day_index, (day_key, day_rows) in enumerate(day_blocks):
        if len(day_rows) != config.backtest.execution_horizon_hours:
            continue
        planning_rows = _build_planning_rows(
            day_blocks=day_blocks,
            start_index=day_index,
            planning_horizon_hours=config.backtest.planning_horizon_hours,
            execution_horizon_hours=config.backtest.execution_horizon_hours,
        )
        if len(planning_rows) < config.backtest.execution_horizon_hours:
            continue
        regime_bucket = _resolve_day_regime_bucket(regime_context, day_key, day_rows)
        active_parameters = _resolve_strategy_runtime_parameters(
            strategy_id=strategy_id,
            day_key=day_key,
            regime_bucket=regime_bucket,
            spread_threshold=spread_threshold,
            price_band_margin=price_band_margin,
            opportunity_score_gate=opportunity_score_gate,
            charge_opportunity_score_gate=charge_opportunity_score_gate,
            sell_opportunity_score_gate=sell_opportunity_score_gate,
            dispatch_power_scale=dispatch_power_scale,
            max_inventory_days=max_inventory_days,
            regime_parameters=regime_parameters,
        )
        simulation = _simulate_strategy_window(
            rows=planning_rows,
            strategy_id=strategy_id,
            battery_spec=battery_spec,
            initial_soc_mwh=current_soc,
            risk_multiplier=risk_multiplier,
            spread_threshold=active_parameters['spread_threshold'],
            cvar_lambda=cvar_lambda,
            price_band_margin=price_band_margin,
            opportunity_score_gate=charge_opportunity_score_gate,
            charge_opportunity_score_gate=charge_opportunity_score_gate,
            sell_opportunity_score_gate=sell_opportunity_score_gate,
            dispatch_power_scale=dispatch_power_scale,
            active_charge_opportunity_score_gate=active_parameters['charge_opportunity_score_gate'],
            active_sell_opportunity_score_gate=active_parameters['sell_opportunity_score_gate'],
            active_dispatch_power_scale=active_parameters['dispatch_power_scale'],
            active_price_band_margin=active_parameters['price_band_margin'],
            active_max_inventory_days=active_parameters['max_inventory_days'],
            battery_label=battery_label,
            market_zone=market_zone,
            degradation_cost=degradation_spec.resolved_cost_eur_per_mwh,
            degradation_accounting_mode=degradation_spec.accounting_mode,
            parameter_name=parameter_name,
            parameter_value=parameter_value,
            execution_horizon_hours=config.backtest.execution_horizon_hours,
            planning_horizon_hours=len(planning_rows),
            adaptive_interval_width_threshold=adaptive_interval_width_threshold,
            config=config,
            side_signal_thresholds=side_signal_thresholds or {},
            regime_bucket=regime_bucket,
            regime_parameter_source=active_parameters['regime_parameter_source'],
            inventory_episode_days=inventory_episode_days,
            max_inventory_days=max_inventory_days,
        )
        hourly_rows.extend(simulation['hourly_rows'])
        daily_rows.append(simulation['daily_row'])
        previous_soc = current_soc
        current_soc = float(simulation['ending_soc'])
        inventory_episode_days = _next_inventory_episode_days(
            starting_soc_mwh=previous_soc,
            ending_soc_mwh=current_soc,
            baseline_soc_mwh=battery_spec.initial_soc_mwh,
            current_episode_days=inventory_episode_days,
        )
    return {'hourly_rows': hourly_rows, 'daily_rows': daily_rows}


def _build_day_blocks(split_rows: list[dict[str, str]]) -> list[tuple[str, list[dict[str, str]]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in split_rows:
        grouped.setdefault(row['date'], []).append(row)
    return [
        (day_key, sorted(grouped[day_key], key=lambda row: row['cet_cest_timestamp']))
        for day_key in sorted(grouped)
    ]


def _build_planning_rows(
    day_blocks: list[tuple[str, list[dict[str, str]]]],
    start_index: int,
    planning_horizon_hours: int,
    execution_horizon_hours: int,
) -> list[dict[str, str]]:
    planning_rows: list[dict[str, str]] = []
    for _, day_rows in day_blocks[start_index:]:
        if len(day_rows) != execution_horizon_hours:
            if planning_rows:
                break
            return []
        planning_rows.extend(day_rows)
        if len(planning_rows) >= planning_horizon_hours:
            break
    return planning_rows[:planning_horizon_hours]


def _next_inventory_episode_days(
    starting_soc_mwh: float,
    ending_soc_mwh: float,
    baseline_soc_mwh: float,
    current_episode_days: int,
) -> int:
    tolerance = 1e-9
    started_with_inventory = starting_soc_mwh > baseline_soc_mwh + tolerance
    ended_with_inventory = ending_soc_mwh > baseline_soc_mwh + tolerance
    if not ended_with_inventory:
        return 0
    if started_with_inventory:
        return current_episode_days + 1
    return 1


def _simulate_strategy_window(
    rows: list[dict[str, str]],
    strategy_id: str,
    battery_spec: BatterySpec,
    initial_soc_mwh: float,
    risk_multiplier: float,
    spread_threshold: float,
    cvar_lambda: float,
    price_band_margin: float,
    opportunity_score_gate: float,
    charge_opportunity_score_gate: float,
    sell_opportunity_score_gate: float,
    dispatch_power_scale: float,
    active_charge_opportunity_score_gate: float,
    active_sell_opportunity_score_gate: float,
    active_dispatch_power_scale: float,
    active_price_band_margin: float,
    active_max_inventory_days: int,
    battery_label: str,
    market_zone: str,
    degradation_cost: float,
    degradation_accounting_mode: str,
    parameter_name: str,
    parameter_value: float,
    execution_horizon_hours: int,
    planning_horizon_hours: int,
    adaptive_interval_width_threshold: float,
    config: ProjectConfig,
    side_signal_thresholds: dict[str, float] | None = None,
    regime_bucket: str = 'normal',
    regime_parameter_source: str = 'global',
    inventory_episode_days: int = 0,
    max_inventory_days: int = 0,
) -> dict[str, object]:
    degradation_spec = resolve_degradation_spec(config.backtest, battery_spec)
    thresholds = side_signal_thresholds or {}
    actual_prices = [float(row['actual']) for row in rows]
    point_prices = [float(row['point_prediction']) for row in rows]
    q30_prices = [float(row['prediction_q30']) for row in rows]
    lower_prices = [float(row['prediction_q10']) for row in rows]
    median_prices = [float(row['prediction_q50']) for row in rows]
    upper_mid_prices = [float(row['prediction_q70']) for row in rows]
    upper_prices = [float(row['prediction_q90']) for row in rows]
    signal_scores = _build_strategy_signal_scores(rows, thresholds)
    charge_opportunity_scores = signal_scores['charge_opportunity_scores']
    discharge_gate_scores = signal_scores['discharge_gate_scores']
    discharge_bias_scores = signal_scores['discharge_bias_scores']
    cycle_charge_scores = signal_scores['cycle_charge_scores']
    cycle_discharge_scores = signal_scores['cycle_discharge_scores']
    interval_widths = [float(row['interval_upper_80']) - float(row['interval_lower_80']) for row in rows]
    average_interval_width = sum(interval_widths) / len(interval_widths) if interval_widths else 0.0
    adaptive_triggered = average_interval_width >= adaptive_interval_width_threshold
    opportunity_fallback_triggered = False
    inventory_age_limit_triggered = False

    if strategy_id == 'oracle':
        decision_buy_prices = actual_prices
        decision_sell_prices = actual_prices
        dispatch_rows, ending_soc = _optimize_dispatch_window(
            rows=rows,
            actual_prices=actual_prices,
            decision_buy_prices=decision_buy_prices,
            decision_sell_prices=decision_sell_prices,
            battery_spec=battery_spec,
            initial_soc_mwh=initial_soc_mwh,
            execution_horizon_hours=execution_horizon_hours,
            planning_horizon_hours=planning_horizon_hours,
            strategy_id=strategy_id,
            battery_label=battery_label,
            risk_multiplier=risk_multiplier,
            spread_threshold=spread_threshold,
            cvar_lambda=cvar_lambda,
            price_band_margin=price_band_margin,
            opportunity_score_gate=opportunity_score_gate,
            market_zone=market_zone,
            degradation_cost=degradation_cost,
            degradation_accounting_mode=degradation_accounting_mode,
            parameter_name=parameter_name,
            parameter_value=parameter_value,
            adaptive_triggered=adaptive_triggered,
            charge_opportunity_score_gate=charge_opportunity_score_gate,
            sell_opportunity_score_gate=sell_opportunity_score_gate,
            dispatch_power_scale=dispatch_power_scale,
            active_charge_opportunity_score_gate=active_charge_opportunity_score_gate,
            active_sell_opportunity_score_gate=active_sell_opportunity_score_gate,
            active_dispatch_power_scale=active_dispatch_power_scale,
            active_price_band_margin=active_price_band_margin,
            regime_parameter_source=regime_parameter_source,
            regime_bucket=regime_bucket,
        )
    elif strategy_id == 'point_forecast':
        decision_buy_prices = point_prices
        decision_sell_prices = point_prices
        dispatch_rows, ending_soc = _optimize_dispatch_window(
            rows=rows,
            actual_prices=actual_prices,
            decision_buy_prices=decision_buy_prices,
            decision_sell_prices=decision_sell_prices,
            battery_spec=battery_spec,
            initial_soc_mwh=initial_soc_mwh,
            execution_horizon_hours=execution_horizon_hours,
            planning_horizon_hours=planning_horizon_hours,
            strategy_id=strategy_id,
            battery_label=battery_label,
            risk_multiplier=risk_multiplier,
            spread_threshold=spread_threshold,
            cvar_lambda=cvar_lambda,
            price_band_margin=price_band_margin,
            opportunity_score_gate=opportunity_score_gate,
            market_zone=market_zone,
            degradation_cost=degradation_cost,
            degradation_accounting_mode=degradation_accounting_mode,
            parameter_name=parameter_name,
            parameter_value=parameter_value,
            adaptive_triggered=adaptive_triggered,
            charge_opportunity_score_gate=charge_opportunity_score_gate,
            sell_opportunity_score_gate=sell_opportunity_score_gate,
            dispatch_power_scale=dispatch_power_scale,
            active_charge_opportunity_score_gate=active_charge_opportunity_score_gate,
            active_sell_opportunity_score_gate=active_sell_opportunity_score_gate,
            active_dispatch_power_scale=active_dispatch_power_scale,
            active_price_band_margin=active_price_band_margin,
            regime_parameter_source=regime_parameter_source,
            regime_bucket=regime_bucket,
        )
    elif strategy_id == 'quantile_conservative':
        decision_buy_prices = [
            point + risk_multiplier * max(upper - point, 0.0)
            for point, upper in zip(point_prices, upper_prices, strict=False)
        ]
        decision_sell_prices = [
            point - risk_multiplier * max(point - lower, 0.0)
            for point, lower in zip(point_prices, lower_prices, strict=False)
        ]
        dispatch_rows, ending_soc = _optimize_dispatch_window(
            rows=rows,
            actual_prices=actual_prices,
            decision_buy_prices=decision_buy_prices,
            decision_sell_prices=decision_sell_prices,
            battery_spec=battery_spec,
            initial_soc_mwh=initial_soc_mwh,
            execution_horizon_hours=execution_horizon_hours,
            planning_horizon_hours=planning_horizon_hours,
            strategy_id=strategy_id,
            battery_label=battery_label,
            risk_multiplier=risk_multiplier,
            spread_threshold=spread_threshold,
            cvar_lambda=cvar_lambda,
            price_band_margin=price_band_margin,
            opportunity_score_gate=opportunity_score_gate,
            market_zone=market_zone,
            degradation_cost=degradation_cost,
            degradation_accounting_mode=degradation_accounting_mode,
            parameter_name=parameter_name,
            parameter_value=parameter_value,
            adaptive_triggered=adaptive_triggered,
            charge_opportunity_score_gate=charge_opportunity_score_gate,
            sell_opportunity_score_gate=sell_opportunity_score_gate,
            dispatch_power_scale=dispatch_power_scale,
            active_charge_opportunity_score_gate=active_charge_opportunity_score_gate,
            active_sell_opportunity_score_gate=active_sell_opportunity_score_gate,
            active_dispatch_power_scale=active_dispatch_power_scale,
            active_price_band_margin=active_price_band_margin,
            regime_parameter_source=regime_parameter_source,
            regime_bucket=regime_bucket,
        )
    elif strategy_id == 'spread_threshold':
        decision_buy_prices = [point + spread_threshold / 2.0 for point in point_prices]
        decision_sell_prices = [point - spread_threshold / 2.0 for point in point_prices]
        dispatch_rows, ending_soc = _optimize_dispatch_window(
            rows=rows,
            actual_prices=actual_prices,
            decision_buy_prices=decision_buy_prices,
            decision_sell_prices=decision_sell_prices,
            battery_spec=battery_spec,
            initial_soc_mwh=initial_soc_mwh,
            execution_horizon_hours=execution_horizon_hours,
            planning_horizon_hours=planning_horizon_hours,
            strategy_id=strategy_id,
            battery_label=battery_label,
            risk_multiplier=risk_multiplier,
            spread_threshold=spread_threshold,
            cvar_lambda=cvar_lambda,
            price_band_margin=price_band_margin,
            opportunity_score_gate=opportunity_score_gate,
            market_zone=market_zone,
            degradation_cost=degradation_cost,
            degradation_accounting_mode=degradation_accounting_mode,
            parameter_name=parameter_name,
            parameter_value=parameter_value,
            adaptive_triggered=adaptive_triggered,
            charge_opportunity_score_gate=charge_opportunity_score_gate,
            sell_opportunity_score_gate=sell_opportunity_score_gate,
            dispatch_power_scale=dispatch_power_scale,
            active_charge_opportunity_score_gate=active_charge_opportunity_score_gate,
            active_sell_opportunity_score_gate=active_sell_opportunity_score_gate,
            active_dispatch_power_scale=active_dispatch_power_scale,
            active_price_band_margin=active_price_band_margin,
            regime_parameter_source=regime_parameter_source,
            regime_bucket=regime_bucket,
        )
    elif strategy_id == 'spread_capture_dispatch':
        decision_buy_prices, decision_sell_prices = _build_spread_capture_decision_prices(
            point_prices=point_prices,
            charge_signal_scores=charge_opportunity_scores,
            sell_signal_scores=discharge_gate_scores,
            battery_spec=battery_spec,
            initial_soc_mwh=initial_soc_mwh,
            degradation_cost=degradation_cost,
            spread_threshold=spread_threshold,
            bias_scale=config.backtest.cycle_signal_bias_eur_per_mwh,
            degradation_accounting_mode=degradation_accounting_mode,
        )
        dispatch_rows, ending_soc = _optimize_dispatch_window(
            rows=rows,
            actual_prices=actual_prices,
            decision_buy_prices=decision_buy_prices,
            decision_sell_prices=decision_sell_prices,
            battery_spec=battery_spec,
            initial_soc_mwh=initial_soc_mwh,
            execution_horizon_hours=execution_horizon_hours,
            planning_horizon_hours=planning_horizon_hours,
            strategy_id=strategy_id,
            battery_label=battery_label,
            risk_multiplier=risk_multiplier,
            spread_threshold=spread_threshold,
            cvar_lambda=cvar_lambda,
            price_band_margin=price_band_margin,
            opportunity_score_gate=opportunity_score_gate,
            market_zone=market_zone,
            degradation_cost=degradation_cost,
            degradation_accounting_mode=degradation_accounting_mode,
            parameter_name=parameter_name,
            parameter_value=parameter_value,
            adaptive_triggered=adaptive_triggered,
            charge_opportunity_score_gate=charge_opportunity_score_gate,
            sell_opportunity_score_gate=sell_opportunity_score_gate,
            dispatch_power_scale=dispatch_power_scale,
            active_charge_opportunity_score_gate=active_charge_opportunity_score_gate,
            active_sell_opportunity_score_gate=active_sell_opportunity_score_gate,
            active_dispatch_power_scale=active_dispatch_power_scale,
            active_price_band_margin=active_price_band_margin,
            regime_parameter_source=regime_parameter_source,
            regime_bucket=regime_bucket,
        )
    elif strategy_id == 'cycle_spread_dispatch':
        decision_buy_prices, decision_sell_prices = _build_cycle_spread_decision_prices(
            point_prices=point_prices,
            charge_cycle_scores=cycle_charge_scores,
            discharge_cycle_scores=cycle_discharge_scores,
            battery_spec=battery_spec,
            initial_soc_mwh=initial_soc_mwh,
            degradation_cost=degradation_cost,
            degradation_accounting_mode=degradation_accounting_mode,
            spread_threshold=spread_threshold,
            bias_scale=config.backtest.cycle_signal_bias_eur_per_mwh,
        )
        dispatch_rows, ending_soc = _optimize_dispatch_window(
            rows=rows,
            actual_prices=actual_prices,
            decision_buy_prices=decision_buy_prices,
            decision_sell_prices=decision_sell_prices,
            battery_spec=battery_spec,
            initial_soc_mwh=initial_soc_mwh,
            execution_horizon_hours=execution_horizon_hours,
            planning_horizon_hours=planning_horizon_hours,
            strategy_id=strategy_id,
            battery_label=battery_label,
            risk_multiplier=risk_multiplier,
            spread_threshold=spread_threshold,
            cvar_lambda=cvar_lambda,
            price_band_margin=price_band_margin,
            opportunity_score_gate=opportunity_score_gate,
            market_zone=market_zone,
            degradation_cost=degradation_cost,
            degradation_accounting_mode=degradation_accounting_mode,
            parameter_name=parameter_name,
            parameter_value=parameter_value,
            adaptive_triggered=adaptive_triggered,
            charge_opportunity_score_gate=charge_opportunity_score_gate,
            sell_opportunity_score_gate=sell_opportunity_score_gate,
            dispatch_power_scale=dispatch_power_scale,
            active_charge_opportunity_score_gate=active_charge_opportunity_score_gate,
            active_sell_opportunity_score_gate=active_sell_opportunity_score_gate,
            active_dispatch_power_scale=active_dispatch_power_scale,
            active_price_band_margin=active_price_band_margin,
            regime_parameter_source=regime_parameter_source,
            regime_bucket=regime_bucket,
        )
    elif strategy_id == 'scenario_cvar_dispatch':
        lambda_to_use = _adaptive_cvar_lambda(cvar_lambda, config, adaptive_triggered)
        cvar_lambda = lambda_to_use
        scenario_prices = [lower_prices, q30_prices, median_prices, upper_mid_prices, upper_prices]
        dispatch_rows, ending_soc = _optimize_dispatch_window_scenarios(
            rows=rows,
            actual_prices=actual_prices,
            scenario_prices=scenario_prices,
            battery_spec=battery_spec,
            initial_soc_mwh=initial_soc_mwh,
            execution_horizon_hours=execution_horizon_hours,
            planning_horizon_hours=planning_horizon_hours,
            strategy_id=strategy_id,
            battery_label=battery_label,
            risk_multiplier=risk_multiplier,
            spread_threshold=spread_threshold,
            cvar_lambda=cvar_lambda,
            price_band_margin=price_band_margin,
            opportunity_score_gate=opportunity_score_gate,
            market_zone=market_zone,
            degradation_cost=degradation_cost,
            degradation_accounting_mode=degradation_accounting_mode,
            parameter_name=parameter_name,
            parameter_value=parameter_value,
            adaptive_triggered=adaptive_triggered,
            risk_quantile=config.backtest.risk_quantile,
            charge_opportunity_score_gate=charge_opportunity_score_gate,
            sell_opportunity_score_gate=sell_opportunity_score_gate,
            dispatch_power_scale=dispatch_power_scale,
            active_charge_opportunity_score_gate=active_charge_opportunity_score_gate,
            active_sell_opportunity_score_gate=active_sell_opportunity_score_gate,
            active_dispatch_power_scale=active_dispatch_power_scale,
            active_price_band_margin=active_price_band_margin,
            regime_parameter_source=regime_parameter_source,
            regime_bucket=regime_bucket,
        )
    elif strategy_id == 'price_band_dispatch':
        margin_to_use = _adaptive_price_band_margin(active_price_band_margin, adaptive_triggered)
        decision_buy_prices, decision_sell_prices = _build_price_band_decision_prices(
            q30_prices=q30_prices,
            q70_prices=upper_mid_prices,
            battery_spec=battery_spec,
            initial_soc_mwh=initial_soc_mwh,
            degradation_cost=degradation_cost,
            degradation_accounting_mode=degradation_accounting_mode,
            margin=margin_to_use,
        )
        active_price_band_margin = margin_to_use
        dispatch_rows, ending_soc = _optimize_dispatch_window(
            rows=rows,
            actual_prices=actual_prices,
            decision_buy_prices=decision_buy_prices,
            decision_sell_prices=decision_sell_prices,
            battery_spec=battery_spec,
            initial_soc_mwh=initial_soc_mwh,
            execution_horizon_hours=execution_horizon_hours,
            planning_horizon_hours=planning_horizon_hours,
            strategy_id=strategy_id,
            battery_label=battery_label,
            risk_multiplier=risk_multiplier,
            spread_threshold=spread_threshold,
            cvar_lambda=cvar_lambda,
            price_band_margin=price_band_margin,
            opportunity_score_gate=opportunity_score_gate,
            market_zone=market_zone,
            degradation_cost=degradation_cost,
            degradation_accounting_mode=degradation_accounting_mode,
            parameter_name=parameter_name,
            parameter_value=parameter_value,
            adaptive_triggered=adaptive_triggered,
            charge_opportunity_score_gate=charge_opportunity_score_gate,
            sell_opportunity_score_gate=sell_opportunity_score_gate,
            dispatch_power_scale=dispatch_power_scale,
            active_charge_opportunity_score_gate=active_charge_opportunity_score_gate,
            active_sell_opportunity_score_gate=active_sell_opportunity_score_gate,
            active_dispatch_power_scale=active_dispatch_power_scale,
            active_price_band_margin=active_price_band_margin,
            regime_parameter_source=regime_parameter_source,
            regime_bucket=regime_bucket,
        )
    elif strategy_id == 'opportunity_gated_band_dispatch':
        charge_gate_to_use = _adaptive_opportunity_score_gate(
            active_charge_opportunity_score_gate,
            config.backtest.charge_opportunity_score_gate_grid,
            adaptive_triggered,
        )
        sell_gate_to_use = _adaptive_opportunity_score_gate(
            active_sell_opportunity_score_gate,
            config.backtest.sell_opportunity_score_gate_grid,
            adaptive_triggered,
        )
        active_charge_opportunity_score_gate = charge_gate_to_use
        active_sell_opportunity_score_gate = sell_gate_to_use
        margin_to_use = _adaptive_price_band_margin(active_price_band_margin, adaptive_triggered)
        active_price_band_margin = margin_to_use
        opportunity_fallback_triggered = _should_fallback_to_spread_threshold(
            point_prices=point_prices,
            q30_prices=q30_prices,
            charge_opportunity_scores=charge_opportunity_scores,
            sell_opportunity_scores=discharge_gate_scores,
            charge_gate=charge_gate_to_use,
            sell_gate=sell_gate_to_use,
            low_price_threshold=config.forecast.low_price_threshold_eur_per_mwh,
            required_cycle_margin=spread_threshold + margin_to_use,
            execution_horizon_hours=execution_horizon_hours,
        )
        terminal_soc_values = _build_terminal_soc_values(
            q70_prices=upper_mid_prices,
            battery_spec=battery_spec,
            degradation_cost=degradation_cost,
            degradation_accounting_mode=degradation_accounting_mode,
            spread_threshold=spread_threshold,
            margin=margin_to_use,
        )
        spread_buy_prices = [point + spread_threshold / 2.0 for point in point_prices]
        spread_sell_prices = [point - spread_threshold / 2.0 for point in point_prices]

        def _run_opportunity_candidate(
            candidate_buy_prices: list[float],
            candidate_sell_prices: list[float],
        ) -> tuple[list[dict[str, str]], float, bool, float]:
            pressured_buy_prices, pressured_sell_prices, candidate_inventory_age_triggered = _apply_inventory_age_exit_pressure(
                decision_buy_prices=candidate_buy_prices,
                decision_sell_prices=candidate_sell_prices,
                battery_spec=battery_spec,
                initial_soc_mwh=initial_soc_mwh,
                execution_horizon_hours=execution_horizon_hours,
                degradation_cost=degradation_cost,
                degradation_accounting_mode=degradation_accounting_mode,
                spread_threshold=spread_threshold,
                margin=margin_to_use,
                bias_scale=config.forecast.low_price_threshold_eur_per_mwh,
                inventory_episode_days=inventory_episode_days,
                max_inventory_days=active_max_inventory_days,
            )
            candidate_rows, candidate_ending_soc = _optimize_dispatch_window(
                rows=rows,
                actual_prices=actual_prices,
                decision_buy_prices=pressured_buy_prices,
                decision_sell_prices=pressured_sell_prices,
                battery_spec=battery_spec,
                initial_soc_mwh=initial_soc_mwh,
                execution_horizon_hours=execution_horizon_hours,
                planning_horizon_hours=planning_horizon_hours,
                strategy_id=strategy_id,
                battery_label=battery_label,
                risk_multiplier=risk_multiplier,
                spread_threshold=spread_threshold,
                cvar_lambda=cvar_lambda,
                price_band_margin=price_band_margin,
                opportunity_score_gate=opportunity_score_gate,
                market_zone=market_zone,
                degradation_cost=degradation_cost,
                degradation_accounting_mode=degradation_accounting_mode,
                parameter_name=parameter_name,
                parameter_value=parameter_value,
                adaptive_triggered=adaptive_triggered,
                charge_opportunity_score_gate=charge_opportunity_score_gate,
                sell_opportunity_score_gate=sell_opportunity_score_gate,
                dispatch_power_scale=dispatch_power_scale,
                active_charge_opportunity_score_gate=active_charge_opportunity_score_gate,
                active_sell_opportunity_score_gate=active_sell_opportunity_score_gate,
                active_dispatch_power_scale=active_dispatch_power_scale,
                active_price_band_margin=active_price_band_margin,
                max_inventory_days=max_inventory_days,
                active_max_inventory_days=active_max_inventory_days,
                inventory_episode_days=inventory_episode_days,
                inventory_age_limit_triggered=candidate_inventory_age_triggered,
                regime_parameter_source=regime_parameter_source,
                regime_bucket=regime_bucket,
                terminal_soc_values=terminal_soc_values,
            )
            return (
                candidate_rows,
                candidate_ending_soc,
                candidate_inventory_age_triggered,
                _score_dispatch_decision_value(candidate_rows),
            )

        if opportunity_fallback_triggered:
            dispatch_rows, ending_soc, inventory_age_limit_triggered, _ = _run_opportunity_candidate(
                spread_buy_prices,
                spread_sell_prices,
            )
        else:
            opportunity_buy_prices, opportunity_sell_prices = _build_opportunity_gated_band_decision_prices(
                point_prices=point_prices,
                q30_prices=q30_prices,
                q50_prices=median_prices,
                q70_prices=upper_mid_prices,
                charge_opportunity_scores=charge_opportunity_scores,
                sell_opportunity_scores=discharge_gate_scores,
                sell_bias_scores=discharge_bias_scores,
                low_price_threshold=config.forecast.low_price_threshold_eur_per_mwh,
                battery_spec=battery_spec,
                initial_soc_mwh=initial_soc_mwh,
                degradation_cost=degradation_cost,
                degradation_accounting_mode=degradation_accounting_mode,
                spread_threshold=spread_threshold,
                charge_gate=charge_gate_to_use,
                sell_gate=sell_gate_to_use,
                soft_gate_delta=config.backtest.opportunity_soft_gate_delta,
                margin=margin_to_use,
                bias_scale=config.forecast.low_price_threshold_eur_per_mwh,
                regime_bucket=regime_bucket,
            )
            spread_rows, spread_ending_soc, spread_inventory_age_triggered, spread_score = _run_opportunity_candidate(
                spread_buy_prices,
                spread_sell_prices,
            )
            opportunity_rows, opportunity_ending_soc, opportunity_inventory_age_triggered, opportunity_score = _run_opportunity_candidate(
                opportunity_buy_prices,
                opportunity_sell_prices,
            )
            chooser_margin = max(10.0 * (spread_threshold + margin_to_use), 30.0)
            if opportunity_score > spread_score + chooser_margin:
                dispatch_rows = opportunity_rows
                ending_soc = opportunity_ending_soc
                inventory_age_limit_triggered = opportunity_inventory_age_triggered
            else:
                dispatch_rows = spread_rows
                ending_soc = spread_ending_soc
                inventory_age_limit_triggered = spread_inventory_age_triggered
                opportunity_fallback_triggered = True
    else:
        raise ValueError(f'Unsupported strategy id: {strategy_id}')

    if strategy_id != 'opportunity_gated_band_dispatch':
        opportunity_fallback_triggered = False
    for row in dispatch_rows:
        row['opportunity_fallback_triggered'] = '1' if opportunity_fallback_triggered else '0'
        row['degradation_cost_source'] = degradation_spec.cost_source
        row['resolved_degradation_cost_eur_per_mwh'] = _format_number(degradation_spec.resolved_cost_eur_per_mwh)
        row['resolved_degradation_cost_per_cycle_eur'] = _format_number(degradation_spec.resolved_degradation_cost_per_cycle_eur)
        row['resolved_degradation_cost_per_mwh_out_eur'] = _format_number(degradation_spec.resolved_degradation_cost_per_mwh_out_eur)

    daily_profit = sum(float(row['hourly_profit']) for row in dispatch_rows)
    total_degradation_cost = sum(float(row['hourly_degradation_cost']) for row in dispatch_rows)
    gross_profit_before_degradation = sum(float(row['gross_profit_before_degradation']) for row in dispatch_rows)
    throughput_mwh = sum(float(row['throughput_mwh']) for row in dispatch_rows)
    traded_hours = sum(1 for row in dispatch_rows if float(row['throughput_mwh']) > 0)
    executed_actual_prices = actual_prices[:execution_horizon_hours]
    daily_row = {
        'market': market_zone,
        'split': rows[0]['dataset_split'],
        'date': rows[0]['date'],
        'strategy_id': strategy_id,
        'battery_label': battery_label,
        'parameter_name': parameter_name,
        'parameter_value': _format_number(parameter_value),
        'risk_multiplier': _format_number(risk_multiplier),
        'spread_threshold_eur_per_mwh': _format_number(spread_threshold),
        'cvar_lambda': _format_number(cvar_lambda),
        'price_band_margin_eur_per_mwh': _format_number(price_band_margin),
        'active_price_band_margin_eur_per_mwh': _format_number(active_price_band_margin),
        'opportunity_score_gate': _format_number(opportunity_score_gate),
        'charge_opportunity_score_gate': _format_number(charge_opportunity_score_gate),
        'sell_opportunity_score_gate': _format_number(sell_opportunity_score_gate),
        'dispatch_power_scale': _format_number(dispatch_power_scale),
        'active_charge_opportunity_score_gate': _format_number(active_charge_opportunity_score_gate),
        'active_sell_opportunity_score_gate': _format_number(active_sell_opportunity_score_gate),
        'active_dispatch_power_scale': _format_number(active_dispatch_power_scale),
        'max_inventory_days': str(max_inventory_days),
        'active_max_inventory_days': str(active_max_inventory_days),
        'inventory_episode_days': str(inventory_episode_days),
        'inventory_age_limit_triggered': '1' if inventory_age_limit_triggered else '0',
        'regime_parameter_source': regime_parameter_source,
        'degradation_cost_eur_per_mwh': _format_number(degradation_cost),
        'degradation_accounting_mode': degradation_spec.accounting_mode,
        'degradation_cost_source': degradation_spec.cost_source,
        'resolved_degradation_cost_eur_per_mwh': _format_number(degradation_spec.resolved_cost_eur_per_mwh),
        'resolved_degradation_cost_per_cycle_eur': _format_number(degradation_spec.resolved_degradation_cost_per_cycle_eur),
        'resolved_degradation_cost_per_mwh_out_eur': _format_number(degradation_spec.resolved_degradation_cost_per_mwh_out_eur),
        'energy_capacity_mwh': _format_number(battery_spec.energy_capacity_mwh),
        'power_capacity_mw': _format_number(battery_spec.power_capacity_mw),
        'planning_horizon_hours': str(planning_horizon_hours),
        'execution_horizon_hours': str(execution_horizon_hours),
        'soc_start': _format_number(initial_soc_mwh),
        'soc_end': _format_number(ending_soc),
        'daily_profit': _format_number(daily_profit),
        'gross_profit_before_degradation': _format_number(gross_profit_before_degradation),
        'net_profit_after_degradation': _format_number(daily_profit),
        'total_degradation_cost': _format_number(total_degradation_cost),
        'throughput_mwh': _format_number(throughput_mwh),
        'degradation_billed_energy_mwh': _format_number(
            sum(
                degradation_billed_energy(float(row['charge']), float(row['discharge']), degradation_spec.accounting_mode)
                for row in dispatch_rows
            )
        ),
        'traded_hours': str(traded_hours),
        'profit_per_traded_mwh': '' if throughput_mwh == 0 else _format_number(daily_profit / throughput_mwh),
        'average_interval_width_80': _format_number(average_interval_width),
        'adaptive_risk_triggered': '1' if adaptive_triggered else '0',
        'opportunity_fallback_triggered': '1' if opportunity_fallback_triggered else '0',
        'actual_daily_spread': _format_number(max(executed_actual_prices) - min(executed_actual_prices)),
        'regime_bucket': regime_bucket,
        'charged_energy_mwh': _format_number(sum(float(row['charge']) for row in dispatch_rows)),
        'discharged_energy_mwh': _format_number(sum(float(row['discharge']) for row in dispatch_rows)),
        'actual_negative_price_hours': str(sum(1 for price in executed_actual_prices if price < config.forecast.negative_price_threshold_eur_per_mwh)),
        'actual_low_price_hours': str(sum(1 for price in executed_actual_prices if price <= config.forecast.low_price_threshold_eur_per_mwh)),
        'charged_hours_actual_lt_0': str(
            sum(
                1 for row in dispatch_rows
                if float(row['charge']) > 0 and float(row['actual_price']) < config.forecast.negative_price_threshold_eur_per_mwh
            )
        ),
        'charged_hours_actual_le_5': str(
            sum(
                1 for row in dispatch_rows
                if float(row['charge']) > 0 and float(row['actual_price']) <= config.forecast.low_price_threshold_eur_per_mwh
            )
        ),
        'charged_energy_actual_lt_0_mwh': _format_number(
            sum(
                float(row['charge']) for row in dispatch_rows
                if float(row['actual_price']) < config.forecast.negative_price_threshold_eur_per_mwh
            )
        ),
        'charged_energy_actual_le_5_mwh': _format_number(
            sum(
                float(row['charge']) for row in dispatch_rows
                if float(row['actual_price']) <= config.forecast.low_price_threshold_eur_per_mwh
            )
        ),
        'missed_negative_price_hours': str(
            sum(
                1 for row in dispatch_rows
                if float(row['charge']) <= 0 and float(row['actual_price']) < config.forecast.negative_price_threshold_eur_per_mwh
            )
        ),
        'missed_low_price_hours': str(
            sum(
                1 for row in dispatch_rows
                if float(row['charge']) <= 0 and float(row['actual_price']) <= config.forecast.low_price_threshold_eur_per_mwh
            )
        ),
        'false_charge_hours_gt_10': str(
            sum(
                1 for row in dispatch_rows
                if float(row['charge']) > 0 and float(row['actual_price']) > 10.0
            )
        ),
    }
    return {'hourly_rows': dispatch_rows, 'daily_row': daily_row, 'ending_soc': ending_soc}


def _optimize_dispatch_window(
    rows: list[dict[str, str]],
    actual_prices: list[float],
    decision_buy_prices: list[float],
    decision_sell_prices: list[float],
    battery_spec: BatterySpec,
    initial_soc_mwh: float,
    execution_horizon_hours: int,
    planning_horizon_hours: int,
    strategy_id: str,
    battery_label: str,
    risk_multiplier: float,
    spread_threshold: float,
    cvar_lambda: float,
    price_band_margin: float,
    opportunity_score_gate: float,
    market_zone: str,
    degradation_cost: float,
    degradation_accounting_mode: str,
    parameter_name: str,
    parameter_value: float,
    adaptive_triggered: bool,
    charge_opportunity_score_gate: float = 0.0,
    sell_opportunity_score_gate: float = 0.0,
    dispatch_power_scale: float = 1.0,
    active_charge_opportunity_score_gate: float | None = None,
    active_sell_opportunity_score_gate: float | None = None,
    active_dispatch_power_scale: float | None = None,
    active_price_band_margin: float | None = None,
    max_inventory_days: int = 0,
    active_max_inventory_days: int | None = None,
    inventory_episode_days: int = 0,
    inventory_age_limit_triggered: bool = False,
    regime_parameter_source: str = 'global',
    regime_bucket: str = 'normal',
    terminal_soc_values: dict[float, float] | None = None,
) -> tuple[list[dict[str, str]], float]:
    horizon = len(rows)
    resolution = _infer_resolution(battery_spec)
    states = _build_state_grid(battery_spec.energy_capacity_mwh, resolution)
    state_set = set(states)
    initial_soc = _snap_state(round(initial_soc_mwh, 6), states)

    effective_dispatch_power_scale = (
        dispatch_power_scale if active_dispatch_power_scale is None else active_dispatch_power_scale
    )
    scaled_power_capacity = max(battery_spec.power_capacity_mw * effective_dispatch_power_scale, resolution)
    actions = _build_action_grid(scaled_power_capacity, resolution)
    dp: list[dict[float, float]] = [{state: -math.inf for state in states} for _ in range(horizon + 1)]
    choice: list[dict[float, tuple[float, float]]] = [dict() for _ in range(horizon)]
    dp[0][initial_soc] = 0.0

    for hour_index in range(horizon):
        buy_price = decision_buy_prices[hour_index]
        sell_price = decision_sell_prices[hour_index]
        for soc in states:
            current_value = dp[hour_index][soc]
            if math.isinf(current_value):
                continue
            for action in actions:
                if action > 0:
                    next_soc_raw = soc + action * battery_spec.charge_efficiency
                    if next_soc_raw > battery_spec.energy_capacity_mwh + 1e-9:
                        continue
                    reward = degradation_reward(action, buy_price, degradation_cost, degradation_accounting_mode)
                elif action < 0:
                    discharge = -action
                    next_soc_raw = soc - discharge / battery_spec.discharge_efficiency
                    if next_soc_raw < -1e-9:
                        continue
                    reward = degradation_reward(action, sell_price, degradation_cost, degradation_accounting_mode)
                else:
                    next_soc_raw = soc
                    reward = 0.0

                next_soc = _snap_state(next_soc_raw, states)
                if next_soc not in state_set:
                    continue
                candidate_value = current_value + reward
                if candidate_value > dp[hour_index + 1][next_soc]:
                    dp[hour_index + 1][next_soc] = candidate_value
                    choice[hour_index][next_soc] = (soc, action)

    terminal_soc_values = terminal_soc_values or {}
    if terminal_soc_values:
        feasible_final_states = [
            state
            for state in states
            if not math.isinf(dp[horizon][state])
        ]
        if not feasible_final_states:
            raise ValueError('Unable to find a feasible dispatch under terminal SOC valuation.')
        final_soc = max(
            feasible_final_states,
            key=lambda state: dp[horizon][state] + terminal_soc_values.get(state, 0.0),
        )
    else:
        final_soc = initial_soc
        if math.isinf(dp[horizon][final_soc]):
            raise ValueError('Unable to find a feasible dispatch that returns to the initial SOC.')

    selected_actions: list[tuple[float, float, float]] = []
    current_soc = final_soc
    for hour_index in range(horizon - 1, -1, -1):
        previous_soc, action = choice[hour_index][current_soc]
        selected_actions.append((previous_soc, current_soc, action))
        current_soc = previous_soc
    selected_actions.reverse()

    dispatch_rows: list[dict[str, str]] = []
    executed_profit = 0.0
    executed_actions = selected_actions[:execution_horizon_hours]
    ending_soc = initial_soc

    for hour_index, (soc_start, soc_end, action) in enumerate(executed_actions):
        charge = max(action, 0.0)
        discharge = max(-action, 0.0)
        actual_price = actual_prices[hour_index]
        gross_profit = discharge * actual_price - charge * actual_price
        degradation_cost_penalty = degradation_penalty(charge, discharge, degradation_cost, degradation_accounting_mode)
        throughput = charge + discharge
        hourly_profit = gross_profit - degradation_cost_penalty
        executed_profit += hourly_profit
        ending_soc = soc_end
        row = rows[hour_index]
        dispatch_rows.append(
            {
                'market': market_zone,
                'split': row['dataset_split'],
                'date': row['date'],
                'hour': row['hour'],
                'utc_timestamp': row['utc_timestamp'],
                'cet_cest_timestamp': row['cet_cest_timestamp'],
                'strategy_id': strategy_id,
                'battery_label': battery_label,
                'parameter_name': parameter_name,
                'parameter_value': _format_number(parameter_value),
                'risk_multiplier': _format_number(risk_multiplier),
                'spread_threshold_eur_per_mwh': _format_number(spread_threshold),
                'cvar_lambda': _format_number(cvar_lambda),
                'price_band_margin_eur_per_mwh': _format_number(price_band_margin),
                'opportunity_score_gate': _format_number(opportunity_score_gate),
                'charge_opportunity_score_gate': _format_number(charge_opportunity_score_gate),
                'sell_opportunity_score_gate': _format_number(sell_opportunity_score_gate),
                'dispatch_power_scale': _format_number(dispatch_power_scale),
                'active_charge_opportunity_score_gate': _format_number(
                    charge_opportunity_score_gate if active_charge_opportunity_score_gate is None else active_charge_opportunity_score_gate
                ),
                'active_sell_opportunity_score_gate': _format_number(
                    sell_opportunity_score_gate if active_sell_opportunity_score_gate is None else active_sell_opportunity_score_gate
                ),
                'active_dispatch_power_scale': _format_number(
                    dispatch_power_scale if active_dispatch_power_scale is None else active_dispatch_power_scale
                ),
                'active_price_band_margin_eur_per_mwh': _format_number(
                    price_band_margin if active_price_band_margin is None else active_price_band_margin
                ),
                'max_inventory_days': str(max_inventory_days),
                'active_max_inventory_days': str(
                    max_inventory_days if active_max_inventory_days is None else active_max_inventory_days
                ),
                'inventory_episode_days': str(inventory_episode_days),
                'inventory_age_limit_triggered': '1' if inventory_age_limit_triggered else '0',
                'regime_parameter_source': regime_parameter_source,
                'regime_bucket': regime_bucket,
                'degradation_cost_eur_per_mwh': _format_number(degradation_cost),
                'degradation_accounting_mode': degradation_accounting_mode,
                'planning_horizon_hours': str(planning_horizon_hours),
                'execution_horizon_hours': str(execution_horizon_hours),
                'actual_price': _format_number(actual_price),
                'decision_buy_price': _format_number(decision_buy_prices[hour_index]),
                'decision_sell_price': _format_number(decision_sell_prices[hour_index]),
                'adaptive_risk_triggered': '1' if adaptive_triggered else '0',
                'charge': _format_number(charge),
                'discharge': _format_number(discharge),
                'throughput_mwh': _format_number(throughput),
                'degradation_billed_energy_mwh': _format_number(
                    degradation_billed_energy(charge, discharge, degradation_accounting_mode)
                ),
                'soc_start': _format_number(soc_start),
                'soc': _format_number(soc_end),
                'gross_profit_before_degradation': _format_number(gross_profit),
                'net_profit_after_degradation': _format_number(hourly_profit),
                'hourly_degradation_cost': _format_number(degradation_cost_penalty),
                'hourly_profit': _format_number(hourly_profit),
                'daily_profit': '0',
            }
        )
    if dispatch_rows:
        dispatch_rows[-1]['daily_profit'] = _format_number(executed_profit)
    return dispatch_rows, ending_soc


def _optimize_dispatch_window_scenarios(
    rows: list[dict[str, str]],
    actual_prices: list[float],
    scenario_prices: list[list[float]],
    battery_spec: BatterySpec,
    initial_soc_mwh: float,
    execution_horizon_hours: int,
    planning_horizon_hours: int,
    strategy_id: str,
    battery_label: str,
    risk_multiplier: float,
    spread_threshold: float,
    cvar_lambda: float,
    price_band_margin: float,
    opportunity_score_gate: float,
    market_zone: str,
    degradation_cost: float,
    degradation_accounting_mode: str,
    parameter_name: str,
    parameter_value: float,
    adaptive_triggered: bool,
    risk_quantile: float,
    charge_opportunity_score_gate: float = 0.0,
    sell_opportunity_score_gate: float = 0.0,
    dispatch_power_scale: float = 1.0,
    active_charge_opportunity_score_gate: float | None = None,
    active_sell_opportunity_score_gate: float | None = None,
    active_dispatch_power_scale: float | None = None,
    active_price_band_margin: float | None = None,
    regime_parameter_source: str = 'global',
    regime_bucket: str = 'normal',
) -> tuple[list[dict[str, str]], float]:
    horizon = len(rows)
    resolution = _infer_resolution(battery_spec)
    states = _build_state_grid(battery_spec.energy_capacity_mwh, resolution)
    state_set = set(states)
    initial_soc = _snap_state(round(initial_soc_mwh, 6), states)
    effective_dispatch_power_scale = (
        dispatch_power_scale if active_dispatch_power_scale is None else active_dispatch_power_scale
    )
    scaled_power_capacity = max(battery_spec.power_capacity_mw * effective_dispatch_power_scale, resolution)
    action_grid = _build_scenario_action_grid(scaled_power_capacity, resolution)
    tail_count = max(1, int(math.ceil(len(scenario_prices) * _safe_risk_quantile(risk_quantile))))

    beam: dict[float, list[dict[str, object]]] = {
        initial_soc: [
            {
                'scenario_profits': tuple(0.0 for _ in scenario_prices),
                'actions': (),
            }
        ]
    }

    for hour_index in range(horizon):
        next_beam: dict[float, list[dict[str, object]]] = {}
        for soc, candidates in beam.items():
            for candidate in candidates:
                scenario_profits = tuple(float(value) for value in candidate['scenario_profits'])  # type: ignore[index]
                actions = tuple(float(value) for value in candidate['actions'])  # type: ignore[index]
                for action in action_grid:
                    next_soc_raw = _next_soc(soc, action, battery_spec)
                    if next_soc_raw is None:
                        continue
                    next_soc = _snap_state(next_soc_raw, states)
                    if next_soc not in state_set:
                        continue
                    updated_profits = tuple(
                        scenario_profit + _scenario_reward(
                            action,
                            scenario_price_path[hour_index],
                            degradation_cost,
                            degradation_accounting_mode,
                        )
                        for scenario_profit, scenario_price_path in zip(scenario_profits, scenario_prices, strict=False)
                    )
                    next_beam.setdefault(next_soc, []).append(
                        {
                            'scenario_profits': updated_profits,
                            'actions': actions + (action,),
                        }
                    )

        beam = {
            soc: _prune_scenario_candidates(candidates, cvar_lambda, tail_count)
            for soc, candidates in next_beam.items()
        }

    final_candidates = beam.get(initial_soc, [])
    if not final_candidates:
        raise ValueError('Unable to find a feasible scenario dispatch that returns to the initial SOC.')
    best_candidate = max(
        final_candidates,
        key=lambda candidate: _scenario_objective(
            tuple(float(value) for value in candidate['scenario_profits']),  # type: ignore[index]
            cvar_lambda,
            tail_count,
        ),
    )

    selected_actions = tuple(float(value) for value in best_candidate['actions'])  # type: ignore[index]
    dispatch_rows: list[dict[str, str]] = []
    executed_profit = 0.0
    current_soc = initial_soc
    ending_soc = initial_soc
    mean_scenario_prices = [
        sum(path[hour_index] for path in scenario_prices) / len(scenario_prices)
        for hour_index in range(horizon)
    ]

    for hour_index, action in enumerate(selected_actions[:execution_horizon_hours]):
        next_soc_raw = _next_soc(current_soc, action, battery_spec)
        next_soc = _snap_state(current_soc if next_soc_raw is None else next_soc_raw, states)
        charge = max(action, 0.0)
        discharge = max(-action, 0.0)
        actual_price = actual_prices[hour_index]
        gross_profit = discharge * actual_price - charge * actual_price
        degradation_cost_penalty = degradation_penalty(charge, discharge, degradation_cost, degradation_accounting_mode)
        throughput = charge + discharge
        hourly_profit = gross_profit - degradation_cost_penalty
        executed_profit += hourly_profit
        ending_soc = next_soc
        row = rows[hour_index]
        dispatch_rows.append(
            {
                'market': market_zone,
                'split': row['dataset_split'],
                'date': row['date'],
                'hour': row['hour'],
                'utc_timestamp': row['utc_timestamp'],
                'cet_cest_timestamp': row['cet_cest_timestamp'],
                'strategy_id': strategy_id,
                'battery_label': battery_label,
                'parameter_name': parameter_name,
                'parameter_value': _format_number(parameter_value),
                'risk_multiplier': _format_number(risk_multiplier),
                'spread_threshold_eur_per_mwh': _format_number(spread_threshold),
                'cvar_lambda': _format_number(cvar_lambda),
                'price_band_margin_eur_per_mwh': _format_number(price_band_margin),
                'opportunity_score_gate': _format_number(opportunity_score_gate),
                'charge_opportunity_score_gate': _format_number(charge_opportunity_score_gate),
                'sell_opportunity_score_gate': _format_number(sell_opportunity_score_gate),
                'dispatch_power_scale': _format_number(dispatch_power_scale),
                'active_charge_opportunity_score_gate': _format_number(
                    charge_opportunity_score_gate if active_charge_opportunity_score_gate is None else active_charge_opportunity_score_gate
                ),
                'active_sell_opportunity_score_gate': _format_number(
                    sell_opportunity_score_gate if active_sell_opportunity_score_gate is None else active_sell_opportunity_score_gate
                ),
                'active_dispatch_power_scale': _format_number(
                    dispatch_power_scale if active_dispatch_power_scale is None else active_dispatch_power_scale
                ),
                'active_price_band_margin_eur_per_mwh': _format_number(
                    price_band_margin if active_price_band_margin is None else active_price_band_margin
                ),
                'regime_parameter_source': regime_parameter_source,
                'regime_bucket': regime_bucket,
                'degradation_cost_eur_per_mwh': _format_number(degradation_cost),
                'degradation_accounting_mode': degradation_accounting_mode,
                'planning_horizon_hours': str(planning_horizon_hours),
                'execution_horizon_hours': str(execution_horizon_hours),
                'actual_price': _format_number(actual_price),
                'decision_buy_price': _format_number(mean_scenario_prices[hour_index]),
                'decision_sell_price': _format_number(mean_scenario_prices[hour_index]),
                'adaptive_risk_triggered': '1' if adaptive_triggered else '0',
                'charge': _format_number(charge),
                'discharge': _format_number(discharge),
                'throughput_mwh': _format_number(throughput),
                'degradation_billed_energy_mwh': _format_number(
                    degradation_billed_energy(charge, discharge, degradation_accounting_mode)
                ),
                'soc_start': _format_number(current_soc),
                'soc': _format_number(next_soc),
                'gross_profit_before_degradation': _format_number(gross_profit),
                'net_profit_after_degradation': _format_number(hourly_profit),
                'hourly_degradation_cost': _format_number(degradation_cost_penalty),
                'hourly_profit': _format_number(hourly_profit),
                'daily_profit': '0',
            }
        )
        current_soc = next_soc
    if dispatch_rows:
        dispatch_rows[-1]['daily_profit'] = _format_number(executed_profit)
    return dispatch_rows, ending_soc


def _safe_risk_quantile(risk_quantile: float) -> float:
    return min(max(risk_quantile, 1e-6), 1.0)


def _build_scenario_action_grid(power_capacity: float, resolution: float) -> list[float]:
    half_step = round(round((power_capacity / 2.0) / resolution) * resolution, 6)
    coarse_values = {
        0.0,
        round(power_capacity, 6),
        round(-power_capacity, 6),
    }
    if half_step > 0:
        coarse_values.add(half_step)
        coarse_values.add(-half_step)
    return sorted(coarse_values)


def _next_soc(
    soc: float,
    action: float,
    battery_spec: BatterySpec,
) -> float | None:
    if action > 0:
        next_soc = soc + action * battery_spec.charge_efficiency
        if next_soc > battery_spec.energy_capacity_mwh + 1e-9:
            return None
        return next_soc
    if action < 0:
        discharge = -action
        next_soc = soc - discharge / battery_spec.discharge_efficiency
        if next_soc < -1e-9:
            return None
        return next_soc
    return soc


def _scenario_reward(
    action: float,
    scenario_price: float,
    degradation_cost: float,
    degradation_accounting_mode: str = 'both_side_throughput',
) -> float:
    return degradation_reward(action, scenario_price, degradation_cost, degradation_accounting_mode)


def _scenario_objective(
    scenario_profits: tuple[float, ...],
    cvar_lambda: float,
    tail_count: int,
) -> float:
    expected_profit = sum(scenario_profits) / len(scenario_profits)
    scenario_losses = sorted((max(-profit, 0.0) for profit in scenario_profits), reverse=True)
    downside_cvar = sum(scenario_losses[:tail_count]) / tail_count if scenario_losses else 0.0
    return expected_profit - cvar_lambda * downside_cvar


def _prune_scenario_candidates(
    candidates: list[dict[str, object]],
    cvar_lambda: float,
    tail_count: int,
) -> list[dict[str, object]]:
    ranked = sorted(
        candidates,
        key=lambda candidate: (
            _scenario_objective(
                tuple(float(value) for value in candidate['scenario_profits']),  # type: ignore[index]
                cvar_lambda,
                tail_count,
            ),
            sum(float(value) for value in candidate['scenario_profits']),  # type: ignore[index]
        ),
        reverse=True,
    )
    return ranked[:SCENARIO_BEAM_WIDTH]


def _select_quantile_parameter(
    split_market: dict[str, list[dict[str, str]]],
    config: ProjectConfig,
) -> dict[str, str]:
    candidates: list[dict[str, str]] = []
    for multiplier in config.backtest.risk_multiplier_grid:
        summary = _evaluate_strategy_parameter(
            split_market=split_market,
            split_name=config.backtest.tuning_split,
            strategy_id='quantile_conservative',
            battery_spec=config.battery,
            config=config,
            risk_multiplier=multiplier,
            spread_threshold=0.0,
            cvar_lambda=0.0,
            price_band_margin=0.0,
            opportunity_score_gate=0.0,
            parameter_name='risk_multiplier',
            parameter_value=multiplier,
            adaptive_interval_width_threshold=_compute_interval_width_threshold(split_market, config),
        )
        candidates.append(summary)
    return _select_best_candidate(candidates, config.backtest.strategy_selection_metric)


def _select_spread_threshold_parameter(
    split_market: dict[str, list[dict[str, str]]],
    config: ProjectConfig,
) -> dict[str, str]:
    candidates: list[dict[str, str]] = []
    for threshold in config.backtest.spread_threshold_grid_eur_per_mwh:
        summary = _evaluate_strategy_parameter(
            split_market=split_market,
            split_name=config.backtest.tuning_split,
            strategy_id='spread_threshold',
            battery_spec=config.battery,
            config=config,
            risk_multiplier=1.0,
            spread_threshold=threshold,
            cvar_lambda=0.0,
            price_band_margin=0.0,
            opportunity_score_gate=0.0,
            parameter_name='spread_threshold_eur_per_mwh',
            parameter_value=threshold,
            adaptive_interval_width_threshold=_compute_interval_width_threshold(split_market, config),
        )
        candidates.append(summary)
    return _select_best_candidate(candidates, config.backtest.strategy_selection_metric)


def _select_spread_capture_parameter(
    split_market: dict[str, list[dict[str, str]]],
    config: ProjectConfig,
    side_signal_thresholds: dict[str, float],
) -> dict[str, str]:
    candidates: list[dict[str, str]] = []
    for threshold in config.backtest.spread_threshold_grid_eur_per_mwh:
        summary = _evaluate_strategy_parameter(
            split_market=split_market,
            split_name=config.backtest.tuning_split,
            strategy_id='spread_capture_dispatch',
            battery_spec=config.battery,
            config=config,
            risk_multiplier=1.0,
            spread_threshold=threshold,
            cvar_lambda=0.0,
            price_band_margin=0.0,
            opportunity_score_gate=0.0,
            parameter_name='spread_threshold_eur_per_mwh',
            parameter_value=threshold,
            adaptive_interval_width_threshold=_compute_interval_width_threshold(split_market, config),
            side_signal_thresholds=side_signal_thresholds,
        )
        candidates.append(summary)
    return _select_best_candidate(candidates, config.backtest.strategy_selection_metric)


def _select_cycle_spread_parameter(
    split_market: dict[str, list[dict[str, str]]],
    config: ProjectConfig,
    side_signal_thresholds: dict[str, float],
) -> dict[str, str]:
    candidates: list[dict[str, str]] = []
    for threshold in config.backtest.spread_threshold_grid_eur_per_mwh:
        summary = _evaluate_strategy_parameter(
            split_market=split_market,
            split_name=config.backtest.tuning_split,
            strategy_id='cycle_spread_dispatch',
            battery_spec=config.battery,
            config=config,
            risk_multiplier=1.0,
            spread_threshold=threshold,
            cvar_lambda=0.0,
            price_band_margin=0.0,
            opportunity_score_gate=0.0,
            parameter_name='spread_threshold_eur_per_mwh',
            parameter_value=threshold,
            adaptive_interval_width_threshold=_compute_interval_width_threshold(split_market, config),
            side_signal_thresholds=side_signal_thresholds,
        )
        candidates.append(summary)
    return _select_best_candidate(candidates, config.backtest.strategy_selection_metric)


def _select_cvar_parameter(
    split_market: dict[str, list[dict[str, str]]],
    config: ProjectConfig,
    adaptive_interval_width_threshold: float,
) -> dict[str, str]:
    candidates: list[dict[str, str]] = []
    for cvar_lambda in config.backtest.cvar_lambda_grid:
        summary = _evaluate_strategy_parameter(
            split_market=split_market,
            split_name=config.backtest.tuning_split,
            strategy_id='scenario_cvar_dispatch',
            battery_spec=config.battery,
            config=config,
            risk_multiplier=1.0,
            spread_threshold=0.0,
            cvar_lambda=cvar_lambda,
            price_band_margin=0.0,
            opportunity_score_gate=0.0,
            parameter_name='cvar_lambda',
            parameter_value=cvar_lambda,
            adaptive_interval_width_threshold=adaptive_interval_width_threshold,
        )
        candidates.append(summary)
    return _select_best_candidate(candidates, config.backtest.strategy_selection_metric)


def _select_price_band_parameter(
    split_market: dict[str, list[dict[str, str]]],
    config: ProjectConfig,
    adaptive_interval_width_threshold: float,
) -> dict[str, str]:
    candidates: list[dict[str, str]] = []
    for margin in config.backtest.price_band_margin_grid_eur_per_mwh:
        summary = _evaluate_strategy_parameter(
            split_market=split_market,
            split_name=config.backtest.tuning_split,
            strategy_id='price_band_dispatch',
            battery_spec=config.battery,
            config=config,
            risk_multiplier=1.0,
            spread_threshold=0.0,
            cvar_lambda=0.0,
            price_band_margin=margin,
            opportunity_score_gate=0.0,
            parameter_name='price_band_margin_eur_per_mwh',
            parameter_value=margin,
            adaptive_interval_width_threshold=adaptive_interval_width_threshold,
        )
        candidates.append(summary)
    return _select_best_candidate(candidates, config.backtest.strategy_selection_metric)


def _select_opportunity_gated_parameter(
    split_market: dict[str, list[dict[str, str]]],
    config: ProjectConfig,
    adaptive_interval_width_threshold: float,
    side_signal_thresholds: dict[str, float],
    base_spread_threshold: float,
    baseline_profit_per_traded_mwh: float,
) -> dict[str, str]:
    candidates: list[dict[str, str]] = []
    for charge_gate in config.backtest.charge_opportunity_score_gate_grid:
        for sell_gate in config.backtest.sell_opportunity_score_gate_grid:
            for margin in config.backtest.price_band_margin_grid_eur_per_mwh:
                for dispatch_power_scale in config.backtest.dispatch_power_scale_grid:
                    for max_inventory_days in config.backtest.max_inventory_days_grid:
                        summary = _evaluate_strategy_parameter(
                            split_market=split_market,
                            split_name=config.backtest.tuning_split,
                            strategy_id='opportunity_gated_band_dispatch',
                            battery_spec=config.battery,
                            config=config,
                            risk_multiplier=1.0,
                            spread_threshold=base_spread_threshold,
                            cvar_lambda=0.0,
                            price_band_margin=margin,
                            opportunity_score_gate=charge_gate,
                            charge_opportunity_score_gate=charge_gate,
                            sell_opportunity_score_gate=sell_gate,
                            dispatch_power_scale=dispatch_power_scale,
                            max_inventory_days=max_inventory_days,
                            parameter_name='charge_opportunity_score_gate',
                            parameter_value=charge_gate,
                            adaptive_interval_width_threshold=adaptive_interval_width_threshold,
                            side_signal_thresholds=side_signal_thresholds,
                        )
                        summary['spread_threshold_eur_per_mwh'] = _format_number(base_spread_threshold)
                        summary['price_band_margin_eur_per_mwh'] = _format_number(margin)
                        summary['opportunity_score_gate'] = _format_number(charge_gate)
                        summary['charge_opportunity_score_gate'] = _format_number(charge_gate)
                        summary['sell_opportunity_score_gate'] = _format_number(sell_gate)
                        summary['dispatch_power_scale'] = _format_number(dispatch_power_scale)
                        summary['max_inventory_days'] = str(max_inventory_days)
                        candidates.append(summary)
    selected = _select_best_candidate(candidates, config.backtest.strategy_selection_metric)
    selected['parameter_name'] = 'charge_opportunity_score_gate'
    selected['parameter_value'] = str(selected.get('charge_opportunity_score_gate', selected.get('parameter_value', '')))
    selected['opportunity_score_gate'] = str(selected.get('charge_opportunity_score_gate', ''))
    return selected


def _attach_regime_specific_opportunity_parameters(
    split_market: dict[str, list[dict[str, str]]],
    config: ProjectConfig,
    adaptive_interval_width_threshold: float,
    side_signal_thresholds: dict[str, float],
    base_spread_threshold: float,
    baseline_profit_per_traded_mwh: float,
    global_selection: dict[str, str],
    regime_context: dict[str, object] | None,
) -> dict[str, str]:
    selection = dict(global_selection)
    if selection.get('strategy_id') != 'opportunity_gated_band_dispatch':
        return selection
    if regime_context is None:
        selection['regime_parameters'] = {}
        return selection

    regimes_by_split = regime_context.get('regimes_by_split', {})
    if not isinstance(regimes_by_split, dict):
        selection['regime_parameters'] = {}
        return selection
    validation_regimes = regimes_by_split.get(config.backtest.tuning_split, {})
    if not isinstance(validation_regimes, dict):
        selection['regime_parameters'] = {}
        return selection

    global_charge_gate = float(selection.get('charge_opportunity_score_gate', selection.get('opportunity_score_gate', selection.get('parameter_value', '0'))) or '0')
    global_sell_gate = float(selection.get('sell_opportunity_score_gate', global_charge_gate) or global_charge_gate)
    global_margin = float(selection.get('price_band_margin_eur_per_mwh', '0') or '0')
    global_dispatch_power_scale = float(selection.get('dispatch_power_scale', '1') or '1')
    global_max_inventory_days = int(float(selection.get('max_inventory_days', '0') or '0'))

    regime_parameters: dict[str, dict[str, str]] = {}
    regime_day_counts: dict[str, int] = {}
    for regime_name in ('uncertain_stress', 'negative_price_heavy', 'spread_rich', 'normal'):
        regime_dates = sorted(
            day_key
            for day_key, bucket in validation_regimes.items()
            if bucket == regime_name
        )
        regime_day_counts[regime_name] = len(regime_dates)
        if len(regime_dates) < config.backtest.regime_min_validation_days:
            continue

        candidates: list[dict[str, str]] = []
        seen_parameter_keys: set[tuple[float, float, float, float, int]] = set()
        for charge_gate in config.backtest.charge_opportunity_score_gate_grid:
            for sell_gate in config.backtest.sell_opportunity_score_gate_grid:
                for margin in config.backtest.price_band_margin_grid_eur_per_mwh:
                    for dispatch_power_scale in config.backtest.dispatch_power_scale_grid:
                        (
                            guarded_charge_gate,
                            guarded_sell_gate,
                            guarded_margin,
                            guarded_dispatch_power_scale,
                            guarded_max_inventory_days,
                        ) = _apply_opportunity_regime_guardrails(
                            regime_bucket=regime_name,
                            charge_gate=charge_gate,
                            sell_gate=sell_gate,
                            margin=margin,
                            dispatch_power_scale=dispatch_power_scale,
                            max_inventory_days=global_max_inventory_days,
                            base_charge_gate=global_charge_gate,
                            base_sell_gate=global_sell_gate,
                            base_margin=global_margin,
                            base_dispatch_power_scale=global_dispatch_power_scale,
                            base_max_inventory_days=global_max_inventory_days,
                        )
                        parameter_key = (
                            guarded_charge_gate,
                            guarded_sell_gate,
                            guarded_margin,
                            guarded_dispatch_power_scale,
                            guarded_max_inventory_days,
                        )
                        if parameter_key in seen_parameter_keys:
                            continue
                        seen_parameter_keys.add(parameter_key)
                        summary = _evaluate_strategy_parameter(
                            split_market=split_market,
                            split_name=config.backtest.tuning_split,
                            strategy_id='opportunity_gated_band_dispatch',
                            battery_spec=config.battery,
                            config=config,
                            risk_multiplier=1.0,
                            spread_threshold=base_spread_threshold,
                            cvar_lambda=0.0,
                            price_band_margin=global_margin,
                            opportunity_score_gate=global_charge_gate,
                            charge_opportunity_score_gate=global_charge_gate,
                            sell_opportunity_score_gate=global_sell_gate,
                            dispatch_power_scale=global_dispatch_power_scale,
                            max_inventory_days=global_max_inventory_days,
                            parameter_name='charge_opportunity_score_gate',
                            parameter_value=guarded_charge_gate,
                            adaptive_interval_width_threshold=adaptive_interval_width_threshold,
                            side_signal_thresholds=side_signal_thresholds,
                            regime_context=regime_context,
                            regime_parameters={
                                regime_name: {
                                    'charge_opportunity_score_gate': _format_number(guarded_charge_gate),
                                    'sell_opportunity_score_gate': _format_number(guarded_sell_gate),
                                    'price_band_margin_eur_per_mwh': _format_number(guarded_margin),
                                    'dispatch_power_scale': _format_number(guarded_dispatch_power_scale),
                                    'max_inventory_days': str(guarded_max_inventory_days),
                                    'regime_parameter_source': 'regime_specific',
                                }
                            },
                            date_filter=set(regime_dates),
                        )
                        summary['strategy_id'] = 'opportunity_gated_band_dispatch'
                        summary['parameter_name'] = 'charge_opportunity_score_gate'
                        summary['parameter_value'] = _format_number(guarded_charge_gate)
                        summary['spread_threshold_eur_per_mwh'] = _format_number(base_spread_threshold)
                        summary['price_band_margin_eur_per_mwh'] = _format_number(guarded_margin)
                        summary['opportunity_score_gate'] = _format_number(guarded_charge_gate)
                        summary['charge_opportunity_score_gate'] = _format_number(guarded_charge_gate)
                        summary['sell_opportunity_score_gate'] = _format_number(guarded_sell_gate)
                        summary['dispatch_power_scale'] = _format_number(guarded_dispatch_power_scale)
                        summary['max_inventory_days'] = str(guarded_max_inventory_days)
                        summary['regime_bucket'] = regime_name
                        summary['regime_parameter_source'] = 'regime_specific'
                        candidates.append(summary)

        if not candidates:
            continue
        best_candidate = _select_best_candidate(candidates, config.backtest.strategy_selection_metric)
        regime_parameters[regime_name] = {
            'charge_opportunity_score_gate': str(best_candidate.get('charge_opportunity_score_gate', '')),
            'sell_opportunity_score_gate': str(best_candidate.get('sell_opportunity_score_gate', '')),
            'price_band_margin_eur_per_mwh': str(best_candidate.get('price_band_margin_eur_per_mwh', '')),
            'dispatch_power_scale': str(best_candidate.get('dispatch_power_scale', '')),
            'max_inventory_days': str(best_candidate.get('max_inventory_days', '0')),
            'regime_parameter_source': 'regime_specific',
            'validation_days': str(regime_day_counts[regime_name]),
            'validation_profit': str(best_candidate.get('net_profit_after_degradation', '')),
            'validation_max_drawdown': str(best_candidate.get('max_drawdown', '')),
        }

    selection['regime_parameters'] = regime_parameters
    selection['validation_regime_day_counts'] = regime_day_counts
    selection['regime_specific_day_count'] = sum(
        regime_day_counts.get(name, 0)
        for name in regime_parameters
    )
    if regime_parameters:
        recomputed = _evaluate_strategy_parameter(
            split_market=split_market,
            split_name=config.backtest.tuning_split,
            strategy_id='opportunity_gated_band_dispatch',
            battery_spec=config.battery,
            config=config,
            risk_multiplier=1.0,
            spread_threshold=base_spread_threshold,
            cvar_lambda=0.0,
            price_band_margin=global_margin,
            opportunity_score_gate=global_charge_gate,
            charge_opportunity_score_gate=global_charge_gate,
            sell_opportunity_score_gate=global_sell_gate,
            dispatch_power_scale=global_dispatch_power_scale,
            max_inventory_days=global_max_inventory_days,
            parameter_name='charge_opportunity_score_gate',
            parameter_value=global_charge_gate,
            adaptive_interval_width_threshold=adaptive_interval_width_threshold,
            side_signal_thresholds=side_signal_thresholds,
            regime_context=regime_context,
            regime_parameters=regime_parameters,
        )
        selection.update(recomputed)
        selection['strategy_id'] = 'opportunity_gated_band_dispatch'
        selection['parameter_name'] = 'charge_opportunity_score_gate'
        selection['parameter_value'] = _format_number(global_charge_gate)
        selection['spread_threshold_eur_per_mwh'] = _format_number(base_spread_threshold)
        selection['price_band_margin_eur_per_mwh'] = _format_number(global_margin)
        selection['opportunity_score_gate'] = _format_number(global_charge_gate)
        selection['charge_opportunity_score_gate'] = _format_number(global_charge_gate)
        selection['sell_opportunity_score_gate'] = _format_number(global_sell_gate)
        selection['dispatch_power_scale'] = _format_number(global_dispatch_power_scale)
        selection['max_inventory_days'] = str(global_max_inventory_days)
        selection['regime_parameters'] = regime_parameters
        selection['validation_regime_day_counts'] = regime_day_counts
        selection['regime_specific_day_count'] = sum(
            regime_day_counts.get(name, 0)
            for name in regime_parameters
        )
    return selection


def _evaluate_strategy_parameter(
    split_market: dict[str, list[dict[str, str]]],
    split_name: str,
    strategy_id: str,
    battery_spec: BatterySpec,
    config: ProjectConfig,
    risk_multiplier: float,
    spread_threshold: float,
    cvar_lambda: float,
    price_band_margin: float,
    opportunity_score_gate: float,
    parameter_name: str,
    parameter_value: float,
    adaptive_interval_width_threshold: float,
    side_signal_thresholds: dict[str, float] | None = None,
    charge_opportunity_score_gate: float | None = None,
    sell_opportunity_score_gate: float | None = None,
    dispatch_power_scale: float = 1.0,
    max_inventory_days: int = 0,
    regime_context: dict[str, object] | None = None,
    regime_parameters: dict[str, dict[str, str]] | None = None,
    date_filter: set[str] | None = None,
) -> dict[str, str]:
    charge_gate = opportunity_score_gate if charge_opportunity_score_gate is None else charge_opportunity_score_gate
    sell_gate = charge_gate if sell_opportunity_score_gate is None else sell_opportunity_score_gate
    simulation = _simulate_strategy_split(
        split_rows=split_market.get(split_name, []),
        strategy_id=strategy_id,
        battery_spec=battery_spec,
        config=config,
        risk_multiplier=risk_multiplier,
        spread_threshold=spread_threshold,
        cvar_lambda=cvar_lambda,
        price_band_margin=price_band_margin,
        opportunity_score_gate=charge_gate,
        battery_label='base',
        market_zone=config.market.zone,
        degradation_cost=config.backtest.degradation_cost_eur_per_mwh,
        degradation_accounting_mode=config.backtest.degradation_accounting_mode,
        parameter_name=parameter_name,
        parameter_value=parameter_value,
        adaptive_interval_width_threshold=adaptive_interval_width_threshold,
        side_signal_thresholds=side_signal_thresholds or {},
        charge_opportunity_score_gate=charge_gate,
        sell_opportunity_score_gate=sell_gate,
        dispatch_power_scale=dispatch_power_scale,
        max_inventory_days=max_inventory_days,
        regime_context=regime_context,
        regime_parameters=regime_parameters,
    )
    daily_rows = simulation['daily_rows']
    if date_filter is not None:
        daily_rows = [row for row in daily_rows if row.get('date', '') in date_filter]
    summary_rows = _summarize_daily_results(
        daily_rows,
        group_keys=('split', 'strategy_id', 'parameter_name', 'parameter_value'),
    )
    if not summary_rows:
        raise ValueError(f'No tuning result available for {strategy_id} on split {split_name}.')
    summary = dict(summary_rows[0])
    summary['risk_multiplier'] = _format_number(risk_multiplier)
    summary['spread_threshold_eur_per_mwh'] = _format_number(spread_threshold)
    summary['cvar_lambda'] = _format_number(cvar_lambda)
    summary['price_band_margin_eur_per_mwh'] = _format_number(price_band_margin)
    summary['opportunity_score_gate'] = _format_number(charge_gate)
    summary['charge_opportunity_score_gate'] = _format_number(charge_gate)
    summary['sell_opportunity_score_gate'] = _format_number(sell_gate)
    summary['dispatch_power_scale'] = _format_number(dispatch_power_scale)
    summary['max_inventory_days'] = str(max_inventory_days)
    regime_specific_days = sum(1 for row in daily_rows if row.get('regime_parameter_source', 'global') == 'regime_specific')
    summary['regime_specific_day_share'] = (
        ''
        if not daily_rows
        else _format_number(regime_specific_days / len(daily_rows))
    )
    return summary


def _select_deployable_strategy(
    selections: list[dict[str, str]],
    config: ProjectConfig,
) -> dict[str, str]:
    deployable_candidates = [
        row for row in selections
        if row.get('strategy_id') in config.backtest.deployable_strategy_ids
    ]
    return _select_best_candidate(deployable_candidates, config.backtest.strategy_selection_metric)


def _select_best_candidate(
    candidates: list[dict[str, str]],
    selection_metric: str,
) -> dict[str, str]:
    if not candidates:
        raise ValueError('No candidate strategy result available for selection.')
    return max(
        candidates,
        key=lambda row: (
            float(row.get(selection_metric, row.get('total_profit', '0')) or '0'),
            -float(row.get('max_drawdown', '0') or '0'),
            -float(row.get('traded_days', '0') or '0'),
            float(row.get('profit_per_traded_mwh', '0') or '0'),
        ),
    )


def _run_risk_sensitivity(
    split_market: dict[str, list[dict[str, str]]],
    config: ProjectConfig,
    side_signal_thresholds: dict[str, float],
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    adaptive_interval_width_threshold = _compute_interval_width_threshold(split_market, config)
    for split_name in ('test', 'stress_test'):
        split_rows = split_market.get(split_name, [])
        for cvar_lambda in config.backtest.cvar_lambda_grid:
            simulation = _simulate_strategy_split(
                split_rows=split_rows,
                strategy_id='scenario_cvar_dispatch',
                battery_spec=config.battery,
                config=config,
                risk_multiplier=1.0,
                spread_threshold=0.0,
                cvar_lambda=cvar_lambda,
                price_band_margin=0.0,
                opportunity_score_gate=0.0,
                battery_label='base',
                market_zone=config.market.zone,
                degradation_cost=config.backtest.degradation_cost_eur_per_mwh,
                degradation_accounting_mode=config.backtest.degradation_accounting_mode,
                parameter_name='cvar_lambda',
                parameter_value=cvar_lambda,
                adaptive_interval_width_threshold=adaptive_interval_width_threshold,
                side_signal_thresholds=side_signal_thresholds,
            )
            summary = _summarize_daily_results(simulation['daily_rows'], group_keys=('split', 'parameter_name', 'parameter_value'))
            for row in summary:
                row['market'] = config.market.zone
                row['strategy_id'] = 'scenario_cvar_dispatch'
                row['cvar_lambda'] = _format_number(cvar_lambda)
                rows.append(row)
    return rows


def _run_battery_sensitivity(
    split_market: dict[str, list[dict[str, str]]],
    config: ProjectConfig,
    selected_cvar_lambda: float,
    adaptive_interval_width_threshold: float,
    side_signal_thresholds: dict[str, float],
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    base_soc_ratio = config.battery.initial_soc_mwh / config.battery.energy_capacity_mwh

    for split_name in ('test', 'stress_test'):
        split_rows = split_market.get(split_name, [])
        for scale in BATTERY_SCALE_FACTORS:
            variant = BatterySpec(
                energy_capacity_mwh=config.battery.energy_capacity_mwh * scale,
                power_capacity_mw=config.battery.power_capacity_mw * scale,
                charge_efficiency=config.battery.charge_efficiency,
                discharge_efficiency=config.battery.discharge_efficiency,
                initial_soc_mwh=config.battery.energy_capacity_mwh * scale * base_soc_ratio,
                terminal_soc_policy=config.battery.terminal_soc_policy,
            )
            simulation = _simulate_strategy_split(
                split_rows=split_rows,
                strategy_id='scenario_cvar_dispatch',
                battery_spec=variant,
                config=config,
                risk_multiplier=1.0,
                spread_threshold=0.0,
                cvar_lambda=selected_cvar_lambda,
                price_band_margin=0.0,
                opportunity_score_gate=0.0,
                battery_label=f'scale_{_format_number(scale)}',
                market_zone=config.market.zone,
                degradation_cost=config.backtest.degradation_cost_eur_per_mwh,
                degradation_accounting_mode=config.backtest.degradation_accounting_mode,
                parameter_name='battery_scale',
                parameter_value=scale,
                adaptive_interval_width_threshold=adaptive_interval_width_threshold,
                side_signal_thresholds=side_signal_thresholds,
            )
            summary = _summarize_daily_results(simulation['daily_rows'], group_keys=('split', 'parameter_name', 'parameter_value'))
            for row in summary:
                row['market'] = config.market.zone
                row['strategy_id'] = 'scenario_cvar_dispatch'
                row['cvar_lambda'] = _format_number(selected_cvar_lambda)
                row['battery_scale'] = _format_number(scale)
                row['battery_label'] = f'scale_{_format_number(scale)}'
                row['energy_capacity_mwh'] = _format_number(variant.energy_capacity_mwh)
                row['power_capacity_mw'] = _format_number(variant.power_capacity_mw)
                rows.append(row)
    return rows


def _summarize_daily_results(
    rows: list[dict[str, str]],
    group_keys: tuple[str, ...],
) -> list[dict[str, str]]:
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        key = tuple(row[name] for name in group_keys)
        grouped.setdefault(key, []).append(row)

    summary_rows: list[dict[str, str]] = []
    for key, group_rows in grouped.items():
        ordered_rows = sorted(group_rows, key=lambda row: row['date'])
        daily_profits = [float(row['daily_profit']) for row in ordered_rows]
        total_profit = sum(daily_profits)
        avg_daily_profit = mean(daily_profits)
        profit_volatility = pstdev(daily_profits) if len(daily_profits) > 1 else 0.0
        max_drawdown = _compute_max_drawdown(daily_profits)
        sharpe_ratio = avg_daily_profit / profit_volatility if profit_volatility > 0 else None
        total_degradation_cost = sum(float(row.get('total_degradation_cost', '0') or '0') for row in ordered_rows)
        gross_profit_before_degradation = sum(float(row.get('gross_profit_before_degradation', '0') or '0') for row in ordered_rows)
        throughput_mwh = sum(float(row.get('throughput_mwh', '0') or '0') for row in ordered_rows)
        degradation_billed_energy_mwh = sum(float(row.get('degradation_billed_energy_mwh', '0') or '0') for row in ordered_rows)
        traded_hours = sum(int(float(row.get('traded_hours', '0') or '0')) for row in ordered_rows)
        traded_days = sum(1 for row in ordered_rows if int(float(row.get('traded_hours', '0') or '0')) > 0)
        actual_negative_price_hours = sum(int(float(row.get('actual_negative_price_hours', '0') or '0')) for row in ordered_rows)
        actual_low_price_hours = sum(int(float(row.get('actual_low_price_hours', '0') or '0')) for row in ordered_rows)
        charged_hours_actual_lt_0 = sum(int(float(row.get('charged_hours_actual_lt_0', '0') or '0')) for row in ordered_rows)
        charged_hours_actual_le_5 = sum(int(float(row.get('charged_hours_actual_le_5', '0') or '0')) for row in ordered_rows)
        charged_energy_actual_lt_0_mwh = sum(float(row.get('charged_energy_actual_lt_0_mwh', '0') or '0') for row in ordered_rows)
        charged_energy_actual_le_5_mwh = sum(float(row.get('charged_energy_actual_le_5_mwh', '0') or '0') for row in ordered_rows)
        missed_negative_price_hours = sum(int(float(row.get('missed_negative_price_hours', '0') or '0')) for row in ordered_rows)
        missed_low_price_hours = sum(int(float(row.get('missed_low_price_hours', '0') or '0')) for row in ordered_rows)
        false_charge_hours_gt_10 = sum(int(float(row.get('false_charge_hours_gt_10', '0') or '0')) for row in ordered_rows)
        degradation_cost_share = (
            total_degradation_cost / gross_profit_before_degradation
            if gross_profit_before_degradation > 0
            else None
        )
        profit_per_traded_mwh = total_profit / throughput_mwh if throughput_mwh > 0 else None
        negative_price_utilization = (
            charged_hours_actual_lt_0 / actual_negative_price_hours
            if actual_negative_price_hours > 0
            else None
        )
        low_price_utilization = (
            charged_hours_actual_le_5 / actual_low_price_hours
            if actual_low_price_hours > 0
            else None
        )
        profit_per_low_price_charge_mwh = (
            total_profit / charged_energy_actual_le_5_mwh
            if charged_energy_actual_le_5_mwh > 0
            else None
        )
        adaptive_trigger_days = sum(1 for row in ordered_rows if row.get('adaptive_risk_triggered', '0') == '1')
        opportunity_fallback_days = sum(1 for row in ordered_rows if row.get('opportunity_fallback_triggered', '0') == '1')
        regime_specific_days = sum(1 for row in ordered_rows if row.get('regime_parameter_source', 'global') == 'regime_specific')
        inventory_age_limit_days = sum(1 for row in ordered_rows if row.get('inventory_age_limit_triggered', '0') == '1')
        regime_sources = {row.get('regime_parameter_source', 'global') for row in ordered_rows}
        regime_buckets = {row.get('regime_bucket', 'normal') for row in ordered_rows}
        active_charge_gates = {row.get('active_charge_opportunity_score_gate', '') for row in ordered_rows}
        active_sell_gates = {row.get('active_sell_opportunity_score_gate', '') for row in ordered_rows}
        active_dispatch_scales = {row.get('active_dispatch_power_scale', '') for row in ordered_rows}
        active_margins = {row.get('active_price_band_margin_eur_per_mwh', '') for row in ordered_rows}
        active_inventory_days = {row.get('active_max_inventory_days', '') for row in ordered_rows}

        summary_row = {name: value for name, value in zip(group_keys, key, strict=False)}
        summary_row.update(
            {
                'days': str(len(daily_profits)),
                'total_profit': _format_number(total_profit),
                'average_daily_profit': _format_number(avg_daily_profit),
                'profit_volatility': _format_number(profit_volatility),
                'max_drawdown': _format_number(max_drawdown),
                'sharpe_ratio': '' if sharpe_ratio is None else _format_number(sharpe_ratio),
                'gross_profit_before_degradation': _format_number(gross_profit_before_degradation),
                'net_profit_after_degradation': _format_number(total_profit),
                'total_degradation_cost': _format_number(total_degradation_cost),
                'throughput_mwh': _format_number(throughput_mwh),
                'degradation_billed_energy_mwh': _format_number(degradation_billed_energy_mwh),
                'profit_per_traded_mwh': '' if profit_per_traded_mwh is None else _format_number(profit_per_traded_mwh),
                'traded_hours': str(traded_hours),
                'traded_days': str(traded_days),
                'adaptive_trigger_days': str(adaptive_trigger_days),
                'opportunity_fallback_days': str(opportunity_fallback_days),
                'inventory_age_limit_days': str(inventory_age_limit_days),
                'degradation_cost_share': '' if degradation_cost_share is None else _format_number(degradation_cost_share),
                'actual_negative_price_hours': str(actual_negative_price_hours),
                'actual_low_price_hours': str(actual_low_price_hours),
                'charged_hours_actual_lt_0': str(charged_hours_actual_lt_0),
                'charged_hours_actual_le_5': str(charged_hours_actual_le_5),
                'charged_energy_actual_lt_0_mwh': _format_number(charged_energy_actual_lt_0_mwh),
                'charged_energy_actual_le_5_mwh': _format_number(charged_energy_actual_le_5_mwh),
                'missed_negative_price_hours': str(missed_negative_price_hours),
                'missed_low_price_hours': str(missed_low_price_hours),
                'false_charge_hours_gt_10': str(false_charge_hours_gt_10),
                'negative_price_utilization': '' if negative_price_utilization is None else _format_number(negative_price_utilization),
                'low_price_utilization': '' if low_price_utilization is None else _format_number(low_price_utilization),
                'profit_per_low_price_charge_mwh': '' if profit_per_low_price_charge_mwh is None else _format_number(profit_per_low_price_charge_mwh),
                'regime_specific_day_share': _format_number(regime_specific_days / len(ordered_rows)) if ordered_rows else '',
                'regime_parameter_source': next(iter(regime_sources)) if len(regime_sources) == 1 else 'mixed',
                'regime_bucket': next(iter(regime_buckets)) if len(regime_buckets) == 1 else 'mixed',
                'active_charge_opportunity_score_gate': next(iter(active_charge_gates)) if len(active_charge_gates) == 1 else 'mixed',
                'active_sell_opportunity_score_gate': next(iter(active_sell_gates)) if len(active_sell_gates) == 1 else 'mixed',
                'active_dispatch_power_scale': next(iter(active_dispatch_scales)) if len(active_dispatch_scales) == 1 else 'mixed',
                'active_price_band_margin_eur_per_mwh': next(iter(active_margins)) if len(active_margins) == 1 else 'mixed',
                'active_max_inventory_days': next(iter(active_inventory_days)) if len(active_inventory_days) == 1 else 'mixed',
            }
        )
        for field_name in (
            'market',
            'battery_label',
            'risk_multiplier',
            'spread_threshold_eur_per_mwh',
            'cvar_lambda',
            'price_band_margin_eur_per_mwh',
            'opportunity_score_gate',
            'charge_opportunity_score_gate',
            'sell_opportunity_score_gate',
            'dispatch_power_scale',
            'max_inventory_days',
            'degradation_cost_eur_per_mwh',
            'degradation_accounting_mode',
            'degradation_cost_source',
            'resolved_degradation_cost_eur_per_mwh',
            'resolved_degradation_cost_per_cycle_eur',
            'resolved_degradation_cost_per_mwh_out_eur',
        ):
            if field_name not in summary_row and ordered_rows:
                summary_row[field_name] = ordered_rows[0].get(field_name, '')
        summary_rows.append(summary_row)
    return sorted(summary_rows, key=lambda row: tuple(row[key] for key in group_keys))


def _count_skipped_days(
    split_market: dict[str, list[dict[str, str]]],
    execution_horizon_hours: int,
) -> int:
    skipped = 0
    for split_rows in split_market.values():
        for _, day_rows in _build_day_blocks(split_rows):
            if len(day_rows) != execution_horizon_hours:
                skipped += 1
    return skipped


def _best_row(
    rows: list[dict[str, str]],
    split_name: str,
    key_name: str,
    deployable_ids: tuple[str, ...] | None = None,
) -> dict[str, str] | None:
    target_rows = [row for row in rows if row.get('split') == split_name and row.get(key_name, '') != '']
    if deployable_ids is not None:
        target_rows = [row for row in target_rows if row.get('strategy_id') in deployable_ids]
    if not target_rows:
        return None
    best = max(target_rows, key=lambda row: float(row[key_name]))
    return dict(best)


def _compute_interval_width_threshold(
    split_market: dict[str, list[dict[str, str]]],
    config: ProjectConfig,
) -> float:
    validation_rows = split_market.get(config.backtest.tuning_split, [])
    widths = [
        float(row['interval_upper_80']) - float(row['interval_lower_80'])
        for row in validation_rows
        if row.get('interval_upper_80', '') != '' and row.get('interval_lower_80', '') != ''
    ]
    if not widths:
        return 0.0
    return _empirical_quantile(widths, config.backtest.adaptive_interval_width_quantile)


def _build_regime_context(
    split_market: dict[str, list[dict[str, str]]],
    config: ProjectConfig,
) -> dict[str, object]:
    daily_rows: list[dict[str, object]] = []
    for split_name, split_rows in split_market.items():
        for day_key, day_rows in _build_day_blocks(split_rows):
            if not day_rows:
                continue
            actual_prices = [float(row['actual']) for row in day_rows]
            interval_widths = [
                float(row['interval_upper_80']) - float(row['interval_lower_80'])
                for row in day_rows
            ]
            negative_hour_count = sum(
                1 for price in actual_prices
                if price < config.forecast.negative_price_threshold_eur_per_mwh
            )
            daily_rows.append(
                {
                    'split': split_name,
                    'date': day_key,
                    'realized_volatility': pstdev(actual_prices) if len(actual_prices) > 1 else 0.0,
                    'negative_price_share': negative_hour_count / len(actual_prices) if actual_prices else 0.0,
                    'daily_spread': max(actual_prices) - min(actual_prices) if actual_prices else 0.0,
                    'average_interval_width': sum(interval_widths) / len(interval_widths) if interval_widths else 0.0,
                }
            )

    ordered_daily_rows = sorted(daily_rows, key=lambda row: str(row['date']))
    train_spreads = [
        float(row['daily_spread'])
        for row in ordered_daily_rows
        if row['split'] == 'train'
    ]
    spike_day_spread_threshold = _empirical_quantile(train_spreads, 0.9) if train_spreads else 0.0
    for row in ordered_daily_rows:
        row['spike_day_indicator'] = 1.0 if float(row['daily_spread']) >= spike_day_spread_threshold else 0.0

    feature_rows: list[dict[str, object]] = []
    history: list[dict[str, object]] = []
    for row in ordered_daily_rows:
        trailing_7 = history[-7:]
        trailing_30 = history[-30:]
        reference_7 = trailing_7 if trailing_7 else [row]
        reference_30 = trailing_30 if trailing_30 else reference_7
        feature_row = {
            'split': row['split'],
            'date': row['date'],
            'realized_volatility_7d': mean(float(item['realized_volatility']) for item in reference_7),
            'realized_volatility_30d': mean(float(item['realized_volatility']) for item in reference_30),
            'negative_price_share_7d': mean(float(item['negative_price_share']) for item in reference_7),
            'average_daily_spread_7d': mean(float(item['daily_spread']) for item in reference_7),
            'spike_day_share_7d': mean(float(item['spike_day_indicator']) for item in reference_7),
            'average_interval_width_7d': mean(float(item['average_interval_width']) for item in reference_7),
        }
        feature_rows.append(feature_row)
        history.append(dict(row))

    train_feature_rows = [row for row in feature_rows if row['split'] == 'train']

    def _train_quantile(key: str, quantile: float) -> float:
        values = [float(row[key]) for row in train_feature_rows]
        if not values:
            return 0.0
        return _empirical_quantile(values, quantile)

    thresholds = {
        'realized_volatility_7d_p90': _train_quantile('realized_volatility_7d', 0.9),
        'realized_volatility_30d_p90': _train_quantile('realized_volatility_30d', 0.9),
        'negative_price_share_7d_p75': _train_quantile('negative_price_share_7d', 0.75),
        'average_daily_spread_7d_p75': _train_quantile('average_daily_spread_7d', 0.75),
        'average_interval_width_7d_p90': _train_quantile('average_interval_width_7d', 0.9),
        'spike_day_share_7d_p75': _train_quantile('spike_day_share_7d', 0.75),
        'spike_day_spread_threshold': spike_day_spread_threshold,
    }

    regimes_by_split: dict[str, dict[str, str]] = {}
    feature_map: dict[str, dict[str, object]] = {}
    for row in feature_rows:
        uncertain_stress = (
            float(row['average_interval_width_7d']) >= thresholds['average_interval_width_7d_p90']
            or float(row['realized_volatility_7d']) >= thresholds['realized_volatility_7d_p90']
        )
        if uncertain_stress:
            regime_bucket = 'uncertain_stress'
        elif float(row['negative_price_share_7d']) >= thresholds['negative_price_share_7d_p75']:
            regime_bucket = 'negative_price_heavy'
        elif float(row['average_daily_spread_7d']) >= thresholds['average_daily_spread_7d_p75']:
            regime_bucket = 'spread_rich'
        else:
            regime_bucket = 'normal'
        split_name = str(row['split'])
        day_key = str(row['date'])
        feature_map[day_key] = dict(row, regime_bucket=regime_bucket)
        regimes_by_split.setdefault(split_name, {})[day_key] = regime_bucket

    return {
        'thresholds': thresholds,
        'feature_rows': feature_rows,
        'feature_map': feature_map,
        'regimes_by_split': regimes_by_split,
    }


def _resolve_day_regime_bucket(
    regime_context: dict[str, object] | None,
    day_key: str,
    day_rows: list[dict[str, str]],
) -> str:
    if regime_context is None or not day_rows:
        return 'normal'
    split_name = day_rows[0].get('dataset_split', '')
    regimes_by_split = regime_context.get('regimes_by_split', {})
    if not isinstance(regimes_by_split, dict):
        return 'normal'
    split_map = regimes_by_split.get(split_name, {})
    if not isinstance(split_map, dict):
        return 'normal'
    return str(split_map.get(day_key, 'normal'))


def _resolve_strategy_runtime_parameters(
    strategy_id: str,
    day_key: str,
    regime_bucket: str,
    spread_threshold: float,
    price_band_margin: float,
    opportunity_score_gate: float,
    charge_opportunity_score_gate: float,
    sell_opportunity_score_gate: float,
    dispatch_power_scale: float,
    max_inventory_days: int,
    regime_parameters: dict[str, dict[str, str]] | None,
) -> dict[str, object]:
    base_charge_gate = charge_opportunity_score_gate if charge_opportunity_score_gate > 0 else opportunity_score_gate
    base_sell_gate = sell_opportunity_score_gate if sell_opportunity_score_gate > 0 else base_charge_gate
    parameters = {
        'spread_threshold': spread_threshold,
        'price_band_margin': price_band_margin,
        'charge_opportunity_score_gate': base_charge_gate,
        'sell_opportunity_score_gate': base_sell_gate,
        'dispatch_power_scale': dispatch_power_scale,
        'max_inventory_days': max_inventory_days,
        'regime_parameter_source': 'global',
        'regime_bucket': regime_bucket,
        'date': day_key,
    }
    if strategy_id != 'opportunity_gated_band_dispatch' or not regime_parameters:
        return parameters
    regime_payload = regime_parameters.get(regime_bucket)
    if not isinstance(regime_payload, dict):
        return parameters
    (
        resolved_charge_gate,
        resolved_sell_gate,
        resolved_margin,
        resolved_dispatch_scale,
        resolved_max_inventory_days,
    ) = _apply_opportunity_regime_guardrails(
        regime_bucket=regime_bucket,
        charge_gate=float(regime_payload.get('charge_opportunity_score_gate', base_charge_gate) or base_charge_gate),
        sell_gate=float(regime_payload.get('sell_opportunity_score_gate', base_sell_gate) or base_sell_gate),
        margin=float(regime_payload.get('price_band_margin_eur_per_mwh', price_band_margin) or price_band_margin),
        dispatch_power_scale=float(regime_payload.get('dispatch_power_scale', dispatch_power_scale) or dispatch_power_scale),
        max_inventory_days=int(float(regime_payload.get('max_inventory_days', max_inventory_days) or max_inventory_days)),
        base_charge_gate=base_charge_gate,
        base_sell_gate=base_sell_gate,
        base_margin=price_band_margin,
        base_dispatch_power_scale=dispatch_power_scale,
        base_max_inventory_days=max_inventory_days,
    )
    return {
        'spread_threshold': spread_threshold,
        'price_band_margin': resolved_margin,
        'charge_opportunity_score_gate': resolved_charge_gate,
        'sell_opportunity_score_gate': resolved_sell_gate,
        'dispatch_power_scale': resolved_dispatch_scale,
        'max_inventory_days': resolved_max_inventory_days,
        'regime_parameter_source': str(regime_payload.get('regime_parameter_source', 'regime_specific')),
        'regime_bucket': regime_bucket,
        'date': day_key,
    }


def _apply_opportunity_regime_guardrails(
    regime_bucket: str,
    charge_gate: float,
    sell_gate: float,
    margin: float,
    dispatch_power_scale: float,
    max_inventory_days: int,
    base_charge_gate: float,
    base_sell_gate: float,
    base_margin: float,
    base_dispatch_power_scale: float,
    base_max_inventory_days: int,
) -> tuple[float, float, float, float, int]:
    """Keep uncertain-stress overrides from becoming looser than the global selection."""

    if regime_bucket != 'uncertain_stress':
        return charge_gate, sell_gate, margin, dispatch_power_scale, max_inventory_days
    return (
        max(charge_gate, base_charge_gate),
        max(sell_gate, base_sell_gate),
        max(margin, base_margin),
        min(dispatch_power_scale, base_dispatch_power_scale),
        _guard_max_inventory_days(max_inventory_days, base_max_inventory_days),
    )


def _guard_max_inventory_days(candidate_days: int, base_days: int) -> int:
    if base_days <= 0:
        return candidate_days
    if candidate_days <= 0:
        return base_days
    return min(candidate_days, base_days)


def _adaptive_cvar_lambda(base_lambda: float, config: ProjectConfig, adaptive_triggered: bool) -> float:
    if not adaptive_triggered:
        return base_lambda
    higher = [value for value in config.backtest.cvar_lambda_grid if value > base_lambda]
    return higher[0] if higher else base_lambda


def _adaptive_price_band_margin(base_margin: float, adaptive_triggered: bool) -> float:
    return base_margin + 5.0 if adaptive_triggered else base_margin


def _adaptive_opportunity_score_gate(
    base_gate: float,
    gate_grid: tuple[float, ...],
    adaptive_triggered: bool,
) -> float:
    if not adaptive_triggered:
        return base_gate
    higher = [value for value in sorted(gate_grid) if value > base_gate]
    return higher[0] if higher else base_gate


def _normalize_opportunity_score(raw_score: float, decision_threshold: float) -> float:
    score = min(max(raw_score, 0.0), 1.0)
    if decision_threshold <= 0:
        return score
    return min(score / decision_threshold, 1.0)


def _should_fallback_to_spread_threshold(
    point_prices: list[float],
    q30_prices: list[float],
    charge_opportunity_scores: list[float],
    sell_opportunity_scores: list[float],
    charge_gate: float,
    sell_gate: float,
    low_price_threshold: float,
    required_cycle_margin: float,
    execution_horizon_hours: int,
) -> bool:
    if execution_horizon_hours <= 0:
        return False
    sell_soft_gate = max(sell_gate - 0.15, 0.0)
    exec_point_prices = point_prices[:execution_horizon_hours]
    exec_q30_prices = q30_prices[:execution_horizon_hours]
    exec_charge_scores = charge_opportunity_scores[:execution_horizon_hours]
    exec_sell_scores = sell_opportunity_scores[:execution_horizon_hours]
    if not exec_point_prices:
        return False

    predicted_low_price_hours = sum(1 for price in exec_q30_prices if price <= low_price_threshold)
    charge_candidate_indices = [
        index
        for index, (charge_score, q30_price) in enumerate(zip(exec_charge_scores, exec_q30_prices, strict=False))
        if charge_score >= charge_gate or q30_price <= low_price_threshold
    ]
    if not charge_candidate_indices:
        return False

    sell_candidate_indices = [
        index
        for index, sell_score in enumerate(exec_sell_scores)
        if sell_score >= sell_gate
    ]
    support_sell_indices = [
        index
        for index, sell_score in enumerate(exec_sell_scores)
        if sell_score >= sell_soft_gate
    ]
    charge_gate_hours = len(charge_candidate_indices)
    sell_gate_hours = len(sell_candidate_indices)

    supported_buy_hours = 0
    supported_cycle_margins: list[float] = []
    supported_exit_qualities: list[float] = []
    for buy_index in charge_candidate_indices:
        future_sell_indices = [sell_index for sell_index in support_sell_indices if sell_index > buy_index]
        if not future_sell_indices:
            continue
        supported_buy_hours += 1
        best_future_sell = max(
            exec_point_prices[sell_index]
            + required_cycle_margin * max(exec_sell_scores[sell_index] - sell_gate, 0.0)
            for sell_index in future_sell_indices
        )
        supported_exit_qualities.append(max(exec_sell_scores[sell_index] for sell_index in future_sell_indices))
        supported_cycle_margins.append(best_future_sell - exec_point_prices[buy_index])

    first_charge_index = charge_candidate_indices[0]
    future_sell_hours = sum(1 for sell_index in support_sell_indices if sell_index > first_charge_index)
    future_sell_sufficiency = future_sell_hours >= 2 and supported_buy_hours >= 2
    best_supported_cycle_margin = max(supported_cycle_margins, default=float('-inf'))
    best_supported_exit_quality = max(supported_exit_qualities, default=0.0)
    cycle_margin_sufficiency = best_supported_cycle_margin >= required_cycle_margin
    future_exit_quality_sufficiency = best_supported_exit_quality >= max(sell_soft_gate, 0.25)
    low_price_trap = predicted_low_price_hours >= 2 and charge_gate_hours >= 3

    return (
        low_price_trap
        and (
            sell_gate_hours <= 1
            or not future_sell_sufficiency
            or not cycle_margin_sufficiency
            or not future_exit_quality_sufficiency
        )
    )


def _clamp01(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def _top_fraction_mean(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    top_count = max(1, int(math.ceil(len(values) * fraction)))
    return mean(sorted(values, reverse=True)[:top_count])


def _build_strategy_signal_scores(
    rows: list[dict[str, str]],
    thresholds: dict[str, float],
) -> dict[str, list[float]]:
    low_price_scores = [
        _normalize_opportunity_score(
            float(row.get('side_low_price_score', '0') or '0'),
            thresholds.get('side_low_price_score', 0.5),
        )
        for row in rows
    ]
    negative_price_scores = [
        _normalize_opportunity_score(
            float(row.get('side_negative_price_score', '0') or '0'),
            thresholds.get('side_negative_price_score', 0.5),
        )
        for row in rows
    ]
    profitable_cycle_scores = [
        _normalize_opportunity_score(
            float(row.get('side_profitable_cycle_score', '0') or '0'),
            thresholds.get('side_profitable_cycle_score', 0.5),
        )
        for row in rows
    ]
    profitable_sell_scores = [
        _normalize_opportunity_score(
            float(row.get('side_profitable_sell_score', '0') or '0'),
            thresholds.get('side_profitable_sell_score', 0.5),
        )
        for row in rows
    ]
    bottom_scores = [float(row.get('side_bottom3_score', '0') or '0') for row in rows]
    top_scores = [float(row.get('side_top3_score', '0') or '0') for row in rows]
    positive_spike_scores = [float(row.get('side_positive_spike_score', '0') or '0') for row in rows]
    negative_spike_scores = [float(row.get('side_negative_spike_score', '0') or '0') for row in rows]
    rank_supported_charge_scores = [
        min(max(low_score, negative_score) + 0.5 * bottom_score, 1.0)
        for low_score, negative_score, bottom_score in zip(
            low_price_scores,
            negative_price_scores,
            bottom_scores,
            strict=False,
        )
    ]
    charge_opportunity_scores = [
        max(cycle_score, rank_supported_score, negative_spike_score)
        for cycle_score, rank_supported_score, negative_spike_score in zip(
            profitable_cycle_scores,
            rank_supported_charge_scores,
            negative_spike_scores,
            strict=False,
        )
    ]
    sell_opportunity_scores = [
        max(profitable_sell_score, top_score, positive_spike_score)
        for profitable_sell_score, top_score, positive_spike_score in zip(
            profitable_sell_scores,
            top_scores,
            positive_spike_scores,
            strict=False,
        )
    ]
    sell_bias_scores = sell_opportunity_scores.copy()
    cycle_discharge_scores = sell_opportunity_scores.copy()
    cycle_charge_scores = [
        max(low_score, negative_score, bottom_score, cycle_score, negative_spike_score)
        for low_score, negative_score, bottom_score, cycle_score, negative_spike_score in zip(
            low_price_scores,
            negative_price_scores,
            bottom_scores,
            profitable_cycle_scores,
            negative_spike_scores,
            strict=False,
        )
    ]
    return {
        'charge_opportunity_scores': charge_opportunity_scores,
        'discharge_gate_scores': sell_opportunity_scores,
        'discharge_bias_scores': sell_bias_scores,
        'cycle_charge_scores': cycle_charge_scores,
        'cycle_discharge_scores': cycle_discharge_scores,
    }


def _build_price_band_decision_prices(
    q30_prices: list[float],
    q70_prices: list[float],
    battery_spec: BatterySpec,
    initial_soc_mwh: float,
    degradation_cost: float,
    margin: float,
    degradation_accounting_mode: str = 'both_side_throughput',
) -> tuple[list[float], list[float]]:
    horizon = len(q30_prices)
    decision_buy_prices = [q30_prices[index] for index in range(horizon)]
    decision_sell_prices = [q70_prices[index] for index in range(horizon)]
    buy_block_price = max(q70_prices) + degradation_cost + margin + 1000.0 if q70_prices else 1000.0
    sell_block_price = min(q30_prices) - degradation_cost - margin - 1000.0 if q30_prices else -1000.0

    for index in range(horizon):
        future_best_sell = max(q70_prices[index + 1:], default=q70_prices[index])
        if _effective_cycle_margin(
            q30_prices[index],
            future_best_sell,
            battery_spec,
            degradation_cost,
            degradation_accounting_mode,
        ) <= margin:
            decision_buy_prices[index] = buy_block_price

        past_best_buy = min(q30_prices[:index], default=q30_prices[index])
        if index == 0 and initial_soc_mwh > 0:
            continue
        if _effective_cycle_margin(
            past_best_buy,
            q70_prices[index],
            battery_spec,
            degradation_cost,
            degradation_accounting_mode,
        ) <= margin:
            decision_sell_prices[index] = sell_block_price

    return decision_buy_prices, decision_sell_prices


def _build_cycle_spread_decision_prices(
    point_prices: list[float],
    charge_cycle_scores: list[float],
    discharge_cycle_scores: list[float],
    battery_spec: BatterySpec,
    initial_soc_mwh: float,
    degradation_cost: float,
    spread_threshold: float,
    bias_scale: float,
    degradation_accounting_mode: str = 'both_side_throughput',
) -> tuple[list[float], list[float]]:
    horizon = len(point_prices)
    decision_buy_prices = [
        point_price + spread_threshold / 2.0 - bias_scale * charge_score
        for point_price, charge_score in zip(point_prices, charge_cycle_scores, strict=False)
    ]
    decision_sell_prices = [
        point_price - spread_threshold / 2.0 + bias_scale * discharge_score
        for point_price, discharge_score in zip(point_prices, discharge_cycle_scores, strict=False)
    ]
    buy_block_price = max(decision_sell_prices, default=1000.0) + degradation_cost + spread_threshold + 1000.0
    sell_block_price = min(decision_buy_prices, default=-1000.0) - degradation_cost - spread_threshold - 1000.0

    for index in range(horizon):
        future_sell_candidates = decision_sell_prices[index + 1:]
        if not future_sell_candidates:
            decision_buy_prices[index] = buy_block_price
            continue
        future_best_sell = max(future_sell_candidates)
        if _effective_cycle_margin(
            decision_buy_prices[index],
            future_best_sell,
            battery_spec,
            degradation_cost,
            degradation_accounting_mode,
        ) <= 0:
            decision_buy_prices[index] = buy_block_price

    for index in range(horizon):
        past_buy_candidates = [
            decision_buy_prices[past_index]
            for past_index in range(index)
            if decision_buy_prices[past_index] < buy_block_price
        ]
        if not past_buy_candidates:
            if index == 0 and initial_soc_mwh > 0:
                continue
            decision_sell_prices[index] = sell_block_price
            continue
        past_best_buy = min(past_buy_candidates)
        if _effective_cycle_margin(
            past_best_buy,
            decision_sell_prices[index],
            battery_spec,
            degradation_cost,
            degradation_accounting_mode,
        ) <= 0:
            decision_sell_prices[index] = sell_block_price

    return decision_buy_prices, decision_sell_prices


def _build_spread_capture_decision_prices(
    point_prices: list[float],
    charge_signal_scores: list[float],
    sell_signal_scores: list[float],
    battery_spec: BatterySpec,
    initial_soc_mwh: float,
    degradation_cost: float,
    spread_threshold: float,
    bias_scale: float,
    degradation_accounting_mode: str = 'both_side_throughput',
) -> tuple[list[float], list[float]]:
    horizon = len(point_prices)
    decision_buy_prices = [
        point_price + spread_threshold / 2.0 - bias_scale * charge_score
        for point_price, charge_score in zip(point_prices, charge_signal_scores, strict=False)
    ]
    decision_sell_prices = [point_price - spread_threshold / 2.0 for point_price in point_prices]
    buy_block_price = max(decision_sell_prices, default=1000.0) + degradation_cost + spread_threshold + 1000.0
    sell_block_price = min(decision_buy_prices, default=-1000.0) - degradation_cost - spread_threshold - 1000.0

    for index in range(horizon):
        future_sell_candidates = [
            decision_sell_prices[future_index] + 0.5 * bias_scale * sell_signal_scores[future_index]
            for future_index in range(index + 1, horizon)
        ]
        if not future_sell_candidates:
            decision_buy_prices[index] = buy_block_price
            continue
        future_best_sell = max(future_sell_candidates)
        if _effective_cycle_margin(
            decision_buy_prices[index],
            future_best_sell,
            battery_spec,
            degradation_cost,
            degradation_accounting_mode,
        ) <= 0:
            decision_buy_prices[index] = buy_block_price

    for index in range(horizon):
        past_buy_candidates = [
            decision_buy_prices[past_index]
            for past_index in range(index)
            if decision_buy_prices[past_index] < buy_block_price
        ]
        if not past_buy_candidates:
            if index == 0 and initial_soc_mwh > 0:
                continue
            decision_sell_prices[index] = sell_block_price
            continue
        past_best_buy = min(past_buy_candidates)
        sell_price = decision_sell_prices[index] + 0.5 * bias_scale * sell_signal_scores[index]
        if _effective_cycle_margin(
            past_best_buy,
            sell_price,
            battery_spec,
            degradation_cost,
            degradation_accounting_mode,
        ) <= 0:
            decision_sell_prices[index] = sell_block_price
        else:
            decision_sell_prices[index] = sell_price

    return decision_buy_prices, decision_sell_prices


def _build_opportunity_cycle_metrics(
    point_prices: list[float],
    q30_prices: list[float],
    q50_prices: list[float],
    q70_prices: list[float],
    charge_opportunity_scores: list[float],
    sell_opportunity_scores: list[float],
    sell_bias_scores: list[float],
    low_price_threshold: float,
    battery_spec: BatterySpec,
    degradation_cost: float,
    spread_threshold: float,
    charge_gate: float,
    sell_gate: float,
    soft_gate_delta: float,
    margin: float,
    bias_scale: float,
    degradation_accounting_mode: str = 'both_side_throughput',
) -> dict[str, list[float]]:
    horizon = len(point_prices)
    effective_spread = spread_threshold + margin
    charge_soft_gate = max(charge_gate - soft_gate_delta, 0.0)
    sell_soft_gate = max(sell_gate - soft_gate_delta, 0.0)
    price_scale = max(bias_scale + effective_spread, 1.0)
    horizon_scale = max(horizon - 1, 1)

    entry_cheapness: list[float] = []
    exit_quality: list[float] = []
    for index in range(horizon):
        cheap_to_median = _clamp01((q50_prices[index] - point_prices[index]) / price_scale)
        cheap_to_low_band = _clamp01((low_price_threshold + bias_scale - q30_prices[index]) / max(bias_scale, 1.0))
        charge_signal = _clamp01(charge_opportunity_scores[index])
        soft_entry_support = 1.0 if charge_signal >= charge_soft_gate or q50_prices[index] <= low_price_threshold + 0.5 * bias_scale else 0.0
        entry_cheapness.append(
            _clamp01(0.35 * charge_signal + 0.3 * cheap_to_median + 0.2 * cheap_to_low_band + 0.15 * soft_entry_support)
        )

        sell_signal = _clamp01(max(sell_opportunity_scores[index], sell_bias_scores[index]))
        rich_to_median = _clamp01((point_prices[index] - q50_prices[index]) / price_scale)
        high_band_support = _clamp01((q70_prices[index] - q50_prices[index]) / max(bias_scale, 1.0))
        soft_exit_support = 1.0 if sell_signal >= sell_soft_gate else 0.0
        exit_quality.append(
            _clamp01(0.45 * sell_signal + 0.25 * rich_to_median + 0.15 * high_band_support + 0.15 * soft_exit_support)
        )

    best_future_cycle_margins: list[float] = []
    future_exit_qualities: list[float] = []
    tail_continuation_premiums: list[float] = []
    sell_now_advantages: list[float] = []
    for index in range(horizon):
        best_margin = float('-inf')
        best_exit_quality = 0.0
        best_future_hold_value = float('-inf')
        for future_index in range(index + 1, horizon):
            future_signal = max(sell_opportunity_scores[future_index], sell_bias_scores[future_index])
            if future_signal < sell_soft_gate and q70_prices[future_index] <= q50_prices[future_index]:
                continue
            future_exit_quality = exit_quality[future_index]
            sell_anchor = max(point_prices[future_index], q50_prices[future_index]) + bias_scale * 0.35 * future_exit_quality
            holding_penalty = effective_spread * 0.5 * (future_index - index) / horizon_scale
            cycle_margin = _effective_cycle_margin(
                point_prices[index],
                sell_anchor,
                battery_spec,
                degradation_cost,
                degradation_accounting_mode,
            ) - effective_spread - holding_penalty
            hold_value = sell_anchor - effective_spread * 0.4 * (future_index - index) / horizon_scale
            if cycle_margin > best_margin:
                best_margin = cycle_margin
                best_exit_quality = future_exit_quality
            best_future_hold_value = max(best_future_hold_value, hold_value)

        remaining_q70 = q70_prices[index + 1:] if index + 1 < horizon else [q70_prices[index]]
        remaining_q50 = q50_prices[index + 1:] if index + 1 < horizon else [q50_prices[index]]
        tail_high_price = _top_fraction_mean(remaining_q70, 0.2)
        tail_base_price = max(remaining_q50, default=q50_prices[index])
        scarcity_ratio = 1.0 - min(len(remaining_q70) / max(horizon, 1), 1.0)
        tail_continuation_premium = max(0.0, tail_high_price - tail_base_price - 0.5 * effective_spread) * (
            0.25 + 0.5 * scarcity_ratio
        )

        current_sell_anchor = max(point_prices[index], q50_prices[index]) + bias_scale * 0.35 * exit_quality[index]
        if best_future_hold_value == float('-inf'):
            sell_now_advantage = 1.0 if max(sell_opportunity_scores[index], sell_bias_scores[index]) >= sell_soft_gate else 0.0
        else:
            sell_now_advantage = _clamp01(
                (current_sell_anchor - best_future_hold_value + 0.5 * effective_spread) / price_scale
            )

        best_future_cycle_margins.append(best_margin)
        future_exit_qualities.append(best_exit_quality)
        tail_continuation_premiums.append(tail_continuation_premium)
        sell_now_advantages.append(sell_now_advantage)

    return {
        'entry_cheapness': entry_cheapness,
        'exit_quality': exit_quality,
        'best_future_cycle_margins': best_future_cycle_margins,
        'future_exit_qualities': future_exit_qualities,
        'tail_continuation_premiums': tail_continuation_premiums,
        'sell_now_advantages': sell_now_advantages,
    }


def _build_terminal_soc_values(
    q70_prices: list[float],
    battery_spec: BatterySpec,
    degradation_cost: float,
    spread_threshold: float,
    margin: float,
    degradation_accounting_mode: str = 'both_side_throughput',
) -> dict[float, float]:
    if not q70_prices:
        return {}
    resolution = _infer_resolution(battery_spec)
    states = _build_state_grid(battery_spec.energy_capacity_mwh, resolution)
    tail_window = q70_prices[-min(24, len(q70_prices)):]
    terminal_sell_price = max(
        _top_fraction_mean(tail_window, 0.5) - spread_threshold - margin,
        min(tail_window),
    )
    values: dict[float, float] = {}
    for soc in states:
        deliverable_mwh = soc * battery_spec.discharge_efficiency
        values[soc] = (
            deliverable_mwh * terminal_sell_price
            - degradation_penalty(0.0, deliverable_mwh, degradation_cost, degradation_accounting_mode)
        )
    return values


def _score_dispatch_decision_value(dispatch_rows: list[dict[str, str]]) -> float:
    score = 0.0
    for row in dispatch_rows:
        charge = float(row.get('charge', '0') or '0')
        discharge = float(row.get('discharge', '0') or '0')
        score += (
            discharge * float(row.get('decision_sell_price', '0') or '0')
            - charge * float(row.get('decision_buy_price', '0') or '0')
            - float(row.get('hourly_degradation_cost', '0') or '0')
        )
    return score


def _build_opportunity_gated_band_decision_prices(
    point_prices: list[float],
    q30_prices: list[float],
    q50_prices: list[float],
    q70_prices: list[float],
    charge_opportunity_scores: list[float],
    sell_opportunity_scores: list[float],
    sell_bias_scores: list[float],
    low_price_threshold: float,
    battery_spec: BatterySpec,
    initial_soc_mwh: float,
    degradation_cost: float,
    spread_threshold: float,
    charge_gate: float,
    sell_gate: float,
    soft_gate_delta: float,
    margin: float,
    bias_scale: float,
    regime_bucket: str = 'normal',
    degradation_accounting_mode: str = 'both_side_throughput',
) -> tuple[list[float], list[float]]:
    charge_soft_gate = max(charge_gate - soft_gate_delta, 0.0)
    sell_soft_gate = max(sell_gate - soft_gate_delta, 0.0)
    effective_spread = spread_threshold + margin
    cycle_metrics = _build_opportunity_cycle_metrics(
        point_prices=point_prices,
        q30_prices=q30_prices,
        q50_prices=q50_prices,
        q70_prices=q70_prices,
        charge_opportunity_scores=charge_opportunity_scores,
        sell_opportunity_scores=sell_opportunity_scores,
        sell_bias_scores=sell_bias_scores,
        low_price_threshold=low_price_threshold,
        battery_spec=battery_spec,
        degradation_cost=degradation_cost,
        spread_threshold=spread_threshold,
        charge_gate=charge_gate,
        sell_gate=sell_gate,
        soft_gate_delta=soft_gate_delta,
        margin=margin,
        bias_scale=bias_scale,
        degradation_accounting_mode=degradation_accounting_mode,
    )
    price_scale = max(bias_scale + effective_spread, 1.0)
    decision_buy_prices: list[float] = []
    decision_sell_prices: list[float] = []
    hard_charge_allowed_flags: list[bool] = []
    soft_charge_indices: list[int] = []
    inventory_overhang_ratio = 0.0
    if battery_spec.energy_capacity_mwh > 0:
        inventory_overhang_ratio = max(
            initial_soc_mwh - battery_spec.initial_soc_mwh,
            0.0,
        ) / battery_spec.energy_capacity_mwh

    for index, (point_price, q30_price, q50_price, charge_score) in enumerate(zip(
        point_prices,
        q30_prices,
        q50_prices,
        charge_opportunity_scores,
        strict=False,
    )):
        hard_allowed = charge_score >= charge_gate or q30_price <= low_price_threshold
        soft_allowed = hard_allowed or charge_score >= charge_soft_gate or q50_price <= low_price_threshold + 0.5 * bias_scale
        cycle_margin = cycle_metrics['best_future_cycle_margins'][index]
        tail_premium = cycle_metrics['tail_continuation_premiums'][index]
        future_exit_quality = cycle_metrics['future_exit_qualities'][index]
        entry_cheapness = cycle_metrics['entry_cheapness'][index]
        if cycle_margin == float('-inf'):
            cycle_value_score = _clamp01(tail_premium / price_scale)
        else:
            cycle_value_score = _clamp01((cycle_margin + tail_premium) / price_scale)
        charge_value_score = _clamp01(
            0.4 * _clamp01(charge_score)
            + 0.35 * entry_cheapness
            + 0.15 * cycle_value_score
            + 0.1 * future_exit_quality
        )
        bias_multiplier = 1.0 if hard_allowed else 0.5 if soft_allowed else 0.0
        support_multiplier = 0.82 + 0.18 * max(future_exit_quality, cycle_value_score)
        decision_buy_prices.append(
            point_price + effective_spread / 2.0 - bias_scale * charge_value_score * bias_multiplier * support_multiplier
        )
        hard_charge_allowed_flags.append(hard_allowed)
        if not hard_allowed and soft_allowed:
            soft_charge_indices.append(len(decision_buy_prices) - 1)

    for index, (point_price, sell_score, sell_bias_score) in enumerate(zip(
        point_prices,
        sell_opportunity_scores,
        sell_bias_scores,
        strict=False,
    )):
        hard_allowed = sell_score >= sell_gate or sell_bias_score >= sell_gate
        soft_allowed = hard_allowed or sell_score >= sell_soft_gate or sell_bias_score >= sell_soft_gate
        exit_quality = cycle_metrics['exit_quality'][index]
        sell_now_advantage = cycle_metrics['sell_now_advantages'][index]
        sell_value_score = _clamp01(
            0.4 * _clamp01(max(sell_score, sell_bias_score))
            + 0.25 * exit_quality
            + 0.35 * sell_now_advantage
        )
        bias_multiplier = 1.0 if hard_allowed else 0.5 if soft_allowed else 0.0
        inventory_exit_bonus = 0.0
        if inventory_overhang_ratio > 0:
            inventory_exit_bonus = bias_scale * inventory_overhang_ratio * (1.0 if soft_allowed else 0.5)
        decision_sell_prices.append(
            point_price - effective_spread / 2.0 + bias_scale * sell_value_score * bias_multiplier + inventory_exit_bonus
        )

    buy_block_price = max(decision_sell_prices, default=1000.0) + degradation_cost + effective_spread + 1000.0
    if soft_charge_indices:
        future_soft_sell_support_flags = [False] * len(decision_buy_prices)
        future_soft_sell_supported = False
        for index in range(len(decision_buy_prices) - 1, -1, -1):
            future_soft_sell_support_flags[index] = future_soft_sell_supported
            sell_score = sell_opportunity_scores[index]
            sell_bias_score = sell_bias_scores[index]
            if sell_score >= sell_soft_gate or sell_bias_score >= sell_soft_gate:
                future_soft_sell_supported = True
        for index in soft_charge_indices:
            if not future_soft_sell_support_flags[index]:
                # Soft-only entry should not open inventory without downstream sell support.
                decision_buy_prices[index] = buy_block_price

    partial_inventory_replenishment = 0.0 < initial_soc_mwh < battery_spec.initial_soc_mwh - 1e-9
    if partial_inventory_replenishment:
        for index, hard_charge_allowed in enumerate(hard_charge_allowed_flags):
            if hard_charge_allowed:
                continue
            future_hard_sell_exists = any(
                sell_score >= sell_gate or sell_bias_score >= sell_gate
                for sell_score, sell_bias_score in zip(
                    sell_opportunity_scores[index + 1:],
                    sell_bias_scores[index + 1:],
                    strict=False,
                )
            )
            if future_hard_sell_exists:
                decision_buy_prices[index] = buy_block_price

    return decision_buy_prices, decision_sell_prices


def _apply_inventory_age_exit_pressure(
    decision_buy_prices: list[float],
    decision_sell_prices: list[float],
    battery_spec: BatterySpec,
    initial_soc_mwh: float,
    execution_horizon_hours: int,
    degradation_cost: float,
    spread_threshold: float,
    margin: float,
    bias_scale: float,
    inventory_episode_days: int,
    max_inventory_days: int,
    degradation_accounting_mode: str = 'both_side_throughput',
) -> tuple[list[float], list[float], bool]:
    if max_inventory_days <= 0:
        return decision_buy_prices, decision_sell_prices, False
    if execution_horizon_hours <= 0:
        return decision_buy_prices, decision_sell_prices, False
    if initial_soc_mwh <= battery_spec.initial_soc_mwh + 1e-9:
        return decision_buy_prices, decision_sell_prices, False
    if inventory_episode_days < max_inventory_days:
        return decision_buy_prices, decision_sell_prices, False

    pressured_buy_prices = list(decision_buy_prices)
    pressured_sell_prices = list(decision_sell_prices)
    effective_spread = spread_threshold + margin
    future_sell_anchor = max(
        pressured_sell_prices[execution_horizon_hours:],
        default=max(pressured_sell_prices, default=1000.0),
    )
    buy_block_price = future_sell_anchor + degradation_cost + effective_spread + 1000.0
    inventory_overhang_ratio = 0.0
    if battery_spec.energy_capacity_mwh > 0:
        inventory_overhang_ratio = max(
            initial_soc_mwh - battery_spec.initial_soc_mwh,
            0.0,
        ) / battery_spec.energy_capacity_mwh
    age_excess_days = inventory_episode_days - max_inventory_days + 1
    exit_bonus = bias_scale * (1.0 + inventory_overhang_ratio + age_excess_days)
    pressure_horizon = min(execution_horizon_hours, len(pressured_buy_prices))
    for index in range(pressure_horizon):
        pressured_buy_prices[index] = buy_block_price
        pressured_sell_prices[index] += exit_bonus
    return pressured_buy_prices, pressured_sell_prices, True


def _effective_cycle_margin(
    buy_price: float,
    sell_price: float,
    battery_spec: BatterySpec,
    degradation_cost: float,
    degradation_accounting_mode: str = 'both_side_throughput',
) -> float:
    return effective_cycle_margin(
        buy_price,
        sell_price,
        battery_spec,
        degradation_cost,
        degradation_accounting_mode,
    )


def _build_oracle_gap_decomposition(
    strategy_summary_rows: list[dict[str, str]],
    config: ProjectConfig,
) -> dict[str, object]:
    def _find(split_name: str, strategy_id: str) -> dict[str, str] | None:
        matches = [
            row for row in strategy_summary_rows
            if row.get('split') == split_name and row.get('strategy_id') == strategy_id
        ]
        if not matches:
            return None
        return max(matches, key=lambda row: float(row.get('net_profit_after_degradation', row.get('total_profit', '0')) or '0'))

    def _find_best_deployable(split_name: str) -> dict[str, str] | None:
        matches = [
            row for row in strategy_summary_rows
            if row.get('split') == split_name and row.get('strategy_id') in config.backtest.deployable_strategy_ids
        ]
        if not matches:
            return None
        return max(matches, key=lambda row: float(row.get('net_profit_after_degradation', row.get('total_profit', '0')) or '0'))

    decomposition: dict[str, object] = {}
    for split_name in ('test', 'stress_test'):
        oracle_row = _find(split_name, 'oracle')
        point_row = _find(split_name, 'point_forecast')
        deployable_row = _find_best_deployable(split_name)
        if oracle_row is None or point_row is None or deployable_row is None:
            decomposition[split_name] = {}
            continue
        oracle_profit = float(oracle_row.get('net_profit_after_degradation', oracle_row.get('total_profit', '0')) or '0')
        point_profit = float(point_row.get('net_profit_after_degradation', point_row.get('total_profit', '0')) or '0')
        deployable_profit = float(deployable_row.get('net_profit_after_degradation', deployable_row.get('total_profit', '0')) or '0')
        deployable_degradation = float(deployable_row.get('total_degradation_cost', '0') or '0')
        missed_low_price_hours = int(float(deployable_row.get('missed_low_price_hours', '0') or '0'))
        charged_low_price_hours = int(float(deployable_row.get('charged_hours_actual_le_5', '0') or '0'))
        deployable_gross_profit = float(deployable_row.get('gross_profit_before_degradation', '0') or '0')
        if missed_low_price_hours > 0:
            low_price_gap_attribution = 'missed_low_price_windows'
        elif charged_low_price_hours > 0 and deployable_gross_profit <= deployable_degradation:
            low_price_gap_attribution = 'insufficient_sell_opportunity_after_capture'
        else:
            low_price_gap_attribution = 'other_or_captured'
        interval_wide = False
        decomposition[split_name] = {
            'oracle_profit': oracle_profit,
            'point_forecast_profit': point_profit,
            'deployable_profit': deployable_profit,
            'ranking_gap': oracle_profit - point_profit,
            'risk_control_gap': point_profit - deployable_profit,
            'degradation_drag': deployable_degradation,
            'missed_low_price_hours': missed_low_price_hours,
            'charged_hours_actual_le_5': charged_low_price_hours,
            'low_price_gap_attribution': low_price_gap_attribution,
            'interval_width_regime': 'wide' if interval_wide else 'normal',
            'selected_deployable_strategy': deployable_row.get('strategy_id', ''),
        }
    return decomposition


def _empirical_quantile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = quantile * (len(ordered) - 1)
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return ordered[lower_index]
    lower_value = ordered[lower_index]
    upper_value = ordered[upper_index]
    weight = position - lower_index
    return lower_value + (upper_value - lower_value) * weight


def _compute_max_drawdown(daily_profits: list[float]) -> float:
    running_total = 0.0
    running_peak = 0.0
    max_drawdown = 0.0
    for profit in daily_profits:
        running_total += profit
        running_peak = max(running_peak, running_total)
        max_drawdown = max(max_drawdown, running_peak - running_total)
    return max_drawdown


def _build_state_grid(capacity: float, resolution: float) -> list[float]:
    steps = int(round(capacity / resolution))
    return [round(index * resolution, 6) for index in range(steps + 1)]


def _build_action_grid(power_capacity: float, resolution: float) -> list[float]:
    steps = int(round(power_capacity / resolution))
    actions = [round(index * resolution, 6) for index in range(steps + 1)]
    return sorted(set(actions + [-value for value in actions]))


def _infer_resolution(battery_spec: BatterySpec) -> float:
    base = min(battery_spec.energy_capacity_mwh, battery_spec.power_capacity_mw)
    resolution = max(ACTION_RESOLUTION_MWH, round(base / 10.0, 6))
    return min(resolution, battery_spec.power_capacity_mw)


def _snap_state(value: float, states: list[float]) -> float:
    return min(states, key=lambda candidate: abs(candidate - value))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open('r', encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fieldnames(rows: list[dict[str, str]]) -> list[str]:
    return list(rows[0].keys()) if rows else []


def _format_number(value: float) -> str:
    return format(value, '.10g')
