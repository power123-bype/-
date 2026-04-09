from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev

from ..config import BatterySpec, ProjectConfig
from ..forecast import build_forecast_layouts
from ..optimization import validate_battery_spec

HOURLY_DISPATCH_FILE = 'hourly_dispatch.csv'
DAILY_RESULTS_FILE = 'daily_strategy_results.csv'
STRATEGY_SUMMARY_FILE = 'strategy_summary.csv'
RISK_SENSITIVITY_FILE = 'risk_sensitivity.csv'
BATTERY_SENSITIVITY_FILE = 'battery_sensitivity.csv'
SUMMARY_FILE = 'backtest_summary.json'
ACTION_RESOLUTION_MWH = 0.05
RISK_MULTIPLIERS = (0.0, 0.5, 1.0, 1.5)
BATTERY_SCALE_FACTORS = (0.5, 1.0, 2.0)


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

    point_rows, quantile_rows = _load_prediction_rows(config)
    daily_market = _build_daily_market_inputs(point_rows, quantile_rows)

    output_dir = config.backtest.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    hourly_dispatch_rows: list[dict[str, str]] = []
    daily_result_rows: list[dict[str, str]] = []
    skipped_days = 0

    for split_days in daily_market.values():
        for day_key in sorted(split_days):
            rows = split_days[day_key]
            if len(rows) != config.market.forecast_horizon_hours:
                skipped_days += 1
                continue

            for strategy_id in config.backtest.strategy_ids:
                simulation = _simulate_strategy_day(
                    rows=rows,
                    strategy_id=strategy_id,
                    battery_spec=config.battery,
                    risk_multiplier=1.0,
                    battery_label='base',
                    market_zone=config.market.zone,
                    degradation_cost=config.backtest.degradation_cost_eur_per_mwh,
                )
                hourly_dispatch_rows.extend(simulation['hourly_rows'])
                daily_result_rows.append(simulation['daily_row'])

    strategy_summary_rows = _summarize_daily_results(
        daily_result_rows,
        group_keys=('split', 'strategy_id'),
    )
    risk_sensitivity_rows = _run_risk_sensitivity(daily_market, config)
    battery_sensitivity_rows = _run_battery_sensitivity(daily_market, config)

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
        'skipped_non_24h_days': skipped_days,
        'best_test_strategy': _best_row(strategy_summary_rows, split_name='test', key_name='total_profit'),
        'best_stress_test_strategy': _best_row(strategy_summary_rows, split_name='stress_test', key_name='total_profit'),
        'degradation_cost_eur_per_mwh': config.backtest.degradation_cost_eur_per_mwh,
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


def _build_daily_market_inputs(
    point_rows: list[dict[str, str]],
    quantile_rows: list[dict[str, str]],
) -> dict[str, dict[str, list[dict[str, str]]]]:
    quantile_by_key = {
        (row['utc_timestamp'], row['cet_cest_timestamp'], row['dataset_split']): row
        for row in quantile_rows
    }
    grouped: dict[str, dict[str, list[dict[str, str]]]] = {}

    for point_row in point_rows:
        key = (point_row['utc_timestamp'], point_row['cet_cest_timestamp'], point_row['dataset_split'])
        quantile_row = quantile_by_key.get(key)
        if quantile_row is None:
            continue
        split_name = point_row['dataset_split']
        date_key = point_row['cet_cest_timestamp'][:10]
        grouped.setdefault(split_name, {}).setdefault(date_key, []).append(
            {
                'dataset_split': split_name,
                'utc_timestamp': point_row['utc_timestamp'],
                'cet_cest_timestamp': point_row['cet_cest_timestamp'],
                'hour': point_row['cet_cest_timestamp'][11:13],
                'actual': point_row['actual'],
                'point_prediction': point_row['prediction'],
                'prediction_q10': quantile_row.get('prediction_q10', quantile_row.get('prediction', point_row['prediction'])),
                'prediction_q50': quantile_row.get('prediction_q50', quantile_row.get('prediction', point_row['prediction'])),
                'prediction_q90': quantile_row.get('prediction_q90', quantile_row.get('prediction', point_row['prediction'])),
            }
        )

    for split_rows in grouped.values():
        for day_key in list(split_rows):
            split_rows[day_key] = sorted(split_rows[day_key], key=lambda row: row['cet_cest_timestamp'])
    return grouped


def _simulate_strategy_day(
    rows: list[dict[str, str]],
    strategy_id: str,
    battery_spec: BatterySpec,
    risk_multiplier: float,
    battery_label: str,
    market_zone: str,
    degradation_cost: float,
) -> dict[str, list[dict[str, str]] | dict[str, str]]:
    actual_prices = [float(row['actual']) for row in rows]
    point_prices = [float(row['point_prediction']) for row in rows]
    lower_prices = [float(row['prediction_q10']) for row in rows]
    upper_prices = [float(row['prediction_q90']) for row in rows]

    if strategy_id == 'oracle':
        decision_buy_prices = actual_prices
        decision_sell_prices = actual_prices
    elif strategy_id == 'point_forecast':
        decision_buy_prices = point_prices
        decision_sell_prices = point_prices
    elif strategy_id == 'quantile_conservative':
        decision_buy_prices = [
            point + risk_multiplier * max(upper - point, 0.0)
            for point, upper in zip(point_prices, upper_prices, strict=False)
        ]
        decision_sell_prices = [
            point - risk_multiplier * max(point - lower, 0.0)
            for point, lower in zip(point_prices, lower_prices, strict=False)
        ]
    else:
        raise ValueError(f'Unsupported strategy id: {strategy_id}')

    dispatch_rows = _optimize_daily_dispatch(
        rows=rows,
        actual_prices=actual_prices,
        decision_buy_prices=decision_buy_prices,
        decision_sell_prices=decision_sell_prices,
        battery_spec=battery_spec,
        strategy_id=strategy_id,
        battery_label=battery_label,
        risk_multiplier=risk_multiplier,
        market_zone=market_zone,
        degradation_cost=degradation_cost,
    )
    daily_profit = sum(float(row['hourly_profit']) for row in dispatch_rows)
    total_degradation_cost = sum(float(row['hourly_degradation_cost']) for row in dispatch_rows)
    daily_row = {
        'market': market_zone,
        'split': rows[0]['dataset_split'],
        'date': rows[0]['cet_cest_timestamp'][:10],
        'strategy_id': strategy_id,
        'battery_label': battery_label,
        'risk_multiplier': _format_number(risk_multiplier),
        'degradation_cost_eur_per_mwh': _format_number(degradation_cost),
        'energy_capacity_mwh': _format_number(battery_spec.energy_capacity_mwh),
        'power_capacity_mw': _format_number(battery_spec.power_capacity_mw),
        'daily_profit': _format_number(daily_profit),
        'total_degradation_cost': _format_number(total_degradation_cost),
        'charged_energy_mwh': _format_number(sum(float(row['charge']) for row in dispatch_rows)),
        'discharged_energy_mwh': _format_number(sum(float(row['discharge']) for row in dispatch_rows)),
    }
    return {'hourly_rows': dispatch_rows, 'daily_row': daily_row}


def _optimize_daily_dispatch(
    rows: list[dict[str, str]],
    actual_prices: list[float],
    decision_buy_prices: list[float],
    decision_sell_prices: list[float],
    battery_spec: BatterySpec,
    strategy_id: str,
    battery_label: str,
    risk_multiplier: float,
    market_zone: str,
    degradation_cost: float,
) -> list[dict[str, str]]:
    horizon = len(rows)
    resolution = _infer_resolution(battery_spec)
    states = _build_state_grid(battery_spec.energy_capacity_mwh, resolution)
    state_set = set(states)
    initial_soc = _snap_state(round(battery_spec.initial_soc_mwh, 6), states)

    actions = _build_action_grid(battery_spec.power_capacity_mw, resolution)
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
                    reward = -(action * buy_price) - (action * degradation_cost)
                elif action < 0:
                    discharge = -action
                    next_soc_raw = soc - discharge / battery_spec.discharge_efficiency
                    if next_soc_raw < -1e-9:
                        continue
                    reward = discharge * sell_price - (discharge * degradation_cost)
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
    daily_profit = 0.0
    for hour_index, (soc_start, soc_end, action) in enumerate(selected_actions):
        charge = max(action, 0.0)
        discharge = max(-action, 0.0)
        actual_price = actual_prices[hour_index]
        degradation_penalty = (charge + discharge) * degradation_cost
        hourly_profit = discharge * actual_price - charge * actual_price - degradation_penalty
        daily_profit += hourly_profit
        row = rows[hour_index]
        dispatch_rows.append(
            {
                'market': market_zone,
                'split': row['dataset_split'],
                'date': row['cet_cest_timestamp'][:10],
                'hour': row['hour'],
                'utc_timestamp': row['utc_timestamp'],
                'cet_cest_timestamp': row['cet_cest_timestamp'],
                'strategy_id': strategy_id,
                'battery_label': battery_label,
                'risk_multiplier': _format_number(risk_multiplier),
                'degradation_cost_eur_per_mwh': _format_number(degradation_cost),
                'actual_price': _format_number(actual_price),
                'decision_buy_price': _format_number(decision_buy_prices[hour_index]),
                'decision_sell_price': _format_number(decision_sell_prices[hour_index]),
                'charge': _format_number(charge),
                'discharge': _format_number(discharge),
                'soc_start': _format_number(soc_start),
                'soc': _format_number(soc_end),
                'hourly_degradation_cost': _format_number(degradation_penalty),
                'hourly_profit': _format_number(hourly_profit),
                'daily_profit': '0',
            }
        )
    if dispatch_rows:
        dispatch_rows[-1]['daily_profit'] = _format_number(daily_profit)
    return dispatch_rows


def _run_risk_sensitivity(
    daily_market: dict[str, dict[str, list[dict[str, str]]]],
    config: ProjectConfig,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for split_name in ('test', 'stress_test'):
        base_days = daily_market.get(split_name, {})
        for multiplier in RISK_MULTIPLIERS:
            daily_results: list[dict[str, str]] = []
            for day_key in sorted(base_days):
                day_rows = base_days[day_key]
                if len(day_rows) != config.market.forecast_horizon_hours:
                    continue
                simulation = _simulate_strategy_day(
                    rows=day_rows,
                    strategy_id='quantile_conservative',
                    battery_spec=config.battery,
                    risk_multiplier=multiplier,
                    battery_label='base',
                    market_zone=config.market.zone,
                    degradation_cost=config.backtest.degradation_cost_eur_per_mwh,
                )
                daily_results.append(simulation['daily_row'])
            summary = _summarize_daily_results(daily_results, group_keys=('split',))
            for row in summary:
                row['market'] = config.market.zone
                row['strategy_id'] = 'quantile_conservative'
                row['risk_multiplier'] = _format_number(multiplier)
                rows.append(row)
    return rows


def _run_battery_sensitivity(
    daily_market: dict[str, dict[str, list[dict[str, str]]]],
    config: ProjectConfig,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    base_soc_ratio = config.battery.initial_soc_mwh / config.battery.energy_capacity_mwh

    for split_name in ('test', 'stress_test'):
        base_days = daily_market.get(split_name, {})
        for scale in BATTERY_SCALE_FACTORS:
            variant = BatterySpec(
                energy_capacity_mwh=config.battery.energy_capacity_mwh * scale,
                power_capacity_mw=config.battery.power_capacity_mw * scale,
                charge_efficiency=config.battery.charge_efficiency,
                discharge_efficiency=config.battery.discharge_efficiency,
                initial_soc_mwh=config.battery.energy_capacity_mwh * scale * base_soc_ratio,
                terminal_soc_policy=config.battery.terminal_soc_policy,
            )
            daily_results: list[dict[str, str]] = []
            for day_key in sorted(base_days):
                day_rows = base_days[day_key]
                if len(day_rows) != config.market.forecast_horizon_hours:
                    continue
                simulation = _simulate_strategy_day(
                    rows=day_rows,
                    strategy_id='quantile_conservative',
                    battery_spec=variant,
                    risk_multiplier=1.0,
                    battery_label=f'scale_{_format_number(scale)}',
                    market_zone=config.market.zone,
                    degradation_cost=config.backtest.degradation_cost_eur_per_mwh,
                )
                daily_results.append(simulation['daily_row'])
            summary = _summarize_daily_results(daily_results, group_keys=('split',))
            for row in summary:
                row['market'] = config.market.zone
                row['strategy_id'] = 'quantile_conservative'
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

        summary_row = {name: value for name, value in zip(group_keys, key, strict=False)}
        summary_row.update(
            {
                'days': str(len(daily_profits)),
                'total_profit': _format_number(total_profit),
                'average_daily_profit': _format_number(avg_daily_profit),
                'profit_volatility': _format_number(profit_volatility),
                'max_drawdown': _format_number(max_drawdown),
                'sharpe_ratio': '' if sharpe_ratio is None else _format_number(sharpe_ratio),
                'total_degradation_cost': _format_number(total_degradation_cost),
            }
        )
        summary_rows.append(summary_row)
    return sorted(summary_rows, key=lambda row: tuple(row[key] for key in group_keys))


def _best_row(rows: list[dict[str, str]], split_name: str, key_name: str) -> dict[str, str] | None:
    target_rows = [row for row in rows if row.get('split') == split_name and row.get(key_name, '') != '']
    if not target_rows:
        return None
    best = max(target_rows, key=lambda row: float(row[key_name]))
    return {
        'strategy_id': best.get('strategy_id', ''),
        'split': best.get('split', ''),
        key_name: best[key_name],
    }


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
