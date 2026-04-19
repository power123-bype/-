from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import pstdev

from ..config import ProjectConfig
from ..data import MODELING_TABLE_NAME, SPLIT_COLUMN, parse_timestamp
from .registry import default_feature_registry, validate_feature_registry

FEATURE_TABLE_NAME = 'feature_table.csv'
FORECAST_DATASET_NAME = 'forecast_dataset.csv'
SUMMARY_FILE_NAME = 'feature_summary.json'


@dataclass(frozen=True)
class FeatureBuildResult:
    feature_table_path: Path
    forecast_dataset_path: Path
    split_dir: Path
    summary_path: Path
    total_rows: int
    model_ready_rows: int
    split_counts: dict[str, int]
    feature_columns: tuple[str, ...]


def build_feature_dataset(config: ProjectConfig) -> FeatureBuildResult:
    registry = default_feature_registry(config)
    issues = validate_feature_registry(registry)
    if issues:
        raise ValueError('Feature registry validation failed: ' + ' | '.join(issues))

    modeling_table_path = config.dataset.processed_dir / MODELING_TABLE_NAME
    if not modeling_table_path.exists():
        raise FileNotFoundError(f'Missing prepared modeling table: {modeling_table_path}')

    feature_dir = config.dataset.processed_dir / 'features'
    split_dir = feature_dir / 'splits'
    feature_table_path = feature_dir / FEATURE_TABLE_NAME
    forecast_dataset_path = feature_dir / FORECAST_DATASET_NAME
    summary_path = feature_dir / SUMMARY_FILE_NAME
    feature_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    feature_columns = tuple(
        list(registry.forecast_safe_raw_columns)
        + list(registry.calendar_features)
        + list(registry.cyclical_time_features)
        + list(registry.lag_features)
        + list(registry.rolling_features)
        + list(registry.target_ramp_features)
        + list(registry.exogenous_ramp_features)
        + list(registry.previous_day_shape_features)
        + list(registry.regime_features)
    )
    fieldnames = [
        config.dataset.utc_column,
        config.dataset.local_column,
        SPLIT_COLUMN,
        config.dataset.target_column,
        *feature_columns,
    ]

    split_names = config.split.names()
    all_rows: list[dict[str, str]] = []
    model_ready_rows: list[dict[str, str]] = []
    split_rows: dict[str, list[dict[str, str]]] = {name: [] for name in split_names}
    split_counts = {name: 0 for name in split_names}
    target_history: list[float | None] = []
    exogenous_history = {column: [] for column in registry.forecast_safe_raw_columns}
    previous_day_targets: dict[str, list[float]] = {}

    with modeling_table_path.open('r', encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            local_timestamp = parse_timestamp(row[config.dataset.local_column])
            target_value = _parse_optional_float(row[config.dataset.target_column])
            local_date = row[config.dataset.local_column][:10]
            prepared_row: dict[str, str] = {
                config.dataset.utc_column: row[config.dataset.utc_column],
                config.dataset.local_column: row[config.dataset.local_column],
                SPLIT_COLUMN: row.get(SPLIT_COLUMN, ''),
                config.dataset.target_column: _format_optional_number(target_value),
            }

            for column in registry.forecast_safe_raw_columns:
                prepared_row[column] = _format_optional_number(_parse_optional_float(row.get(column, '')))

            prepared_row.update(_build_calendar_features(local_timestamp, registry.calendar_features))
            prepared_row.update(_build_cyclical_time_features(local_timestamp, registry.cyclical_time_features))
            prepared_row.update(_build_lag_features(target_history, config.forecast.lag_hours))
            prepared_row.update(
                _build_rolling_features(
                    target_history,
                    config.forecast.rolling_windows,
                    config.forecast.rolling_statistics,
                )
            )
            prepared_row.update(_build_target_ramp_features(target_history, config.forecast.ramp_hours))
            prepared_row.update(
                _build_exogenous_ramp_features(
                    registry.forecast_safe_raw_columns,
                    exogenous_history,
                    config.forecast.ramp_hours,
                )
            )
            prepared_row.update(_build_previous_day_shape_features(previous_day_targets, local_date))
            prepared_row.update(
                _build_regime_features(
                    target_history=target_history,
                    previous_day_targets=previous_day_targets,
                    local_date=local_date,
                    spike_window_hours=config.forecast.spike_window_hours,
                    spike_tail_probability=config.forecast.spike_tail_probability,
                )
            )

            all_rows.append(prepared_row)
            if _is_model_ready(prepared_row, config.dataset.target_column, feature_columns, split_names):
                model_ready_rows.append(prepared_row)
                split_name = prepared_row[SPLIT_COLUMN]
                split_rows[split_name].append(prepared_row)
                split_counts[split_name] += 1

            target_history.append(target_value)
            for column in registry.forecast_safe_raw_columns:
                exogenous_history[column].append(_parse_optional_float(row.get(column, '')))
            if target_value is not None:
                previous_day_targets.setdefault(local_date, []).append(target_value)

    _write_csv(feature_table_path, fieldnames, all_rows)
    _write_csv(forecast_dataset_path, fieldnames, model_ready_rows)
    for split_name, rows in split_rows.items():
        _write_csv(split_dir / f'{split_name}_features.csv', fieldnames, rows)

    summary = {
        'built_at_utc': datetime.now(timezone.utc).isoformat(),
        'modeling_table': str(modeling_table_path),
        'feature_table': str(feature_table_path),
        'forecast_dataset': str(forecast_dataset_path),
        'total_rows': len(all_rows),
        'model_ready_rows': len(model_ready_rows),
        'split_row_counts': split_counts,
        'feature_columns': list(feature_columns),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

    return FeatureBuildResult(
        feature_table_path=feature_table_path,
        forecast_dataset_path=forecast_dataset_path,
        split_dir=split_dir,
        summary_path=summary_path,
        total_rows=len(all_rows),
        model_ready_rows=len(model_ready_rows),
        split_counts=split_counts,
        feature_columns=feature_columns,
    )


def _build_calendar_features(local_timestamp: datetime, calendar_features: tuple[str, ...]) -> dict[str, str]:
    values: dict[str, str] = {}
    for feature_name in calendar_features:
        if feature_name == 'hour_of_day':
            values[feature_name] = str(local_timestamp.hour)
        elif feature_name == 'day_of_week':
            values[feature_name] = str(local_timestamp.weekday())
        elif feature_name == 'month_of_year':
            values[feature_name] = str(local_timestamp.month)
        elif feature_name == 'is_weekend':
            values[feature_name] = '1' if local_timestamp.weekday() >= 5 else '0'
    return values


def _build_cyclical_time_features(local_timestamp: datetime, cyclical_features: tuple[str, ...]) -> dict[str, str]:
    if not cyclical_features:
        return {}
    hour_angle = 2.0 * math.pi * (local_timestamp.hour / 24.0)
    dow_angle = 2.0 * math.pi * (local_timestamp.weekday() / 7.0)
    values = {
        'hour_sin': format(math.sin(hour_angle), '.10g'),
        'hour_cos': format(math.cos(hour_angle), '.10g'),
        'dow_sin': format(math.sin(dow_angle), '.10g'),
        'dow_cos': format(math.cos(dow_angle), '.10g'),
    }
    return {feature: values[feature] for feature in cyclical_features}


def _build_lag_features(history: list[float | None], lag_hours: tuple[int, ...]) -> dict[str, str]:
    values: dict[str, str] = {}
    for lag in lag_hours:
        lag_value = history[-lag] if len(history) >= lag else None
        values[f'target_lag_{lag}h'] = _format_optional_number(lag_value)
    return values


def _build_rolling_features(
    history: list[float | None],
    rolling_windows: tuple[int, ...],
    rolling_statistics: tuple[str, ...],
) -> dict[str, str]:
    values: dict[str, str] = {}
    for window in rolling_windows:
        window_values = history[-window:] if len(history) >= window else []
        if len(window_values) == window and all(value is not None for value in window_values):
            numeric_values = [value for value in window_values if value is not None]
            statistic_values = {
                'mean': sum(numeric_values) / window,
                'std': pstdev(numeric_values),
                'min': min(numeric_values),
                'max': max(numeric_values),
            }
            for statistic in rolling_statistics:
                values[f'target_rolling_{statistic}_{window}h'] = format(statistic_values[statistic], '.10g')
        else:
            for statistic in rolling_statistics:
                values[f'target_rolling_{statistic}_{window}h'] = ''
    return values


def _build_target_ramp_features(history: list[float | None], ramp_hours: tuple[int, ...]) -> dict[str, str]:
    values: dict[str, str] = {}
    current_value = history[-1] if history else None
    for lag in ramp_hours:
        lagged_value = history[-lag] if len(history) >= lag else None
        if current_value is None or lagged_value is None:
            values[f'target_diff_{lag}h'] = ''
        else:
            values[f'target_diff_{lag}h'] = format(current_value - lagged_value, '.10g')
    return values


def _build_exogenous_ramp_features(
    columns: tuple[str, ...],
    history_by_column: dict[str, list[float | None]],
    ramp_hours: tuple[int, ...],
) -> dict[str, str]:
    values: dict[str, str] = {}
    for column in columns:
        history = history_by_column[column]
        current_value = history[-1] if history else None
        for lag in ramp_hours:
            lagged_value = history[-lag] if len(history) >= lag else None
            feature_name = f'{column}_diff_{lag}h'
            if current_value is None or lagged_value is None:
                values[feature_name] = ''
            else:
                values[feature_name] = format(current_value - lagged_value, '.10g')
    return values


def _build_previous_day_shape_features(previous_day_targets: dict[str, list[float]], local_date: str) -> dict[str, str]:
    dates = sorted(previous_day_targets)
    current_index = dates.index(local_date) if local_date in dates else len(dates)
    previous_date = dates[current_index - 1] if current_index > 0 else None
    if previous_date is None:
        return {
            'prev_day_mean': '',
            'prev_day_min': '',
            'prev_day_max': '',
            'prev_day_spread': '',
        }
    previous_values = previous_day_targets.get(previous_date, [])
    if len(previous_values) != 24:
        return {
            'prev_day_mean': '',
            'prev_day_min': '',
            'prev_day_max': '',
            'prev_day_spread': '',
        }
    return {
        'prev_day_mean': format(sum(previous_values) / len(previous_values), '.10g'),
        'prev_day_min': format(min(previous_values), '.10g'),
        'prev_day_max': format(max(previous_values), '.10g'),
        'prev_day_spread': format(max(previous_values) - min(previous_values), '.10g'),
    }


def _build_regime_features(
    target_history: list[float | None],
    previous_day_targets: dict[str, list[float]],
    local_date: str,
    spike_window_hours: int,
    spike_tail_probability: float,
) -> dict[str, str]:
    realized_vol_7d = _rolling_statistic(target_history, 24 * 7, 'std')
    realized_vol_30d = _rolling_statistic(target_history, 24 * 30, 'std')
    negative_share_7d = _negative_price_share(target_history, 24 * 7)
    average_daily_spread_7d = _average_daily_spread(previous_day_targets, local_date, 7)
    spike_count_7d = _rolling_spike_count(target_history, 24 * 7, spike_window_hours, spike_tail_probability)
    return {
        'target_realized_volatility_7d': _format_optional_number(realized_vol_7d),
        'target_realized_volatility_30d': _format_optional_number(realized_vol_30d),
        'target_negative_price_share_7d': _format_optional_number(negative_share_7d),
        'target_average_daily_spread_7d': _format_optional_number(average_daily_spread_7d),
        'target_spike_count_7d': _format_optional_number(spike_count_7d),
    }


def _is_model_ready(
    row: dict[str, str],
    target_column: str,
    feature_columns: tuple[str, ...],
    split_names: tuple[str, ...],
) -> bool:
    if row.get(SPLIT_COLUMN, '') not in split_names:
        return False
    if row.get(target_column, '') == '':
        return False
    return all(row.get(column, '') != '' for column in feature_columns)


def _parse_optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    cleaned = value.strip()
    if cleaned == '':
        return None
    return float(cleaned)


def _format_optional_number(value: float | None) -> str:
    if value is None:
        return ''
    return format(value, '.10g')


def _rolling_statistic(history: list[float | None], window: int, statistic: str) -> float | None:
    window_values = history[-window:] if len(history) >= window else []
    if len(window_values) != window or any(value is None for value in window_values):
        return None
    numeric_values = [value for value in window_values if value is not None]
    if statistic == 'std':
        return pstdev(numeric_values)
    raise ValueError(f'Unsupported regime statistic: {statistic}')


def _negative_price_share(history: list[float | None], window: int) -> float | None:
    window_values = history[-window:] if len(history) >= window else []
    if len(window_values) != window or any(value is None for value in window_values):
        return None
    numeric_values = [value for value in window_values if value is not None]
    return sum(1 for value in numeric_values if value < 0.0) / len(numeric_values)


def _average_daily_spread(previous_day_targets: dict[str, list[float]], local_date: str, day_window: int) -> float | None:
    completed_days = [
        values
        for day_key, values in sorted(previous_day_targets.items())
        if day_key != local_date and len(values) == 24
    ]
    if len(completed_days) < day_window:
        return None
    recent_days = completed_days[-day_window:]
    spreads = [max(day_values) - min(day_values) for day_values in recent_days]
    return sum(spreads) / len(spreads)


def _rolling_spike_count(
    target_history: list[float | None],
    count_window_hours: int,
    spike_window_hours: int,
    spike_tail_probability: float,
) -> float | None:
    if len(target_history) < spike_window_hours + count_window_hours:
        return None
    relevant_history = target_history[-(spike_window_hours + count_window_hours):]
    if any(value is None for value in relevant_history):
        return None
    numeric_history = [value for value in relevant_history if value is not None]
    threshold_history = numeric_history[:-count_window_hours]
    count_history = numeric_history[-count_window_hours:]
    if not threshold_history:
        return None
    upper_threshold = _empirical_quantile(threshold_history, 1.0 - spike_tail_probability)
    lower_threshold = _empirical_quantile(threshold_history, spike_tail_probability)
    return float(
        sum(1 for value in count_history if value > upper_threshold or value < lower_threshold)
    )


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


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
