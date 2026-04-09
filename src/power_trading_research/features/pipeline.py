from __future__ import annotations

import csv
import json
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
        + list(registry.lag_features)
        + list(registry.rolling_features)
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

    with modeling_table_path.open('r', encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            local_timestamp = parse_timestamp(row[config.dataset.local_column])
            target_value = _parse_optional_float(row[config.dataset.target_column])
            prepared_row: dict[str, str] = {
                config.dataset.utc_column: row[config.dataset.utc_column],
                config.dataset.local_column: row[config.dataset.local_column],
                SPLIT_COLUMN: row.get(SPLIT_COLUMN, ''),
                config.dataset.target_column: _format_optional_number(target_value),
            }

            for column in registry.forecast_safe_raw_columns:
                prepared_row[column] = _format_optional_number(_parse_optional_float(row.get(column, '')))

            prepared_row.update(_build_calendar_features(local_timestamp, registry.calendar_features))
            prepared_row.update(_build_lag_features(target_history, config.forecast.lag_hours))
            prepared_row.update(_build_rolling_features(target_history, config.forecast.rolling_windows))

            all_rows.append(prepared_row)
            if _is_model_ready(prepared_row, config.dataset.target_column, feature_columns, split_names):
                model_ready_rows.append(prepared_row)
                split_name = prepared_row[SPLIT_COLUMN]
                split_rows[split_name].append(prepared_row)
                split_counts[split_name] += 1

            target_history.append(target_value)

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


def _build_lag_features(history: list[float | None], lag_hours: tuple[int, ...]) -> dict[str, str]:
    values: dict[str, str] = {}
    for lag in lag_hours:
        lag_value = history[-lag] if len(history) >= lag else None
        values[f'target_lag_{lag}h'] = _format_optional_number(lag_value)
    return values


def _build_rolling_features(history: list[float | None], rolling_windows: tuple[int, ...]) -> dict[str, str]:
    values: dict[str, str] = {}
    for window in rolling_windows:
        window_values = history[-window:] if len(history) >= window else []
        if len(window_values) == window and all(value is not None for value in window_values):
            numeric_values = [value for value in window_values if value is not None]
            mean_value = sum(numeric_values) / window
            std_value = pstdev(numeric_values)
            values[f'target_rolling_mean_{window}h'] = format(mean_value, '.10g')
            values[f'target_rolling_std_{window}h'] = format(std_value, '.10g')
        else:
            values[f'target_rolling_mean_{window}h'] = ''
            values[f'target_rolling_std_{window}h'] = ''
    return values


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


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
