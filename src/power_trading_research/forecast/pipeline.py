from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

from ..config import ProjectConfig
from ..data import SPLIT_COLUMN
from ..features import FORECAST_DATASET_NAME
from .registry import build_forecast_layouts, validate_forecast_spec

SUMMARY_FILE_NAME = 'train_forecast_summary.json'
RESERVED_COLUMNS = {'utc_timestamp', 'cet_cest_timestamp', SPLIT_COLUMN}


@dataclass(frozen=True)
class ModelRunResult:
    model_id: str
    backend: str
    prediction_file: Path
    metrics_file: Path
    row_count: int


@dataclass(frozen=True)
class ForecastTrainingResult:
    summary_path: Path
    model_results: tuple[ModelRunResult, ...]
    feature_columns: tuple[str, ...]


def train_forecast_models(config: ProjectConfig) -> ForecastTrainingResult:
    issues = validate_forecast_spec(config.forecast)
    if issues:
        raise ValueError('Forecast spec validation failed: ' + ' | '.join(issues))

    dataset_path = config.dataset.processed_dir / 'features' / FORECAST_DATASET_NAME
    if not dataset_path.exists():
        raise FileNotFoundError(f'Missing forecast dataset: {dataset_path}')

    rows, fieldnames = _load_forecast_dataset(dataset_path)
    if not rows:
        raise ValueError('Forecast dataset is empty.')

    target_column = config.dataset.target_column
    feature_columns = tuple(
        column for column in fieldnames if column not in RESERVED_COLUMNS and column != target_column
    )
    if not feature_columns:
        raise ValueError('No feature columns were found in the forecast dataset.')

    split_names = config.split.names()
    split_rows = _group_rows_by_split(rows, split_names)
    train_rows = split_rows['train']
    if not train_rows:
        raise ValueError('Forecast dataset has no train rows.')

    config.forecast_output_root.mkdir(parents=True, exist_ok=True)
    layouts = build_forecast_layouts(config)
    model_results: list[ModelRunResult] = []
    summary_payload = {
        'dataset': str(dataset_path),
        'feature_columns': list(feature_columns),
        'target_column': target_column,
        'models': [],
    }

    linear_weights: list[float] | None = None
    train_residuals: list[float] | None = None

    for layout in layouts:
        layout.root_dir.mkdir(parents=True, exist_ok=True)
        if layout.model_id == 'naive_24h':
            predictions = _predict_from_column(rows, 'target_lag_24h')
            backend = 'lag_baseline'
            payload = _build_point_payload(rows, predictions, target_column)
        elif layout.model_id == 'naive_168h':
            predictions = _predict_from_column(rows, 'target_lag_168h')
            backend = 'seasonal_lag_baseline'
            payload = _build_point_payload(rows, predictions, target_column)
        elif layout.model_id == 'linear_baseline':
            linear_weights = _fit_linear_regression(train_rows, feature_columns, target_column)
            predictions = _predict_linear(rows, feature_columns, linear_weights)
            train_residuals = _compute_residuals(train_rows, feature_columns, linear_weights, target_column)
            backend = 'ordinary_least_squares'
            payload = _build_point_payload(rows, predictions, target_column)
        elif layout.model_id == 'lightgbm_point':
            payload, backend = _train_point_model(rows, train_rows, feature_columns, target_column)
        elif layout.model_id == 'lightgbm_quantile':
            payload, backend = _train_quantile_model(rows, train_rows, feature_columns, target_column, config.forecast.quantiles)
        else:
            raise ValueError(f'Unsupported model id: {layout.model_id}')

        _write_predictions(layout.prediction_file, payload['fieldnames'], payload['rows'])
        metrics_payload = _build_metrics_payload(
            rows=payload['rows'],
            model_id=layout.model_id,
            backend=backend,
            split_names=split_names,
            quantiles=config.forecast.quantiles if layout.model_id == 'lightgbm_quantile' else (),
        )
        layout.metrics_file.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding='utf-8')

        model_result = ModelRunResult(
            model_id=layout.model_id,
            backend=backend,
            prediction_file=layout.prediction_file,
            metrics_file=layout.metrics_file,
            row_count=len(payload['rows']),
        )
        model_results.append(model_result)
        summary_payload['models'].append(
            {
                'model_id': layout.model_id,
                'backend': backend,
                'prediction_file': str(layout.prediction_file),
                'metrics_file': str(layout.metrics_file),
                'row_count': len(payload['rows']),
            }
        )

    summary_path = config.forecast_output_root / SUMMARY_FILE_NAME
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding='utf-8')
    return ForecastTrainingResult(
        summary_path=summary_path,
        model_results=tuple(model_results),
        feature_columns=feature_columns,
    )


def _train_point_model(
    rows: list[dict[str, str]],
    train_rows: list[dict[str, str]],
    feature_columns: tuple[str, ...],
    target_column: str,
) -> tuple[dict[str, object], str]:
    booster = _fit_lightgbm(train_rows, feature_columns, target_column, objective='regression', alpha=None)
    if booster is not None:
        predictions = _predict_lightgbm(rows, feature_columns, booster)
        return _build_point_payload(rows, predictions, target_column), 'lightgbm_regression'

    linear_weights = _fit_linear_regression(train_rows, feature_columns, target_column)
    predictions = _predict_linear(rows, feature_columns, linear_weights)
    return _build_point_payload(rows, predictions, target_column), 'fallback_linear_regression'


def _train_quantile_model(
    rows: list[dict[str, str]],
    train_rows: list[dict[str, str]],
    feature_columns: tuple[str, ...],
    target_column: str,
    quantiles: tuple[float, ...],
) -> tuple[dict[str, object], str]:
    quantile_boosters = {
        quantile: _fit_lightgbm(train_rows, feature_columns, target_column, objective='quantile', alpha=quantile)
        for quantile in quantiles
    }
    if all(booster is not None for booster in quantile_boosters.values()):
        quantile_predictions = []
        per_quantile = {
            quantile: _predict_lightgbm(rows, feature_columns, quantile_boosters[quantile])
            for quantile in quantiles
        }
        for index in range(len(rows)):
            prediction_row = {
                f'prediction_q{_quantile_label(quantile)}': per_quantile[quantile][index]
                for quantile in quantiles
            }
            q50_key = f'prediction_q{_quantile_label(0.5)}'
            prediction_row['prediction'] = prediction_row.get(q50_key, next(iter(prediction_row.values())))
            quantile_predictions.append(prediction_row)
        return _build_quantile_payload(rows, quantile_predictions, target_column, quantiles), 'lightgbm_quantile'

    linear_weights = _fit_linear_regression(train_rows, feature_columns, target_column)
    train_residuals = _compute_residuals(train_rows, feature_columns, linear_weights, target_column)
    quantile_predictions = _predict_quantiles(
        rows,
        feature_columns,
        linear_weights,
        train_residuals,
        quantiles,
    )
    return _build_quantile_payload(rows, quantile_predictions, target_column, quantiles), 'fallback_residual_quantile'


def _fit_lightgbm(
    rows: list[dict[str, str]],
    feature_columns: tuple[str, ...],
    target_column: str,
    objective: str,
    alpha: float | None,
):
    try:
        import lightgbm as lgb
        import numpy as np
    except ImportError:
        return None

    train_x = np.asarray([[float(row[column]) for column in feature_columns] for row in rows], dtype=float)
    train_y = np.asarray([float(row[target_column]) for row in rows], dtype=float)
    params: dict[str, object] = {
        'objective': objective,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'min_data_in_leaf': 20,
        'feature_pre_filter': False,
        'verbosity': -1,
        'seed': 42,
        'num_threads': 1,
    }
    if objective == 'regression':
        params['metric'] = ['l1', 'l2']
    elif objective == 'quantile':
        params['metric'] = ['quantile']
        params['alpha'] = alpha
    else:
        raise ValueError(f'Unsupported LightGBM objective: {objective}')

    dataset = lgb.Dataset(train_x, label=train_y, feature_name=list(feature_columns))
    return lgb.train(params, dataset, num_boost_round=200)


def _predict_lightgbm(rows: list[dict[str, str]], feature_columns: tuple[str, ...], booster) -> list[float]:
    import numpy as np

    feature_matrix = np.asarray([[float(row[column]) for column in feature_columns] for row in rows], dtype=float)
    return [float(value) for value in booster.predict(feature_matrix)]


def _load_forecast_dataset(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open('r', encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        return list(reader), fieldnames


def _group_rows_by_split(rows: list[dict[str, str]], split_names: tuple[str, ...]) -> dict[str, list[dict[str, str]]]:
    grouped = {split_name: [] for split_name in split_names}
    for row in rows:
        split_name = row.get(SPLIT_COLUMN, '')
        if split_name in grouped:
            grouped[split_name].append(row)
    return grouped


def _predict_from_column(rows: list[dict[str, str]], column_name: str) -> list[float]:
    predictions: list[float] = []
    for row in rows:
        value = row.get(column_name, '')
        if value == '':
            raise ValueError(f'Required baseline column is missing: {column_name}')
        predictions.append(float(value))
    return predictions


def _fit_linear_regression(
    rows: list[dict[str, str]],
    feature_columns: tuple[str, ...],
    target_column: str,
) -> list[float]:
    dimension = len(feature_columns) + 1
    xtx = [[0.0 for _ in range(dimension)] for _ in range(dimension)]
    xty = [0.0 for _ in range(dimension)]

    for row in rows:
        x_vector = [1.0] + [float(row[column]) for column in feature_columns]
        y_value = float(row[target_column])
        for i in range(dimension):
            xty[i] += x_vector[i] * y_value
            for j in range(dimension):
                xtx[i][j] += x_vector[i] * x_vector[j]

    ridge = 1e-6
    for index in range(dimension):
        xtx[index][index] += ridge

    return _solve_linear_system(xtx, xty)


def _solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    size = len(vector)
    augmented = [row[:] + [vector[index]] for index, row in enumerate(matrix)]

    for pivot_index in range(size):
        pivot_row = max(range(pivot_index, size), key=lambda row_index: abs(augmented[row_index][pivot_index]))
        if abs(augmented[pivot_row][pivot_index]) < 1e-12:
            raise ValueError('Linear system is singular and cannot be solved.')
        if pivot_row != pivot_index:
            augmented[pivot_index], augmented[pivot_row] = augmented[pivot_row], augmented[pivot_index]

        pivot_value = augmented[pivot_index][pivot_index]
        for column_index in range(pivot_index, size + 1):
            augmented[pivot_index][column_index] /= pivot_value

        for row_index in range(size):
            if row_index == pivot_index:
                continue
            factor = augmented[row_index][pivot_index]
            if factor == 0:
                continue
            for column_index in range(pivot_index, size + 1):
                augmented[row_index][column_index] -= factor * augmented[pivot_index][column_index]

    return [augmented[row_index][size] for row_index in range(size)]


def _predict_linear(rows: list[dict[str, str]], feature_columns: tuple[str, ...], weights: list[float]) -> list[float]:
    predictions: list[float] = []
    for row in rows:
        prediction = weights[0]
        for weight, column in zip(weights[1:], feature_columns, strict=False):
            prediction += weight * float(row[column])
        predictions.append(prediction)
    return predictions


def _compute_residuals(
    rows: list[dict[str, str]],
    feature_columns: tuple[str, ...],
    weights: list[float],
    target_column: str,
) -> list[float]:
    residuals: list[float] = []
    for row, prediction in zip(rows, _predict_linear(rows, feature_columns, weights), strict=False):
        residuals.append(float(row[target_column]) - prediction)
    return residuals


def _predict_quantiles(
    rows: list[dict[str, str]],
    feature_columns: tuple[str, ...],
    weights: list[float],
    residuals: list[float],
    quantiles: tuple[float, ...],
) -> list[dict[str, float]]:
    point_predictions = _predict_linear(rows, feature_columns, weights)
    residual_offsets = {quantile: _empirical_quantile(residuals, quantile) for quantile in quantiles}
    predictions: list[dict[str, float]] = []
    for point_prediction in point_predictions:
        quantile_prediction = {
            f'prediction_q{_quantile_label(quantile)}': point_prediction + residual_offsets[quantile]
            for quantile in quantiles
        }
        q50_key = next((key for key in quantile_prediction if key.endswith('50')), None)
        quantile_prediction['prediction'] = (
            quantile_prediction[q50_key] if q50_key is not None else point_prediction
        )
        predictions.append(quantile_prediction)
    return predictions


def _empirical_quantile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError('Cannot compute quantiles without residuals.')
    position = quantile * (len(ordered) - 1)
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return ordered[lower_index]
    lower_value = ordered[lower_index]
    upper_value = ordered[upper_index]
    weight = position - lower_index
    return lower_value + (upper_value - lower_value) * weight


def _build_point_payload(rows: list[dict[str, str]], predictions: list[float], target_column: str) -> dict[str, object]:
    fieldnames = ['utc_timestamp', 'cet_cest_timestamp', SPLIT_COLUMN, 'actual', 'prediction', 'absolute_error']
    payload_rows: list[dict[str, str]] = []
    for row, prediction in zip(rows, predictions, strict=False):
        actual = float(row[target_column])
        payload_rows.append(
            {
                'utc_timestamp': row['utc_timestamp'],
                'cet_cest_timestamp': row['cet_cest_timestamp'],
                SPLIT_COLUMN: row[SPLIT_COLUMN],
                'actual': _format_number(actual),
                'prediction': _format_number(prediction),
                'absolute_error': _format_number(abs(actual - prediction)),
            }
        )
    return {'fieldnames': fieldnames, 'rows': payload_rows}


def _build_quantile_payload(
    rows: list[dict[str, str]],
    predictions: list[dict[str, float]],
    target_column: str,
    quantiles: tuple[float, ...],
) -> dict[str, object]:
    quantile_columns = [f'prediction_q{_quantile_label(quantile)}' for quantile in quantiles]
    fieldnames = ['utc_timestamp', 'cet_cest_timestamp', SPLIT_COLUMN, 'actual', 'prediction', *quantile_columns]
    payload_rows: list[dict[str, str]] = []
    for row, prediction_row in zip(rows, predictions, strict=False):
        actual = float(row[target_column])
        payload = {
            'utc_timestamp': row['utc_timestamp'],
            'cet_cest_timestamp': row['cet_cest_timestamp'],
            SPLIT_COLUMN: row[SPLIT_COLUMN],
            'actual': _format_number(actual),
            'prediction': _format_number(prediction_row['prediction']),
        }
        for column in quantile_columns:
            payload[column] = _format_number(prediction_row[column])
        payload_rows.append(payload)
    return {'fieldnames': fieldnames, 'rows': payload_rows}


def _write_predictions(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_metrics_payload(
    rows: list[dict[str, str]],
    model_id: str,
    backend: str,
    split_names: tuple[str, ...],
    quantiles: tuple[float, ...],
) -> dict[str, object]:
    metrics = {
        split_name: _compute_split_metrics(split_rows, quantiles)
        for split_name, split_rows in _group_prediction_rows(rows, split_names).items()
    }
    return {
        'model_id': model_id,
        'backend': backend,
        'split_metrics': metrics,
    }


def _group_prediction_rows(rows: list[dict[str, str]], split_names: tuple[str, ...]) -> dict[str, list[dict[str, str]]]:
    grouped = {split_name: [] for split_name in split_names}
    for row in rows:
        split_name = row.get(SPLIT_COLUMN, '')
        if split_name in grouped:
            grouped[split_name].append(row)
    return grouped


def _compute_split_metrics(rows: list[dict[str, str]], quantiles: tuple[float, ...]) -> dict[str, float | None]:
    if not rows:
        return {
            'row_count': 0,
            'mae': None,
            'rmse': None,
            'smape': None,
            'pinball_loss': None,
            'prediction_interval_coverage': None,
        }

    actual_values = [float(row['actual']) for row in rows]
    prediction_values = [float(row['prediction']) for row in rows]
    errors = [prediction - actual for actual, prediction in zip(actual_values, prediction_values, strict=False)]
    absolute_errors = [abs(error) for error in errors]
    mae = sum(absolute_errors) / len(absolute_errors)
    rmse = math.sqrt(sum(error * error for error in errors) / len(errors))
    smape = sum(_safe_smape(actual, prediction) for actual, prediction in zip(actual_values, prediction_values, strict=False)) / len(rows)

    metrics: dict[str, float | None] = {
        'row_count': float(len(rows)),
        'mae': mae,
        'rmse': rmse,
        'smape': smape,
    }

    if quantiles:
        pinball_losses: list[float] = []
        ordered_quantiles = list(quantiles)
        for quantile in ordered_quantiles:
            column_name = f'prediction_q{_quantile_label(quantile)}'
            predicted_quantiles = [float(row[column_name]) for row in rows]
            pinball_losses.append(
                sum(_pinball_loss(actual, predicted, quantile) for actual, predicted in zip(actual_values, predicted_quantiles, strict=False))
                / len(rows)
            )
        metrics['pinball_loss'] = sum(pinball_losses) / len(pinball_losses)

        lower_quantile = next((q for q in ordered_quantiles if q < 0.5), None)
        upper_quantile = next((q for q in reversed(ordered_quantiles) if q > 0.5), None)
        if lower_quantile is not None and upper_quantile is not None:
            lower_column = f'prediction_q{_quantile_label(lower_quantile)}'
            upper_column = f'prediction_q{_quantile_label(upper_quantile)}'
            covered = 0
            for row, actual in zip(rows, actual_values, strict=False):
                lower_value = float(row[lower_column])
                upper_value = float(row[upper_column])
                if lower_value <= actual <= upper_value:
                    covered += 1
            metrics['prediction_interval_coverage'] = covered / len(rows)
        else:
            metrics['prediction_interval_coverage'] = None
    else:
        metrics['pinball_loss'] = None
        metrics['prediction_interval_coverage'] = None

    return metrics


def _safe_smape(actual: float, prediction: float) -> float:
    denominator = abs(actual) + abs(prediction)
    if denominator == 0:
        return 0.0
    return 2.0 * abs(prediction - actual) / denominator


def _pinball_loss(actual: float, predicted: float, quantile: float) -> float:
    error = actual - predicted
    if error >= 0:
        return quantile * error
    return (1 - quantile) * (-error)


def _format_number(value: float) -> str:
    return format(value, '.10g')


def _quantile_label(quantile: float) -> str:
    return f'{int(round(quantile * 100)):02d}'
