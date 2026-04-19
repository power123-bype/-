from __future__ import annotations

import csv
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

from ..config import ProjectConfig
from ..data import SPLIT_COLUMN
from ..degradation import effective_cycle_margin, degradation_penalty, resolve_degradation_spec
from ..features import FORECAST_DATASET_NAME
from .registry import build_forecast_layouts, validate_forecast_spec

SUMMARY_FILE_NAME = 'train_forecast_summary.json'
RESERVED_COLUMNS = {'utc_timestamp', 'cet_cest_timestamp', SPLIT_COLUMN}
SIDE_MODEL_OUTPUT_COLUMNS = (
    'side_top3_score',
    'side_bottom3_score',
    'side_daily_spread_prediction',
    'side_positive_spike_score',
    'side_negative_spike_score',
    'side_negative_price_score',
    'side_low_price_score',
    'side_profitable_cycle_score',
    'side_profitable_sell_score',
)
SIDE_MODEL_FEATURE_COLUMNS = tuple(
    column
    for column in SIDE_MODEL_OUTPUT_COLUMNS
    if column not in {'side_profitable_cycle_score', 'side_profitable_sell_score'}
)
RECALL_FOCUSED_SIDE_MODELS = {
    'side_negative_price_score',
    'side_low_price_score',
    'side_profitable_cycle_score',
    'side_profitable_sell_score',
}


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
    base_feature_columns = tuple(
        column for column in fieldnames if column not in RESERVED_COLUMNS and column != target_column
    )
    if not base_feature_columns:
        raise ValueError('No feature columns were found in the forecast dataset.')

    augmented_rows, side_feature_columns, side_model_summary = _augment_with_side_model_predictions(
        rows=rows,
        feature_columns=base_feature_columns,
        target_column=target_column,
        config=config,
    )
    feature_columns = base_feature_columns + side_feature_columns

    split_names = config.split.names()
    split_rows = _group_rows_by_split(augmented_rows, split_names)
    train_rows = split_rows['train']
    validation_rows = split_rows.get('validation', [])
    if not train_rows:
        raise ValueError('Forecast dataset has no train rows.')
    if not validation_rows:
        raise ValueError('Forecast dataset has no validation rows for model selection.')

    linear_weights = _fit_linear_regression(train_rows, feature_columns, target_column)
    linear_predictions_all = _predict_linear(augmented_rows, feature_columns, linear_weights)
    linear_predictions_validation = _predict_linear(validation_rows, feature_columns, linear_weights)

    config.forecast_output_root.mkdir(parents=True, exist_ok=True)
    layouts = build_forecast_layouts(config)
    model_results: list[ModelRunResult] = []
    summary_payload: dict[str, object] = {
        'dataset': str(dataset_path),
        'feature_columns': list(feature_columns),
        'base_feature_columns': list(base_feature_columns),
        'side_feature_columns': list(side_feature_columns),
        'side_output_columns': list(SIDE_MODEL_OUTPUT_COLUMNS),
        'target_column': target_column,
        'side_models': side_model_summary,
        'models': [],
    }

    for layout in layouts:
        layout.root_dir.mkdir(parents=True, exist_ok=True)
        model_summary: dict[str, object] = {'model_id': layout.model_id}
        if layout.model_id == 'naive_24h':
            predictions = _predict_from_column(augmented_rows, 'target_lag_24h')
            backend = 'lag_baseline'
            payload = _build_point_payload(augmented_rows, predictions, target_column)
        elif layout.model_id == 'naive_168h':
            predictions = _predict_from_column(augmented_rows, 'target_lag_168h')
            backend = 'seasonal_lag_baseline'
            payload = _build_point_payload(augmented_rows, predictions, target_column)
        elif layout.model_id == 'linear_baseline':
            backend = 'ordinary_least_squares'
            payload = _build_point_payload(
                augmented_rows,
                linear_predictions_all,
                target_column,
                linear_predictions=linear_predictions_all,
                prediction_source='linear_baseline',
            )
            model_summary['selected_params'] = {'backend': backend}
        elif layout.model_id == 'lightgbm_point':
            payload, backend, model_summary = _train_point_model(
                rows=augmented_rows,
                train_rows=train_rows,
                validation_rows=validation_rows,
                feature_columns=feature_columns,
                target_column=target_column,
                config=config,
                linear_predictions_all=linear_predictions_all,
                linear_predictions_validation=linear_predictions_validation,
            )
        elif layout.model_id == 'lightgbm_quantile':
            payload, backend, model_summary = _train_quantile_model(
                rows=augmented_rows,
                train_rows=train_rows,
                validation_rows=validation_rows,
                feature_columns=feature_columns,
                target_column=target_column,
                config=config,
                linear_predictions_all=linear_predictions_all,
                linear_predictions_validation=linear_predictions_validation,
            )
        else:
            raise ValueError(f'Unsupported model id: {layout.model_id}')

        _write_predictions(layout.prediction_file, payload['fieldnames'], payload['rows'])
        metrics_payload = _build_metrics_payload(
            rows=payload['rows'],
            model_id=layout.model_id,
            backend=backend,
            split_names=split_names,
            config=config,
            side_model_summary=side_model_summary,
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
                **model_summary,
            }
        )

    summary_path = config.forecast_output_root / SUMMARY_FILE_NAME
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding='utf-8')
    return ForecastTrainingResult(
        summary_path=summary_path,
        model_results=tuple(model_results),
        feature_columns=feature_columns,
    )


def _augment_with_side_model_predictions(
    rows: list[dict[str, str]],
    feature_columns: tuple[str, ...],
    target_column: str,
    config: ProjectConfig,
) -> tuple[list[dict[str, str]], tuple[str, ...], dict[str, object]]:
    target_payloads = _build_side_targets(rows, target_column, config)
    augmented_rows = [dict(row) for row in rows]
    side_summary: dict[str, object] = {}
    lgb_modules = _load_lightgbm_modules()

    for feature_name, payload in target_payloads.items():
        side_target_column = f'__{feature_name}_target'
        train_rows: list[dict[str, str]] = []
        validation_rows: list[dict[str, str]] = []
        validation_targets: list[float] = []
        for row, target_value in zip(augmented_rows, payload['targets'], strict=False):
            if target_value is not None:
                row[side_target_column] = _format_number(target_value)
                split_name = row.get(SPLIT_COLUMN, '')
                if split_name == 'train':
                    train_rows.append(row)
                elif split_name == 'validation':
                    validation_rows.append(row)
                    validation_targets.append(float(target_value))

        decision_threshold: float | None = None
        threshold_selection: dict[str, float | None] | None = None
        if not train_rows:
            predictions = [0.0 for _ in augmented_rows]
            backend = 'constant_zero'
        else:
            candidate_runs: list[dict[str, object]] = []
            weights = _fit_linear_regression(train_rows, feature_columns, side_target_column)
            linear_predictions = _predict_linear(augmented_rows, feature_columns, weights)
            linear_validation_predictions = _predict_linear(validation_rows, feature_columns, weights) if validation_rows else []
            if payload['kind'] == 'binary':
                linear_predictions = [min(max(value, 0.0), 1.0) for value in linear_predictions]
                linear_validation_predictions = [min(max(value, 0.0), 1.0) for value in linear_validation_predictions]
            elif payload['kind'] == 'nonnegative':
                linear_predictions = [max(value, 0.0) for value in linear_predictions]
            linear_threshold = (
                _select_binary_decision_threshold(
                    validation_targets,
                    linear_validation_predictions,
                    feature_name,
                    config,
                )
                if payload['kind'] == 'binary'
                else None
            )
            candidate_runs.append(
                {
                    'backend': 'ordinary_least_squares',
                    'predictions': linear_predictions,
                    'threshold_selection': linear_threshold,
                }
            )

            if (
                payload['kind'] == 'binary'
                and feature_name in RECALL_FOCUSED_SIDE_MODELS
                and lgb_modules is not None
                and _has_binary_variation(train_rows, side_target_column)
            ):
                try:
                    lgb_params = _default_side_binary_params(config)
                    booster = _fit_lightgbm_candidate(
                        train_rows=train_rows,
                        validation_rows=validation_rows or train_rows,
                        feature_columns=feature_columns,
                        target_column=side_target_column,
                        objective='binary',
                        alpha=None,
                        params=lgb_params,
                        config=config,
                        lgb_modules=lgb_modules,
                    )
                    binary_predictions = _predict_lightgbm(augmented_rows, feature_columns, booster, lgb_modules)
                    validation_predictions = _predict_lightgbm(validation_rows, feature_columns, booster, lgb_modules) if validation_rows else []
                    candidate_runs.append(
                        {
                            'backend': 'lightgbm_binary_classifier',
                            'predictions': [min(max(value, 0.0), 1.0) for value in binary_predictions],
                            'threshold_selection': _select_binary_decision_threshold(
                                validation_targets,
                                validation_predictions,
                                feature_name,
                                config,
                            ),
                        }
                    )
                except ValueError:
                    pass

            selected_candidate = candidate_runs[0]
            for candidate in candidate_runs[1:]:
                if _is_better_side_binary_candidate(
                    candidate.get('threshold_selection'),
                    selected_candidate.get('threshold_selection'),
                ):
                    selected_candidate = candidate
            predictions = list(selected_candidate['predictions'])  # type: ignore[arg-type]
            backend = str(selected_candidate['backend'])
            threshold_selection = selected_candidate.get('threshold_selection')  # type: ignore[assignment]
            if threshold_selection is not None:
                decision_threshold = float(threshold_selection['threshold'] or 0.5)

        if payload['kind'] == 'binary':
            predictions = [min(max(value, 0.0), 1.0) for value in predictions]
            if decision_threshold is None:
                decision_threshold = 0.5
        elif payload['kind'] == 'nonnegative':
            predictions = [max(value, 0.0) for value in predictions]

        for row, prediction in zip(augmented_rows, predictions, strict=False):
            row[feature_name] = _format_number(prediction)
            row.pop(side_target_column, None)

        side_summary[feature_name] = {
            'backend': backend,
            'target_kind': payload['kind'],
        }
        if decision_threshold is not None:
            side_summary[feature_name]['decision_threshold'] = decision_threshold
        if threshold_selection is not None:
            side_summary[feature_name]['selection_objective'] = threshold_selection.get('selection_objective')
            side_summary[feature_name]['pr_auc'] = threshold_selection.get('pr_auc')
            side_summary[feature_name]['brier_score'] = threshold_selection.get('brier_score')
            side_summary[feature_name]['validation_threshold_metrics'] = threshold_selection

    return augmented_rows, SIDE_MODEL_FEATURE_COLUMNS, side_summary


def _default_side_binary_params(config: ProjectConfig) -> dict[str, float | int]:
    return {
        'num_leaves': min(config.forecast.lgbm_tuning_grid.num_leaves),
        'min_data_in_leaf': min(config.forecast.lgbm_tuning_grid.min_data_in_leaf),
        'feature_fraction': max(config.forecast.lgbm_tuning_grid.feature_fraction),
        'lambda_l2': min(config.forecast.lgbm_tuning_grid.lambda_l2),
        'learning_rate': min(config.forecast.lgbm_tuning_grid.learning_rate),
    }


def _has_binary_variation(rows: list[dict[str, str]], target_column: str) -> bool:
    labels = {float(row[target_column]) for row in rows}
    return len(labels) >= 2


def _select_binary_decision_threshold(
    actual_labels: list[float],
    predicted_scores: list[float],
    feature_name: str,
    config: ProjectConfig,
) -> dict[str, float | None]:
    if not actual_labels or not predicted_scores:
        return {
            'threshold': 0.5,
            'precision': None,
            'recall': None,
            'f1': None,
            'f0_5': None,
            'f2': None,
            'pr_auc': None,
            'brier_score': None,
            'predicted_positive_share': None,
            'selection_objective': None,
            'selection_score': None,
        }

    selection_objective = _side_threshold_objective(feature_name, config)
    pr_auc = _average_precision_score(actual_labels, predicted_scores)
    brier_score = _brier_score(actual_labels, predicted_scores)
    selected: dict[str, float | None] | None = None
    for threshold in _side_threshold_grid(feature_name):
        predicted_labels = [1.0 if score >= threshold else 0.0 for score in predicted_scores]
        precision, recall, f1 = _precision_recall_f1(actual_labels, predicted_labels)
        f0_5 = _f_beta_score(precision, recall, beta=0.5)
        f2 = _f_beta_score(precision, recall, beta=2.0)
        selection_score = _binary_selection_score(selection_objective, precision, recall, f1, f0_5, f2)
        candidate = {
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'f0_5': f0_5,
            'f2': f2,
            'pr_auc': pr_auc,
            'brier_score': brier_score,
            'predicted_positive_share': (
                sum(predicted_labels) / len(predicted_labels)
                if predicted_labels
                else None
            ),
            'selection_objective': selection_objective,
            'selection_score': selection_score,
        }
        if _is_better_side_binary_candidate(candidate, selected):
            selected = candidate

    return selected or {
        'threshold': 0.5,
        'precision': None,
        'recall': None,
        'f1': None,
        'f0_5': None,
        'f2': None,
        'pr_auc': pr_auc,
        'brier_score': brier_score,
        'predicted_positive_share': None,
        'selection_objective': selection_objective,
        'selection_score': None,
    }


def _side_threshold_grid(feature_name: str) -> tuple[float, ...]:
    if feature_name == 'side_negative_price_score':
        return (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)
    if feature_name == 'side_low_price_score':
        return (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
    if feature_name == 'side_profitable_cycle_score':
        return (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
    if feature_name == 'side_profitable_sell_score':
        return (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
    return (0.5,)


def _side_threshold_objective(feature_name: str, config: ProjectConfig) -> str:
    if feature_name in {'side_profitable_cycle_score', 'side_profitable_sell_score'}:
        return config.forecast.profitable_side_threshold_objective
    return 'f2'


def _binary_selection_score(
    objective: str,
    precision: float | None,
    recall: float | None,
    f1: float | None,
    f0_5: float | None,
    f2: float | None,
) -> float:
    if objective == 'f0_5':
        return _metric_or_default({'value': f0_5}, 'value', -math.inf)
    if objective == 'f1':
        return _metric_or_default({'value': f1}, 'value', -math.inf)
    return _metric_or_default({'value': f2}, 'value', -math.inf)


def _is_better_side_binary_candidate(
    candidate: dict[str, float | None] | None,
    current: dict[str, float | None] | None,
) -> bool:
    if current is None:
        return True
    candidate_tuple = (
        _metric_or_default(candidate or {}, 'selection_score', -math.inf),
        _metric_or_default(candidate or {}, 'precision', -math.inf),
        _metric_or_default(candidate or {}, 'recall', -math.inf),
        -_metric_or_default(candidate or {}, 'threshold', math.inf),
    )
    current_tuple = (
        _metric_or_default(current or {}, 'selection_score', -math.inf),
        _metric_or_default(current or {}, 'precision', -math.inf),
        _metric_or_default(current or {}, 'recall', -math.inf),
        -_metric_or_default(current or {}, 'threshold', math.inf),
    )
    return candidate_tuple > current_tuple


def _build_side_targets(
    rows: list[dict[str, str]],
    target_column: str,
    config: ProjectConfig,
) -> dict[str, dict[str, object]]:
    grouped: dict[str, list[tuple[int, dict[str, str]]]] = {}
    for index, row in enumerate(rows):
        grouped.setdefault(row['cet_cest_timestamp'][:10], []).append((index, row))

    top3_targets: list[float | None] = [None] * len(rows)
    bottom3_targets: list[float | None] = [None] * len(rows)
    daily_spread_targets: list[float | None] = [None] * len(rows)
    for day_rows in grouped.values():
        ordered = sorted(day_rows, key=lambda item: item[1]['cet_cest_timestamp'])
        if len(ordered) != 24:
            continue
        actual_values = [float(row[target_column]) for _, row in ordered]
        spread = max(actual_values) - min(actual_values)
        top3 = _top_k_indices(actual_values, 3, reverse=True)
        bottom3 = _top_k_indices(actual_values, 3, reverse=False)
        for local_index, (row_index, _) in enumerate(ordered):
            top3_targets[row_index] = 1.0 if local_index in top3 else 0.0
            bottom3_targets[row_index] = 1.0 if local_index in bottom3 else 0.0
            daily_spread_targets[row_index] = spread

    positive_spike_targets, negative_spike_targets = _build_spike_labels(
        rows=rows,
        target_column=target_column,
        lookback_hours=config.forecast.spike_window_hours,
        tail_probability=config.forecast.spike_tail_probability,
    )
    negative_price_targets = [
        1.0 if float(row[target_column]) < config.forecast.negative_price_threshold_eur_per_mwh else 0.0
        for row in rows
    ]
    low_price_targets = [
        1.0 if float(row[target_column]) <= config.forecast.low_price_threshold_eur_per_mwh else 0.0
        for row in rows
    ]
    profitable_cycle_targets, profitable_sell_targets = _build_profitable_cycle_labels(rows, target_column, config)
    return {
        'side_top3_score': {'targets': top3_targets, 'kind': 'binary'},
        'side_bottom3_score': {'targets': bottom3_targets, 'kind': 'binary'},
        'side_daily_spread_prediction': {'targets': daily_spread_targets, 'kind': 'nonnegative'},
        'side_positive_spike_score': {'targets': positive_spike_targets, 'kind': 'binary'},
        'side_negative_spike_score': {'targets': negative_spike_targets, 'kind': 'binary'},
        'side_negative_price_score': {'targets': negative_price_targets, 'kind': 'binary'},
        'side_low_price_score': {'targets': low_price_targets, 'kind': 'binary'},
        'side_profitable_cycle_score': {'targets': profitable_cycle_targets, 'kind': 'binary'},
        'side_profitable_sell_score': {'targets': profitable_sell_targets, 'kind': 'binary'},
    }


def _build_profitable_cycle_labels(
    rows: list[dict[str, str]],
    target_column: str,
    config: ProjectConfig,
) -> tuple[list[float], list[float]]:
    prices = [float(row[target_column]) for row in rows]
    horizon = max(1, config.forecast.profitable_label_horizon_hours)
    profitable_cycle_targets: list[float] = []
    profitable_sell_targets: list[float] = []

    for index, price in enumerate(prices):
        future_end = min(len(prices), index + horizon + 1)
        future_prices = prices[index + 1:future_end]
        profitable_cycle_targets.append(
            1.0 if any(_forecast_effective_cycle_margin(price, future_price, config) > 0 for future_price in future_prices) else 0.0
        )

        past_start = max(0, index - horizon)
        past_prices = prices[past_start:index]
        profitable_sell_targets.append(
            1.0 if any(_forecast_effective_cycle_margin(past_price, price, config) > 0 for past_price in past_prices) else 0.0
        )

    return profitable_cycle_targets, profitable_sell_targets


def _forecast_effective_cycle_margin(
    buy_price: float,
    sell_price: float,
    config: ProjectConfig,
) -> float:
    degradation_spec = resolve_degradation_spec(config.backtest, config.battery)
    return (
        effective_cycle_margin(
            buy_price,
            sell_price,
            config.battery,
            degradation_spec.resolved_cost_eur_per_mwh,
            degradation_spec.accounting_mode,
        )
        - config.forecast.profitable_label_margin_eur_per_mwh
    )


def _train_point_model(
    rows: list[dict[str, str]],
    train_rows: list[dict[str, str]],
    validation_rows: list[dict[str, str]],
    feature_columns: tuple[str, ...],
    target_column: str,
    config: ProjectConfig,
    linear_predictions_all: list[float],
    linear_predictions_validation: list[float],
) -> tuple[dict[str, object], str, dict[str, object]]:
    lgb_modules = _load_lightgbm_modules()
    selection_metric = config.forecast.point_selection_metric

    if lgb_modules is not None:
        candidate_runs: list[dict[str, object]] = []
        selected_booster = None
        selected_params: dict[str, float | int] | None = None
        selected_metrics: dict[str, float | None] | None = None
        selected_validation_predictions: list[float] | None = None

        for params in _iter_lgbm_parameter_grid(config):
            booster = _fit_lightgbm_candidate(
                train_rows=train_rows,
                validation_rows=validation_rows,
                feature_columns=feature_columns,
                target_column=target_column,
                objective='regression',
                alpha=None,
                params=params,
                config=config,
                lgb_modules=lgb_modules,
            )
            validation_predictions = _predict_lightgbm(validation_rows, feature_columns, booster, lgb_modules)
            validation_payload = _build_point_payload(validation_rows, validation_predictions, target_column)
            validation_metrics = _compute_split_metrics(validation_payload['rows'], config)
            candidate_runs.append(
                {
                    'params': params,
                    'validation_metrics': validation_metrics,
                    'best_iteration': _best_iteration_value(booster),
                }
            )
            if _is_better_candidate(validation_metrics, selected_metrics, selection_metric):
                selected_booster = booster
                selected_params = params
                selected_metrics = validation_metrics
                selected_validation_predictions = validation_predictions

        if selected_booster is None or selected_params is None or selected_metrics is None or selected_validation_predictions is None:
            raise ValueError('LightGBM point tuning produced no candidate result.')

        predictions = _predict_lightgbm(rows, feature_columns, selected_booster, lgb_modules)
        blended_predictions = _blend_predictions(
            primary_predictions=predictions,
            secondary_predictions=linear_predictions_all,
            linear_weight=config.forecast.ensemble_linear_weight,
        )
        blended_validation_predictions = _blend_predictions(
            primary_predictions=selected_validation_predictions,
            secondary_predictions=linear_predictions_validation,
            linear_weight=config.forecast.ensemble_linear_weight,
        )
        blended_validation_payload = _build_point_payload(
            validation_rows,
            blended_validation_predictions,
            target_column,
            linear_predictions=linear_predictions_validation,
            base_predictions=selected_validation_predictions,
            prediction_source='blend_candidate',
        )
        blended_validation_metrics = _compute_split_metrics(blended_validation_payload['rows'], config)
        blend_enabled = _is_better_candidate(blended_validation_metrics, selected_metrics, selection_metric)
        final_predictions = blended_predictions if blend_enabled else predictions
        final_validation_predictions = blended_validation_predictions if blend_enabled else selected_validation_predictions
        final_validation_metrics = blended_validation_metrics if blend_enabled else selected_metrics
        final_source = 'ensemble_blend' if blend_enabled else 'lightgbm_point'
        routed_predictions, routed_validation_predictions, routing_summary = _optimize_point_regime_router(
            rows=rows,
            validation_rows=validation_rows,
            base_predictions=final_predictions,
            validation_base_predictions=final_validation_predictions,
            linear_predictions_all=linear_predictions_all,
            linear_predictions_validation=linear_predictions_validation,
            target_column=target_column,
            config=config,
        )
        routed_validation_payload = _build_point_payload(
            validation_rows,
            routed_validation_predictions,
            target_column,
            linear_predictions=linear_predictions_validation,
            prediction_source='regime_router_candidate',
            regime_scores=routing_summary['validation_regime_scores'],
            route_flags=routing_summary['validation_route_flags'],
        )
        routed_validation_metrics = _compute_split_metrics(routed_validation_payload['rows'], config)
        router_enabled = bool(routing_summary['enabled']) and _is_better_candidate(
            routed_validation_metrics,
            final_validation_metrics,
            selection_metric,
        )
        output_predictions = routed_predictions if router_enabled else final_predictions
        output_regime_scores = routing_summary['regime_scores']
        output_route_flags = routing_summary['route_flags']
        final_source = f'regime_routed_{final_source}' if router_enabled else final_source

        return (
            _build_point_payload(
                rows,
                output_predictions,
                target_column,
                linear_predictions=linear_predictions_all,
                base_predictions=predictions,
                prediction_source=final_source,
                regime_scores=output_regime_scores,
                route_flags=output_route_flags,
            ),
            'lightgbm_regression_blend' if blend_enabled else 'lightgbm_regression',
            {
                'selection_metric': selection_metric,
                'candidate_runs': candidate_runs,
                'selected_params': selected_params,
                'selected_validation_metrics': selected_metrics,
                'best_iteration': _best_iteration_value(selected_booster),
                'ensemble_weight_linear': config.forecast.ensemble_linear_weight,
                'ensemble_enabled': blend_enabled,
                'ensemble_candidate_validation_metrics': blended_validation_metrics,
                'regime_router': {
                    **routing_summary,
                    'enabled': router_enabled,
                    'candidate_validation_metrics': routed_validation_metrics,
                },
            },
        )

    predictions = linear_predictions_all
    payload = _build_point_payload(
        rows,
        predictions,
        target_column,
        linear_predictions=linear_predictions_all,
        prediction_source='fallback_linear_regression',
    )
    return (
        payload,
        'fallback_linear_regression',
        {
            'selection_metric': selection_metric,
            'candidate_runs': [],
            'selected_params': {'backend': 'fallback_linear_regression'},
            'best_iteration': None,
            'ensemble_enabled': False,
        },
    )


def _train_quantile_model(
    rows: list[dict[str, str]],
    train_rows: list[dict[str, str]],
    validation_rows: list[dict[str, str]],
    feature_columns: tuple[str, ...],
    target_column: str,
    config: ProjectConfig,
    linear_predictions_all: list[float],
    linear_predictions_validation: list[float],
) -> tuple[dict[str, object], str, dict[str, object]]:
    lgb_modules = _load_lightgbm_modules()
    base_quantiles = config.forecast.quantiles
    scenario_quantiles = config.forecast.scenario_quantiles
    selection_metric = config.forecast.quantile_selection_metric

    if lgb_modules is not None:
        candidate_runs: list[dict[str, object]] = []
        selected_boosters: dict[float, object] | None = None
        selected_params: dict[str, float | int] | None = None
        selected_metrics: dict[str, float | None] | None = None
        selected_validation_raw_predictions: list[dict[float, float]] | None = None

        for params in _iter_lgbm_parameter_grid(config):
            boosters = {
                quantile: _fit_lightgbm_candidate(
                    train_rows=train_rows,
                    validation_rows=validation_rows,
                    feature_columns=feature_columns,
                    target_column=target_column,
                    objective='quantile',
                    alpha=quantile,
                    params=params,
                    config=config,
                    lgb_modules=lgb_modules,
                )
                for quantile in base_quantiles
            }
            validation_raw_predictions = _combine_raw_quantile_predictions(
                {
                    quantile: _predict_lightgbm(validation_rows, feature_columns, booster, lgb_modules)
                    for quantile, booster in boosters.items()
                },
                base_quantiles,
            )
            calibration = _fit_conformal_calibration(validation_rows, validation_raw_predictions, config)
            validation_predictions = _apply_conformal_calibration(validation_raw_predictions, calibration, scenario_quantiles)
            validation_payload = _build_quantile_payload(validation_rows, validation_predictions, target_column, scenario_quantiles)
            validation_metrics = _compute_split_metrics(validation_payload['rows'], config)
            candidate_runs.append(
                {
                    'params': params,
                    'validation_metrics': validation_metrics,
                    'calibration': calibration,
                    'best_iteration': {
                        f'q{_quantile_label(quantile)}': _best_iteration_value(booster)
                        for quantile, booster in boosters.items()
                    },
                }
            )
            if _is_better_candidate(validation_metrics, selected_metrics, selection_metric):
                selected_boosters = boosters
                selected_params = params
                selected_metrics = validation_metrics
                selected_validation_raw_predictions = validation_raw_predictions

        if selected_boosters is None or selected_params is None or selected_metrics is None or selected_validation_raw_predictions is None:
            raise ValueError('LightGBM quantile tuning produced no candidate result.')

        calibration = _fit_conformal_calibration(validation_rows, selected_validation_raw_predictions, config)
        validation_quantile_predictions = _apply_conformal_calibration(selected_validation_raw_predictions, calibration, scenario_quantiles)
        raw_predictions = _combine_raw_quantile_predictions(
            {
                quantile: _predict_lightgbm(rows, feature_columns, selected_boosters[quantile], lgb_modules)
                for quantile in base_quantiles
            },
            base_quantiles,
        )
        quantile_predictions = _apply_conformal_calibration(raw_predictions, calibration, scenario_quantiles)
        routed_predictions, routed_validation_predictions, routing_summary = _optimize_quantile_regime_router(
            rows=rows,
            validation_rows=validation_rows,
            base_predictions=quantile_predictions,
            validation_base_predictions=validation_quantile_predictions,
            linear_predictions_all=linear_predictions_all,
            linear_predictions_validation=linear_predictions_validation,
            target_column=target_column,
            scenario_quantiles=scenario_quantiles,
            config=config,
        )
        routed_validation_payload = _build_quantile_payload(
            validation_rows,
            routed_validation_predictions,
            target_column,
            scenario_quantiles,
            regime_scores=routing_summary['validation_regime_scores'],
            route_flags=routing_summary['validation_route_flags'],
        )
        routed_validation_metrics = _compute_split_metrics(routed_validation_payload['rows'], config)
        router_enabled = bool(routing_summary['enabled']) and _is_better_candidate(
            routed_validation_metrics,
            selected_metrics,
            selection_metric,
        )
        return (
            _build_quantile_payload(
                rows,
                routed_predictions if router_enabled else quantile_predictions,
                target_column,
                scenario_quantiles,
                regime_scores=routing_summary['regime_scores'],
                route_flags=routing_summary['route_flags'],
            ),
            'lightgbm_quantile',
            {
                'selection_metric': selection_metric,
                'candidate_runs': candidate_runs,
                'selected_params': selected_params,
                'selected_validation_metrics': selected_metrics,
                'best_iteration': {
                    f'q{_quantile_label(quantile)}': _best_iteration_value(selected_boosters[quantile])
                    for quantile in base_quantiles
                },
                'conformal_calibration': calibration,
                'regime_router': {
                    **routing_summary,
                    'enabled': router_enabled,
                    'candidate_validation_metrics': routed_validation_metrics,
                },
            },
        )

    linear_weights = _fit_linear_regression(train_rows, feature_columns, target_column)
    train_residuals = _compute_residuals(train_rows, feature_columns, linear_weights, target_column)
    raw_predictions = _predict_raw_quantiles(
        rows,
        feature_columns,
        linear_weights,
        train_residuals,
        base_quantiles,
    )
    validation_raw_predictions = raw_predictions[
        len(train_rows):len(train_rows) + len(validation_rows)
    ] if len(rows) >= len(train_rows) + len(validation_rows) else raw_predictions[:len(validation_rows)]
    calibration = _fit_conformal_calibration(validation_rows, validation_raw_predictions, config)
    quantile_predictions = _apply_conformal_calibration(raw_predictions, calibration, scenario_quantiles)
    return (
        _build_quantile_payload(rows, quantile_predictions, target_column, scenario_quantiles),
        'fallback_residual_quantile',
        {
            'selection_metric': selection_metric,
            'candidate_runs': [],
            'selected_params': {'backend': 'fallback_residual_quantile'},
            'best_iteration': None,
            'conformal_calibration': calibration,
        },
    )


def _fit_lightgbm_candidate(
    train_rows: list[dict[str, str]],
    validation_rows: list[dict[str, str]],
    feature_columns: tuple[str, ...],
    target_column: str,
    objective: str,
    alpha: float | None,
    params: dict[str, float | int],
    config: ProjectConfig,
    lgb_modules: tuple[object, object],
):
    lgb, np = lgb_modules
    train_x = np.asarray([[float(row[column]) for column in feature_columns] for row in train_rows], dtype=float)
    train_y = np.asarray([float(row[target_column]) for row in train_rows], dtype=float)
    valid_x = np.asarray([[float(row[column]) for column in feature_columns] for row in validation_rows], dtype=float)
    valid_y = np.asarray([float(row[target_column]) for row in validation_rows], dtype=float)
    fit_params: dict[str, object] = {
        'objective': objective,
        'feature_pre_filter': False,
        'verbosity': -1,
        'seed': 42,
        'num_threads': 1,
        **params,
    }
    if objective == 'regression':
        fit_params['metric'] = ['l1', 'l2']
    elif objective == 'binary':
        fit_params['metric'] = ['binary_logloss']
    elif objective == 'quantile':
        fit_params['metric'] = ['quantile']
        fit_params['alpha'] = alpha
    else:
        raise ValueError(f'Unsupported LightGBM objective: {objective}')

    train_dataset = lgb.Dataset(train_x, label=train_y, feature_name=list(feature_columns))
    valid_dataset = lgb.Dataset(valid_x, label=valid_y, feature_name=list(feature_columns), reference=train_dataset)
    callbacks = [lgb.early_stopping(config.forecast.lgbm_early_stopping_rounds, verbose=False)]
    return lgb.train(
        fit_params,
        train_dataset,
        num_boost_round=config.forecast.lgbm_num_boost_round,
        valid_sets=[valid_dataset],
        valid_names=['validation'],
        callbacks=callbacks,
    )


def _predict_lightgbm(
    rows: list[dict[str, str]],
    feature_columns: tuple[str, ...],
    booster,
    lgb_modules: tuple[object, object],
) -> list[float]:
    _, np = lgb_modules
    feature_matrix = np.asarray([[float(row[column]) for column in feature_columns] for row in rows], dtype=float)
    return [float(value) for value in booster.predict(feature_matrix, num_iteration=_best_iteration_value(booster))]  # type: ignore[arg-type]


def _load_lightgbm_modules() -> tuple[object, object] | None:
    try:
        import lightgbm as lgb
        import numpy as np
    except ImportError:
        return None
    return lgb, np


def _iter_lgbm_parameter_grid(config: ProjectConfig) -> list[dict[str, float | int]]:
    grid = config.forecast.lgbm_tuning_grid
    return [
        {
            'num_leaves': num_leaves,
            'min_data_in_leaf': min_data_in_leaf,
            'feature_fraction': feature_fraction,
            'lambda_l2': lambda_l2,
            'learning_rate': learning_rate,
        }
        for num_leaves, min_data_in_leaf, feature_fraction, lambda_l2, learning_rate in itertools.product(
            grid.num_leaves,
            grid.min_data_in_leaf,
            grid.feature_fraction,
            grid.lambda_l2,
            grid.learning_rate,
        )
    ]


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


def _predict_raw_quantiles(
    rows: list[dict[str, str]],
    feature_columns: tuple[str, ...],
    weights: list[float],
    residuals: list[float],
    quantiles: tuple[float, ...],
) -> list[dict[float, float]]:
    point_predictions = _predict_linear(rows, feature_columns, weights)
    residual_offsets = {quantile: _empirical_quantile(residuals, quantile) for quantile in quantiles}
    predictions: list[dict[float, float]] = []
    for point_prediction in point_predictions:
        predictions.append(
            {
                quantile: point_prediction + residual_offsets[quantile]
                for quantile in quantiles
            }
        )
    return predictions


def _combine_raw_quantile_predictions(
    per_quantile_predictions: dict[float, list[float]],
    quantiles: tuple[float, ...],
) -> list[dict[float, float]]:
    row_count = len(next(iter(per_quantile_predictions.values()))) if per_quantile_predictions else 0
    combined: list[dict[float, float]] = []
    for index in range(row_count):
        combined.append({quantile: per_quantile_predictions[quantile][index] for quantile in quantiles})
    return combined


def _fit_conformal_calibration(
    validation_rows: list[dict[str, str]],
    raw_predictions: list[dict[float, float]],
    config: ProjectConfig,
) -> dict[str, float]:
    if not validation_rows or not raw_predictions:
        return {'adjustment_80': 0.0, 'adjustment_90': 0.0}

    lower_quantile = min(config.forecast.quantiles)
    upper_quantile = max(config.forecast.quantiles)
    nonconformity_80: list[float] = []
    absolute_residuals: list[float] = []

    for row, prediction in zip(validation_rows, raw_predictions, strict=False):
        actual = float(row[config.dataset.target_column])
        lower = float(prediction[lower_quantile])
        upper = float(prediction[upper_quantile])
        median = float(prediction[0.5])
        nonconformity_80.append(max(lower - actual, actual - upper, 0.0))
        absolute_residuals.append(abs(actual - median))

    return {
        'adjustment_80': _conformal_quantile(nonconformity_80, 1.0 - config.forecast.conformal_interval_levels[0]),
        'adjustment_90': _conformal_quantile(absolute_residuals, 1.0 - config.forecast.conformal_interval_levels[1]),
    }


def _apply_conformal_calibration(
    raw_predictions: list[dict[float, float]],
    calibration: dict[str, float],
    scenario_quantiles: tuple[float, ...],
) -> list[dict[str, float]]:
    calibrated_rows: list[dict[str, float]] = []
    for raw_prediction in raw_predictions:
        q10 = float(raw_prediction[min(raw_prediction)])
        q50 = float(raw_prediction[0.5])
        q90 = float(raw_prediction[max(raw_prediction)])
        lower_80 = q10 - calibration.get('adjustment_80', 0.0)
        upper_80 = q90 + calibration.get('adjustment_80', 0.0)
        lower_90 = min(lower_80, q50 - calibration.get('adjustment_90', 0.0))
        upper_90 = max(upper_80, q50 + calibration.get('adjustment_90', 0.0))
        interpolated = {
            0.1: lower_80,
            0.3: q50 - 0.5 * (q50 - lower_80),
            0.5: q50,
            0.7: q50 + 0.5 * (upper_80 - q50),
            0.9: upper_80,
        }
        monotone_payload = _enforce_quantile_monotonicity(interpolated, scenario_quantiles)
        monotone_payload['interval_lower_80'] = monotone_payload['prediction_q10']
        monotone_payload['interval_upper_80'] = monotone_payload['prediction_q90']
        monotone_payload['interval_lower_90'] = lower_90
        monotone_payload['interval_upper_90'] = upper_90
        monotone_payload['prediction'] = monotone_payload['prediction_q50']
        calibrated_rows.append(monotone_payload)
    return calibrated_rows


def _blend_predictions(
    primary_predictions: list[float],
    secondary_predictions: list[float],
    linear_weight: float,
) -> list[float]:
    return [
        (1.0 - linear_weight) * primary + linear_weight * secondary
        for primary, secondary in zip(primary_predictions, secondary_predictions, strict=False)
    ]


def _optimize_point_regime_router(
    rows: list[dict[str, str]],
    validation_rows: list[dict[str, str]],
    base_predictions: list[float],
    validation_base_predictions: list[float],
    linear_predictions_all: list[float],
    linear_predictions_validation: list[float],
    target_column: str,
    config: ProjectConfig,
) -> tuple[list[float], list[float], dict[str, object]]:
    return _optimize_regime_router(
        rows=rows,
        validation_rows=validation_rows,
        base_predictions=base_predictions,
        validation_base_predictions=validation_base_predictions,
        fallback_predictions=linear_predictions_all,
        validation_fallback_predictions=linear_predictions_validation,
        target_column=target_column,
        config=config,
    )


def _optimize_quantile_regime_router(
    rows: list[dict[str, str]],
    validation_rows: list[dict[str, str]],
    base_predictions: list[dict[str, float]],
    validation_base_predictions: list[dict[str, float]],
    linear_predictions_all: list[float],
    linear_predictions_validation: list[float],
    target_column: str,
    scenario_quantiles: tuple[float, ...],
    config: ProjectConfig,
) -> tuple[list[dict[str, float]], list[dict[str, float]], dict[str, object]]:
    validation_regime_scores = [_regime_score(row) for row in validation_rows]
    if not validation_regime_scores:
        return base_predictions, validation_base_predictions, _empty_router_summary()

    threshold_candidates = _router_threshold_candidates(validation_regime_scores)
    best_summary = _empty_router_summary()
    best_predictions = base_predictions
    best_validation_predictions = validation_base_predictions
    best_score = -math.inf
    for threshold in threshold_candidates:
        for linear_weight in (0.5, 0.75, 1.0):
            for interval_scale in (1.0, 1.15, 1.3):
                validation_route_flags = _route_flags(validation_rows, validation_regime_scores, threshold)
                candidate_validation_predictions = _apply_quantile_route(
                    validation_base_predictions,
                    linear_predictions_validation,
                    validation_route_flags,
                    linear_weight,
                    interval_scale,
                    scenario_quantiles,
                )
                candidate_validation_payload = _build_quantile_payload(
                    validation_rows,
                    candidate_validation_predictions,
                    target_column,
                    scenario_quantiles,
                )
                validation_metrics = _compute_split_metrics(candidate_validation_payload['rows'], config)
                candidate_score = _metric_for_candidate_selection(validation_metrics, config.forecast.quantile_selection_metric)
                if candidate_score > best_score:
                    all_regime_scores = [_regime_score(row) for row in rows]
                    route_flags = _route_flags(rows, all_regime_scores, threshold)
                    best_predictions = _apply_quantile_route(
                        base_predictions,
                        linear_predictions_all,
                        route_flags,
                        linear_weight,
                        interval_scale,
                        scenario_quantiles,
                    )
                    best_validation_predictions = candidate_validation_predictions
                    best_score = candidate_score
                    best_summary = {
                        'enabled': any(validation_route_flags),
                        'threshold': threshold,
                        'linear_weight': linear_weight,
                        'interval_scale': interval_scale,
                        'regime_scores': all_regime_scores,
                        'route_flags': route_flags,
                        'validation_regime_scores': validation_regime_scores,
                        'validation_route_flags': validation_route_flags,
                    }
    return best_predictions, best_validation_predictions, best_summary


def _optimize_regime_router(
    rows: list[dict[str, str]],
    validation_rows: list[dict[str, str]],
    base_predictions: list[float],
    validation_base_predictions: list[float],
    fallback_predictions: list[float],
    validation_fallback_predictions: list[float],
    target_column: str,
    config: ProjectConfig,
) -> tuple[list[float], list[float], dict[str, object]]:
    validation_regime_scores = [_regime_score(row) for row in validation_rows]
    if not validation_regime_scores:
        return base_predictions, validation_base_predictions, _empty_router_summary()

    threshold_candidates = _router_threshold_candidates(validation_regime_scores)
    best_summary = _empty_router_summary()
    best_predictions = base_predictions
    best_validation_predictions = validation_base_predictions
    best_score = -math.inf
    for threshold in threshold_candidates:
        for linear_weight in (0.5, 0.75, 1.0):
            validation_route_flags = _route_flags(validation_rows, validation_regime_scores, threshold)
            candidate_validation_predictions = _apply_point_route(
                validation_base_predictions,
                validation_fallback_predictions,
                validation_route_flags,
                linear_weight,
            )
            candidate_validation_payload = _build_point_payload(validation_rows, candidate_validation_predictions, target_column)
            validation_metrics = _compute_split_metrics(candidate_validation_payload['rows'], config)
            candidate_score = _metric_for_candidate_selection(validation_metrics, config.forecast.point_selection_metric)
            if candidate_score > best_score:
                all_regime_scores = [_regime_score(row) for row in rows]
                route_flags = _route_flags(rows, all_regime_scores, threshold)
                best_predictions = _apply_point_route(
                    base_predictions,
                    fallback_predictions,
                    route_flags,
                    linear_weight,
                )
                best_validation_predictions = candidate_validation_predictions
                best_score = candidate_score
                best_summary = {
                    'enabled': any(validation_route_flags),
                    'threshold': threshold,
                    'linear_weight': linear_weight,
                    'regime_scores': all_regime_scores,
                    'route_flags': route_flags,
                    'validation_regime_scores': validation_regime_scores,
                    'validation_route_flags': validation_route_flags,
                }
    return best_predictions, best_validation_predictions, best_summary


def _apply_point_route(
    base_predictions: list[float],
    fallback_predictions: list[float],
    route_flags: list[bool],
    linear_weight: float,
) -> list[float]:
    routed: list[float] = []
    for base, fallback, route_flag in zip(base_predictions, fallback_predictions, route_flags, strict=False):
        if route_flag:
            routed.append((1.0 - linear_weight) * base + linear_weight * fallback)
        else:
            routed.append(base)
    return routed


def _apply_quantile_route(
    base_predictions: list[dict[str, float]],
    linear_predictions: list[float],
    route_flags: list[bool],
    linear_weight: float,
    interval_scale: float,
    scenario_quantiles: tuple[float, ...],
) -> list[dict[str, float]]:
    routed_rows: list[dict[str, float]] = []
    ordered_quantiles = sorted(scenario_quantiles)
    for prediction_row, linear_prediction, route_flag in zip(base_predictions, linear_predictions, route_flags, strict=False):
        if not route_flag:
            routed_rows.append(dict(prediction_row))
            continue
        base_median = prediction_row['prediction_q50']
        routed_median = (1.0 - linear_weight) * base_median + linear_weight * linear_prediction
        quantile_values: dict[float, float] = {}
        for quantile in ordered_quantiles:
            column_name = f'prediction_q{_quantile_label(quantile)}'
            deviation = prediction_row[column_name] - base_median
            quantile_values[quantile] = routed_median + deviation * interval_scale
        monotone_payload = _enforce_quantile_monotonicity(quantile_values, scenario_quantiles)
        monotone_payload['prediction'] = monotone_payload['prediction_q50']
        monotone_payload['interval_lower_80'] = monotone_payload['prediction_q10']
        monotone_payload['interval_upper_80'] = monotone_payload['prediction_q90']
        monotone_payload['interval_lower_90'] = monotone_payload['prediction_q10'] - 0.25 * (monotone_payload['prediction_q50'] - monotone_payload['prediction_q10'])
        monotone_payload['interval_upper_90'] = monotone_payload['prediction_q90'] + 0.25 * (monotone_payload['prediction_q90'] - monotone_payload['prediction_q50'])
        routed_rows.append(monotone_payload)
    return routed_rows


def _route_flags(
    rows: list[dict[str, str]],
    regime_scores: list[float],
    threshold: float,
) -> list[bool]:
    flags: list[bool] = []
    for row, regime_score in zip(rows, regime_scores, strict=False):
        spike_signal = max(
            float(row.get('side_positive_spike_score', '0') or '0'),
            float(row.get('side_negative_spike_score', '0') or '0'),
        )
        flags.append(regime_score >= threshold or spike_signal >= 0.5)
    return flags


def _router_threshold_candidates(validation_regime_scores: list[float]) -> list[float]:
    return sorted({
        _empirical_quantile(validation_regime_scores, quantile)
        for quantile in (0.75, 0.85, 0.9)
    })


def _regime_score(row: dict[str, str]) -> float:
    vol_7d = float(row.get('target_realized_volatility_7d', '0') or '0')
    vol_30d = float(row.get('target_realized_volatility_30d', '0') or '0')
    negative_share = float(row.get('target_negative_price_share_7d', '0') or '0')
    spike_count = float(row.get('target_spike_count_7d', '0') or '0')
    positive_spike_score = float(row.get('side_positive_spike_score', '0') or '0')
    negative_spike_score = float(row.get('side_negative_spike_score', '0') or '0')

    vol_ratio_score = min(vol_7d / max(vol_30d, 1e-6), 2.0) / 2.0
    negative_share_score = min(negative_share / 0.1, 1.0)
    spike_count_score = min(spike_count / 10.0, 1.0)
    spike_signal = max(positive_spike_score, negative_spike_score)
    return (
        0.35 * vol_ratio_score
        + 0.20 * negative_share_score
        + 0.20 * spike_count_score
        + 0.25 * spike_signal
    )


def _empty_router_summary() -> dict[str, object]:
    return {
        'enabled': False,
        'threshold': None,
        'linear_weight': None,
        'interval_scale': None,
        'regime_scores': [],
        'route_flags': [],
        'validation_regime_scores': [],
        'validation_route_flags': [],
    }


def _build_point_payload(
    rows: list[dict[str, str]],
    predictions: list[float],
    target_column: str,
    linear_predictions: list[float] | None = None,
    base_predictions: list[float] | None = None,
    prediction_source: str = 'model',
    regime_scores: list[float] | None = None,
    route_flags: list[bool] | None = None,
) -> dict[str, object]:
    fieldnames = [
        'utc_timestamp',
        'cet_cest_timestamp',
        SPLIT_COLUMN,
        'actual',
        'prediction',
        'absolute_error',
        *SIDE_MODEL_OUTPUT_COLUMNS,
        'prediction_source',
    ]
    if linear_predictions is not None:
        fieldnames.append('prediction_linear_baseline')
    if base_predictions is not None:
        fieldnames.append('prediction_base_model')
    if regime_scores is not None:
        fieldnames.append('regime_score')
    if route_flags is not None:
        fieldnames.append('regime_route_flag')

    payload_rows: list[dict[str, str]] = []
    for index, (row, prediction) in enumerate(zip(rows, predictions, strict=False)):
        actual = float(row[target_column])
        payload = {
            'utc_timestamp': row['utc_timestamp'],
            'cet_cest_timestamp': row['cet_cest_timestamp'],
            SPLIT_COLUMN: row[SPLIT_COLUMN],
            'actual': _format_number(actual),
            'prediction': _format_number(prediction),
            'absolute_error': _format_number(abs(actual - prediction)),
            'prediction_source': prediction_source,
        }
        for column in SIDE_MODEL_OUTPUT_COLUMNS:
            payload[column] = row.get(column, '')
        if linear_predictions is not None:
            payload['prediction_linear_baseline'] = _format_number(linear_predictions[index])
        if base_predictions is not None:
            payload['prediction_base_model'] = _format_number(base_predictions[index])
        if regime_scores is not None:
            payload['regime_score'] = _format_number(regime_scores[index])
        if route_flags is not None:
            payload['regime_route_flag'] = '1' if route_flags[index] else '0'
        payload_rows.append(payload)
    return {'fieldnames': fieldnames, 'rows': payload_rows}


def _build_quantile_payload(
    rows: list[dict[str, str]],
    predictions: list[dict[str, float]],
    target_column: str,
    scenario_quantiles: tuple[float, ...],
    regime_scores: list[float] | None = None,
    route_flags: list[bool] | None = None,
) -> dict[str, object]:
    quantile_columns = [f'prediction_q{_quantile_label(quantile)}' for quantile in scenario_quantiles]
    fieldnames = [
        'utc_timestamp',
        'cet_cest_timestamp',
        SPLIT_COLUMN,
        'actual',
        'prediction',
        *quantile_columns,
        'interval_lower_80',
        'interval_upper_80',
        'interval_lower_90',
        'interval_upper_90',
        *SIDE_MODEL_OUTPUT_COLUMNS,
    ]
    if regime_scores is not None:
        fieldnames.append('regime_score')
    if route_flags is not None:
        fieldnames.append('regime_route_flag')
    payload_rows: list[dict[str, str]] = []
    for row, prediction_row in zip(rows, predictions, strict=False):
        actual = float(row[target_column])
        payload = {
            'utc_timestamp': row['utc_timestamp'],
            'cet_cest_timestamp': row['cet_cest_timestamp'],
            SPLIT_COLUMN: row[SPLIT_COLUMN],
            'actual': _format_number(actual),
            'prediction': _format_number(prediction_row['prediction']),
            'interval_lower_80': _format_number(prediction_row['interval_lower_80']),
            'interval_upper_80': _format_number(prediction_row['interval_upper_80']),
            'interval_lower_90': _format_number(prediction_row['interval_lower_90']),
            'interval_upper_90': _format_number(prediction_row['interval_upper_90']),
        }
        for column in quantile_columns:
            payload[column] = _format_number(prediction_row[column])
        for column in SIDE_MODEL_OUTPUT_COLUMNS:
            payload[column] = row.get(column, '')
        if regime_scores is not None:
            payload['regime_score'] = _format_number(regime_scores[len(payload_rows)])
        if route_flags is not None:
            payload['regime_route_flag'] = '1' if route_flags[len(payload_rows)] else '0'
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
    config: ProjectConfig,
    side_model_summary: dict[str, object],
) -> dict[str, object]:
    metrics = {
        split_name: _compute_split_metrics(split_rows, config, side_model_summary)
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


def _compute_split_metrics(
    rows: list[dict[str, str]],
    config: ProjectConfig,
    side_model_summary: dict[str, object] | None = None,
) -> dict[str, float | None]:
    if not rows:
        return _empty_metrics()

    actual_values = [float(row['actual']) for row in rows]
    prediction_values = [float(row['prediction']) for row in rows]
    errors = [prediction - actual for actual, prediction in zip(actual_values, prediction_values, strict=False)]
    absolute_errors = [abs(error) for error in errors]
    mae = sum(absolute_errors) / len(absolute_errors)
    rmse = math.sqrt(sum(error * error for error in errors) / len(errors))
    smape = sum(_safe_smape(actual, prediction) for actual, prediction in zip(actual_values, prediction_values, strict=False)) / len(rows)

    quantile_columns = _available_quantile_columns(rows, config.forecast.scenario_quantiles)
    quantile_metrics = _compute_quantile_metrics(rows, actual_values, quantile_columns)
    daily_metrics = _compute_daily_trading_metrics(rows)
    spike_metrics = _compute_spike_metrics(rows, config)
    low_price_metrics = _compute_low_price_metrics(rows, config, side_model_summary or {})
    cycle_signal_metrics = _compute_cycle_signal_metrics(rows, config, side_model_summary or {})
    profit_metrics = _compute_profit_proxy_metrics(rows, config)

    return {
        'row_count': float(len(rows)),
        'mae': mae,
        'rmse': rmse,
        'smape': smape,
        'pinball_loss': quantile_metrics['pinball_loss'],
        'weighted_quantile_loss': quantile_metrics['weighted_quantile_loss'],
        'prediction_interval_coverage': quantile_metrics['coverage_80'],
        'coverage_80': quantile_metrics['coverage_80'],
        'coverage_90': quantile_metrics['coverage_90'],
        'interval_width_mean': quantile_metrics['interval_width_mean'],
        'daily_top1_hit_rate': daily_metrics['daily_top1_hit_rate'],
        'daily_bottom1_hit_rate': daily_metrics['daily_bottom1_hit_rate'],
        'daily_top3_hit_rate': daily_metrics['daily_top3_hit_rate'],
        'daily_bottom3_hit_rate': daily_metrics['daily_bottom3_hit_rate'],
        'daily_spread_mae': daily_metrics['daily_spread_mae'],
        'daily_spread_sign_accuracy': daily_metrics['daily_spread_sign_accuracy'],
        'daily_spread_capture_ratio': daily_metrics['daily_spread_capture_ratio'],
        'daily_rank_corr_mean': daily_metrics['daily_rank_corr_mean'],
        'positive_spike_precision': spike_metrics['positive_spike_precision'],
        'positive_spike_recall': spike_metrics['positive_spike_recall'],
        'negative_spike_precision': spike_metrics['negative_spike_precision'],
        'negative_spike_recall': spike_metrics['negative_spike_recall'],
        'negative_price_precision': low_price_metrics['negative_price_precision'],
        'negative_price_recall': low_price_metrics['negative_price_recall'],
        'negative_price_f1': low_price_metrics['negative_price_f1'],
        'low_price_precision': low_price_metrics['low_price_precision'],
        'low_price_recall': low_price_metrics['low_price_recall'],
        'low_price_f1': low_price_metrics['low_price_f1'],
        'negative_price_hour_share': low_price_metrics['negative_price_hour_share'],
        'low_price_hour_share': low_price_metrics['low_price_hour_share'],
        'profitable_cycle_precision': cycle_signal_metrics['profitable_cycle_precision'],
        'profitable_cycle_recall': cycle_signal_metrics['profitable_cycle_recall'],
        'profitable_cycle_f1': cycle_signal_metrics['profitable_cycle_f1'],
        'profitable_cycle_pr_auc': cycle_signal_metrics['profitable_cycle_pr_auc'],
        'profitable_cycle_brier_score': cycle_signal_metrics['profitable_cycle_brier_score'],
        'profitable_sell_precision': cycle_signal_metrics['profitable_sell_precision'],
        'profitable_sell_recall': cycle_signal_metrics['profitable_sell_recall'],
        'profitable_sell_f1': cycle_signal_metrics['profitable_sell_f1'],
        'profitable_sell_pr_auc': cycle_signal_metrics['profitable_sell_pr_auc'],
        'profitable_sell_brier_score': cycle_signal_metrics['profitable_sell_brier_score'],
        'net_profit_after_degradation': profit_metrics['net_profit_after_degradation'],
        'profit_proxy_max_drawdown': profit_metrics['profit_proxy_max_drawdown'],
        'profit_per_traded_mwh': profit_metrics['profit_per_traded_mwh'],
    }


def _empty_metrics() -> dict[str, float | None]:
    return {
        'row_count': 0,
        'mae': None,
        'rmse': None,
        'smape': None,
        'pinball_loss': None,
        'weighted_quantile_loss': None,
        'prediction_interval_coverage': None,
        'coverage_80': None,
        'coverage_90': None,
        'interval_width_mean': None,
        'daily_top1_hit_rate': None,
        'daily_bottom1_hit_rate': None,
        'daily_top3_hit_rate': None,
        'daily_bottom3_hit_rate': None,
        'daily_spread_mae': None,
        'daily_spread_sign_accuracy': None,
        'daily_spread_capture_ratio': None,
        'daily_rank_corr_mean': None,
        'positive_spike_precision': None,
        'positive_spike_recall': None,
        'negative_spike_precision': None,
        'negative_spike_recall': None,
        'negative_price_precision': None,
        'negative_price_recall': None,
        'negative_price_f1': None,
        'low_price_precision': None,
        'low_price_recall': None,
        'low_price_f1': None,
        'negative_price_hour_share': None,
        'low_price_hour_share': None,
        'profitable_cycle_precision': None,
        'profitable_cycle_recall': None,
        'profitable_cycle_f1': None,
        'profitable_cycle_pr_auc': None,
        'profitable_cycle_brier_score': None,
        'profitable_sell_precision': None,
        'profitable_sell_recall': None,
        'profitable_sell_f1': None,
        'profitable_sell_pr_auc': None,
        'profitable_sell_brier_score': None,
        'net_profit_after_degradation': None,
        'profit_proxy_max_drawdown': None,
        'profit_per_traded_mwh': None,
    }


def _available_quantile_columns(
    rows: list[dict[str, str]],
    scenario_quantiles: tuple[float, ...],
) -> tuple[float, ...]:
    if not rows:
        return ()
    available = []
    sample_row = rows[0]
    for quantile in scenario_quantiles:
        if f'prediction_q{_quantile_label(quantile)}' in sample_row:
            available.append(quantile)
    return tuple(available)


def _compute_quantile_metrics(
    rows: list[dict[str, str]],
    actual_values: list[float],
    quantiles: tuple[float, ...],
) -> dict[str, float | None]:
    if not quantiles:
        return {
            'pinball_loss': None,
            'weighted_quantile_loss': None,
            'coverage_80': None,
            'coverage_90': None,
            'interval_width_mean': None,
        }

    pinball_losses: list[float] = []
    for quantile in quantiles:
        column_name = f'prediction_q{_quantile_label(quantile)}'
        predicted_quantiles = [float(row[column_name]) for row in rows]
        pinball_losses.append(
            sum(_pinball_loss(actual, predicted, quantile) for actual, predicted in zip(actual_values, predicted_quantiles, strict=False))
            / len(rows)
        )

    mean_abs_actual = sum(abs(value) for value in actual_values) / len(actual_values)
    weighted_quantile_loss = (
        2.0 * sum(pinball_losses) / (len(pinball_losses) * mean_abs_actual)
        if mean_abs_actual > 0
        else None
    )
    coverage_80 = _interval_coverage(rows, actual_values, 'interval_lower_80', 'interval_upper_80')
    coverage_90 = _interval_coverage(rows, actual_values, 'interval_lower_90', 'interval_upper_90')
    interval_width_mean = sum(
        float(row['interval_upper_80']) - float(row['interval_lower_80'])
        for row in rows
    ) / len(rows)
    return {
        'pinball_loss': sum(pinball_losses) / len(pinball_losses),
        'weighted_quantile_loss': weighted_quantile_loss,
        'coverage_80': coverage_80,
        'coverage_90': coverage_90,
        'interval_width_mean': interval_width_mean,
    }


def _interval_coverage(
    rows: list[dict[str, str]],
    actual_values: list[float],
    lower_column: str,
    upper_column: str,
) -> float | None:
    if not rows or lower_column not in rows[0] or upper_column not in rows[0]:
        return None
    covered = 0
    for row, actual in zip(rows, actual_values, strict=False):
        lower_value = float(row[lower_column])
        upper_value = float(row[upper_column])
        if lower_value <= actual <= upper_value:
            covered += 1
    return covered / len(rows)


def _compute_daily_trading_metrics(rows: list[dict[str, str]]) -> dict[str, float | None]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row['cet_cest_timestamp'][:10], []).append(row)

    top1_hit_rates: list[float] = []
    bottom1_hit_rates: list[float] = []
    top3_hit_rates: list[float] = []
    bottom3_hit_rates: list[float] = []
    spread_errors: list[float] = []
    spread_sign_accuracy: list[float] = []
    spread_capture_ratio: list[float] = []
    rank_correlations: list[float] = []

    for day_rows in grouped.values():
        ordered_rows = sorted(day_rows, key=lambda row: row['cet_cest_timestamp'])
        if len(ordered_rows) != 24:
            continue
        actual_values = [float(row['actual']) for row in ordered_rows]
        prediction_values = [float(row['prediction']) for row in ordered_rows]
        actual_spread = max(actual_values) - min(actual_values)
        prediction_spread = max(prediction_values) - min(prediction_values)
        actual_min_index = min(range(len(actual_values)), key=lambda index: (actual_values[index], index))
        actual_max_index = max(range(len(actual_values)), key=lambda index: (actual_values[index], -index))
        predicted_min_index = min(range(len(prediction_values)), key=lambda index: (prediction_values[index], index))
        predicted_max_index = max(range(len(prediction_values)), key=lambda index: (prediction_values[index], -index))

        top1_hit_rates.append(1.0 if actual_max_index == predicted_max_index else 0.0)
        bottom1_hit_rates.append(1.0 if actual_min_index == predicted_min_index else 0.0)
        top3_hit_rates.append(_hit_rate(actual_values, prediction_values, top=True, k=3))
        bottom3_hit_rates.append(_hit_rate(actual_values, prediction_values, top=False, k=3))
        spread_errors.append(abs(prediction_spread - actual_spread))
        spread_sign_accuracy.append(
            1.0 if _spread_order_sign(actual_min_index, actual_max_index) == _spread_order_sign(predicted_min_index, predicted_max_index) else 0.0
        )
        if actual_spread > 0:
            spread_capture_ratio.append(max(min(prediction_spread, actual_spread), 0.0) / actual_spread)
        rank_correlations.append(_spearman_rank_correlation(actual_values, prediction_values))

    if not top3_hit_rates:
        return {
            'daily_top1_hit_rate': None,
            'daily_bottom1_hit_rate': None,
            'daily_top3_hit_rate': None,
            'daily_bottom3_hit_rate': None,
            'daily_spread_mae': None,
            'daily_spread_sign_accuracy': None,
            'daily_spread_capture_ratio': None,
            'daily_rank_corr_mean': None,
        }
    return {
        'daily_top1_hit_rate': sum(top1_hit_rates) / len(top1_hit_rates),
        'daily_bottom1_hit_rate': sum(bottom1_hit_rates) / len(bottom1_hit_rates),
        'daily_top3_hit_rate': sum(top3_hit_rates) / len(top3_hit_rates),
        'daily_bottom3_hit_rate': sum(bottom3_hit_rates) / len(bottom3_hit_rates),
        'daily_spread_mae': sum(spread_errors) / len(spread_errors),
        'daily_spread_sign_accuracy': sum(spread_sign_accuracy) / len(spread_sign_accuracy),
        'daily_spread_capture_ratio': sum(spread_capture_ratio) / len(spread_capture_ratio) if spread_capture_ratio else None,
        'daily_rank_corr_mean': sum(rank_correlations) / len(rank_correlations),
    }


def _compute_spike_metrics(rows: list[dict[str, str]], config: ProjectConfig) -> dict[str, float | None]:
    actual_positive, actual_negative = _build_spike_labels(
        rows=rows,
        target_column='actual',
        lookback_hours=config.forecast.spike_window_hours,
        tail_probability=config.forecast.spike_tail_probability,
    )
    predicted_positive = [1.0 if float(row.get('side_positive_spike_score', '0') or '0') >= 0.5 else 0.0 for row in rows]
    predicted_negative = [1.0 if float(row.get('side_negative_spike_score', '0') or '0') >= 0.5 else 0.0 for row in rows]
    pos_precision, pos_recall = _precision_recall(actual_positive, predicted_positive)
    neg_precision, neg_recall = _precision_recall(actual_negative, predicted_negative)
    return {
        'positive_spike_precision': pos_precision,
        'positive_spike_recall': pos_recall,
        'negative_spike_precision': neg_precision,
        'negative_spike_recall': neg_recall,
    }


def _compute_low_price_metrics(
    rows: list[dict[str, str]],
    config: ProjectConfig,
    side_model_summary: dict[str, object],
) -> dict[str, float | None]:
    negative_threshold = _side_model_decision_threshold(side_model_summary, 'side_negative_price_score')
    low_threshold = _side_model_decision_threshold(side_model_summary, 'side_low_price_score')
    actual_negative = [
        1.0 if float(row['actual']) < config.forecast.negative_price_threshold_eur_per_mwh else 0.0
        for row in rows
    ]
    actual_low = [
        1.0 if float(row['actual']) <= config.forecast.low_price_threshold_eur_per_mwh else 0.0
        for row in rows
    ]
    predicted_negative = [
        1.0 if float(row.get('side_negative_price_score', '0') or '0') >= negative_threshold else 0.0
        for row in rows
    ]
    predicted_low = [
        1.0 if float(row.get('side_low_price_score', '0') or '0') >= low_threshold else 0.0
        for row in rows
    ]

    negative_precision, negative_recall, negative_f1 = _precision_recall_f1(actual_negative, predicted_negative)
    low_precision, low_recall, low_f1 = _precision_recall_f1(actual_low, predicted_low)
    return {
        'negative_price_precision': negative_precision,
        'negative_price_recall': negative_recall,
        'negative_price_f1': negative_f1,
        'low_price_precision': low_precision,
        'low_price_recall': low_recall,
        'low_price_f1': low_f1,
        'negative_price_hour_share': sum(actual_negative) / len(actual_negative) if actual_negative else None,
        'low_price_hour_share': sum(actual_low) / len(actual_low) if actual_low else None,
    }


def _compute_cycle_signal_metrics(
    rows: list[dict[str, str]],
    config: ProjectConfig,
    side_model_summary: dict[str, object],
) -> dict[str, float | None]:
    cycle_threshold = _side_model_decision_threshold(side_model_summary, 'side_profitable_cycle_score')
    sell_threshold = _side_model_decision_threshold(side_model_summary, 'side_profitable_sell_score')
    actual_cycle, actual_sell = _build_profitable_cycle_labels(rows, 'actual', config)
    cycle_scores = [float(row.get('side_profitable_cycle_score', '0') or '0') for row in rows]
    sell_scores = [float(row.get('side_profitable_sell_score', '0') or '0') for row in rows]
    predicted_cycle = [
        1.0 if score >= cycle_threshold else 0.0
        for score in cycle_scores
    ]
    predicted_sell = [
        1.0 if score >= sell_threshold else 0.0
        for score in sell_scores
    ]
    cycle_precision, cycle_recall, cycle_f1 = _precision_recall_f1(actual_cycle, predicted_cycle)
    sell_precision, sell_recall, sell_f1 = _precision_recall_f1(actual_sell, predicted_sell)
    return {
        'profitable_cycle_precision': cycle_precision,
        'profitable_cycle_recall': cycle_recall,
        'profitable_cycle_f1': cycle_f1,
        'profitable_cycle_pr_auc': _average_precision_score(actual_cycle, cycle_scores),
        'profitable_cycle_brier_score': _brier_score(actual_cycle, cycle_scores),
        'profitable_sell_precision': sell_precision,
        'profitable_sell_recall': sell_recall,
        'profitable_sell_f1': sell_f1,
        'profitable_sell_pr_auc': _average_precision_score(actual_sell, sell_scores),
        'profitable_sell_brier_score': _brier_score(actual_sell, sell_scores),
    }


def _compute_profit_proxy_metrics(rows: list[dict[str, str]], config: ProjectConfig) -> dict[str, float | None]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row['cet_cest_timestamp'][:10], []).append(row)

    daily_profits: list[float] = []
    throughput_total = 0.0
    for day_rows in grouped.values():
        ordered_rows = sorted(day_rows, key=lambda row: row['cet_cest_timestamp'])
        if len(ordered_rows) != 24:
            continue
        day_profit, throughput = _single_cycle_profit_proxy(ordered_rows, config)
        daily_profits.append(day_profit)
        throughput_total += throughput

    if not daily_profits:
        return {
            'net_profit_after_degradation': None,
            'profit_proxy_max_drawdown': None,
            'profit_per_traded_mwh': None,
        }
    total_profit = sum(daily_profits)
    return {
        'net_profit_after_degradation': total_profit,
        'profit_proxy_max_drawdown': _compute_max_drawdown(daily_profits),
        'profit_per_traded_mwh': total_profit / throughput_total if throughput_total > 0 else None,
    }


def _single_cycle_profit_proxy(
    rows: list[dict[str, str]],
    config: ProjectConfig,
) -> tuple[float, float]:
    degradation_spec = resolve_degradation_spec(config.backtest, config.battery)
    charge_efficiency = config.battery.charge_efficiency
    discharge_efficiency = config.battery.discharge_efficiency
    if 'prediction_q30' in rows[0] and 'prediction_q70' in rows[0]:
        buy_values = [float(row['prediction_q30']) for row in rows]
        sell_values = [float(row['prediction_q70']) for row in rows]
    else:
        buy_values = [float(row['prediction']) for row in rows]
        sell_values = [float(row['prediction']) for row in rows]

    best_buy_index = 0
    best_buy_value = buy_values[0]
    best_pair: tuple[int, int] | None = None
    best_score = -math.inf
    for sell_index in range(1, len(rows)):
        score = effective_cycle_margin(
            best_buy_value,
            sell_values[sell_index],
            config.battery,
            degradation_spec.resolved_cost_eur_per_mwh,
            degradation_spec.accounting_mode,
        )
        if score > best_score:
            best_score = score
            best_pair = (best_buy_index, sell_index)
        if buy_values[sell_index] < best_buy_value:
            best_buy_value = buy_values[sell_index]
            best_buy_index = sell_index

    if best_pair is None or best_score <= 0:
        return 0.0, 0.0

    buy_index, sell_index = best_pair
    charge = config.battery.power_capacity_mw
    discharge = charge * charge_efficiency * discharge_efficiency
    actual_buy = float(rows[buy_index]['actual'])
    actual_sell = float(rows[sell_index]['actual'])
    degradation_cost = degradation_penalty(
        charge,
        discharge,
        degradation_spec.resolved_cost_eur_per_mwh,
        degradation_spec.accounting_mode,
    )
    gross_profit = discharge * actual_sell - charge * actual_buy
    return gross_profit - degradation_cost, charge + discharge


def _build_spike_labels(
    rows: list[dict[str, str]],
    target_column: str,
    lookback_hours: int,
    tail_probability: float,
) -> tuple[list[float], list[float]]:
    history: list[float] = []
    positive_labels: list[float] = []
    negative_labels: list[float] = []
    for row in rows:
        actual = float(row[target_column])
        if len(history) < lookback_hours:
            positive_labels.append(0.0)
            negative_labels.append(0.0)
        else:
            recent_history = history[-lookback_hours:]
            positive_threshold = _empirical_quantile(recent_history, 1.0 - tail_probability)
            negative_threshold = _empirical_quantile(recent_history, tail_probability)
            positive_labels.append(1.0 if actual > positive_threshold else 0.0)
            negative_labels.append(1.0 if actual < negative_threshold else 0.0)
        history.append(actual)
    return positive_labels, negative_labels


def _hit_rate(actual_values: list[float], prediction_values: list[float], top: bool, k: int) -> float:
    actual_indices = _top_k_indices(actual_values, k, reverse=top)
    prediction_indices = _top_k_indices(prediction_values, k, reverse=top)
    return len(actual_indices & prediction_indices) / k


def _top_k_indices(values: list[float], k: int, reverse: bool) -> set[int]:
    ordered = sorted(range(len(values)), key=lambda index: (values[index], index), reverse=reverse)
    return set(ordered[:k])


def _spread_order_sign(min_index: int, max_index: int) -> int:
    if max_index > min_index:
        return 1
    if max_index < min_index:
        return -1
    return 0


def _spearman_rank_correlation(actual_values: list[float], prediction_values: list[float]) -> float:
    actual_ranks = _rank_values(actual_values)
    prediction_ranks = _rank_values(prediction_values)
    actual_mean = sum(actual_ranks) / len(actual_ranks)
    prediction_mean = sum(prediction_ranks) / len(prediction_ranks)
    numerator = sum(
        (actual_rank - actual_mean) * (prediction_rank - prediction_mean)
        for actual_rank, prediction_rank in zip(actual_ranks, prediction_ranks, strict=False)
    )
    actual_denom = math.sqrt(sum((value - actual_mean) ** 2 for value in actual_ranks))
    prediction_denom = math.sqrt(sum((value - prediction_mean) ** 2 for value in prediction_ranks))
    if actual_denom == 0 or prediction_denom == 0:
        return 0.0
    return numerator / (actual_denom * prediction_denom)


def _rank_values(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        group_end = index
        while group_end + 1 < len(ordered) and ordered[group_end + 1][1] == ordered[index][1]:
            group_end += 1
        average_rank = (index + group_end) / 2.0 + 1.0
        for group_index in range(index, group_end + 1):
            ranks[ordered[group_index][0]] = average_rank
        index = group_end + 1
    return ranks


def _precision_recall(
    actual_labels: list[float],
    predicted_labels: list[float],
) -> tuple[float | None, float | None]:
    true_positive = sum(1 for actual, predicted in zip(actual_labels, predicted_labels, strict=False) if actual == 1.0 and predicted == 1.0)
    predicted_positive = sum(1 for value in predicted_labels if value == 1.0)
    actual_positive = sum(1 for value in actual_labels if value == 1.0)
    precision = true_positive / predicted_positive if predicted_positive > 0 else None
    recall = true_positive / actual_positive if actual_positive > 0 else None
    return precision, recall


def _precision_recall_f1(
    actual_labels: list[float],
    predicted_labels: list[float],
) -> tuple[float | None, float | None, float | None]:
    precision, recall = _precision_recall(actual_labels, predicted_labels)
    if precision is None or recall is None or precision + recall == 0:
        return precision, recall, None
    return precision, recall, 2.0 * precision * recall / (precision + recall)


def _f_beta_score(
    precision: float | None,
    recall: float | None,
    beta: float,
) -> float | None:
    if precision is None or recall is None:
        return None
    beta_squared = beta * beta
    denominator = beta_squared * precision + recall
    if denominator == 0:
        return None
    return (1 + beta_squared) * precision * recall / denominator


def _average_precision_score(
    actual_labels: list[float],
    predicted_scores: list[float],
) -> float | None:
    if not actual_labels or not predicted_scores:
        return None
    positive_count = sum(1 for label in actual_labels if label == 1.0)
    if positive_count == 0:
        return None

    ordered = sorted(
        zip(predicted_scores, actual_labels, strict=False),
        key=lambda item: item[0],
        reverse=True,
    )
    true_positive = 0.0
    false_positive = 0.0
    previous_recall = 0.0
    area = 0.0
    for _, label in ordered:
        if label == 1.0:
            true_positive += 1.0
        else:
            false_positive += 1.0
        precision = true_positive / (true_positive + false_positive)
        recall = true_positive / positive_count
        area += precision * max(recall - previous_recall, 0.0)
        previous_recall = recall
    return area


def _brier_score(
    actual_labels: list[float],
    predicted_scores: list[float],
) -> float | None:
    if not actual_labels or not predicted_scores:
        return None
    return sum(
        (actual - min(max(score, 0.0), 1.0)) ** 2
        for actual, score in zip(actual_labels, predicted_scores, strict=False)
    ) / len(actual_labels)


def _side_model_decision_threshold(
    side_model_summary: dict[str, object],
    feature_name: str,
) -> float:
    payload = side_model_summary.get(feature_name, {})
    if isinstance(payload, dict) and payload.get('decision_threshold') is not None:
        return float(payload['decision_threshold'])
    return 0.5


def _compute_max_drawdown(daily_profits: list[float]) -> float:
    running_total = 0.0
    running_peak = 0.0
    max_drawdown = 0.0
    for profit in daily_profits:
        running_total += profit
        running_peak = max(running_peak, running_total)
        max_drawdown = max(max_drawdown, running_peak - running_total)
    return max_drawdown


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


def _empirical_quantile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError('Cannot compute quantiles without values.')
    position = quantile * (len(ordered) - 1)
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return ordered[lower_index]
    lower_value = ordered[lower_index]
    upper_value = ordered[upper_index]
    weight = position - lower_index
    return lower_value + (upper_value - lower_value) * weight


def _conformal_quantile(values: list[float], alpha: float) -> float:
    if not values:
        return 0.0
    level = min(max(1.0 - alpha, 0.0), 1.0)
    return _empirical_quantile(values, level)


def _enforce_quantile_monotonicity(
    row_prediction: dict[float, float],
    quantiles: tuple[float, ...],
) -> dict[str, float]:
    ordered_quantiles = sorted(quantiles)
    ordered_values = sorted(float(row_prediction.get(quantile, 0.0)) for quantile in ordered_quantiles)
    payload = {
        f'prediction_q{_quantile_label(quantile)}': ordered_values[index]
        for index, quantile in enumerate(ordered_quantiles)
    }
    if 'prediction_q50' not in payload and ordered_values:
        payload['prediction_q50'] = ordered_values[len(ordered_values) // 2]
    return payload


def _is_better_candidate(
    candidate_metrics: dict[str, float | None],
    current_metrics: dict[str, float | None] | None,
    selection_metric: str,
) -> bool:
    if current_metrics is None:
        return True

    candidate_primary = _metric_for_candidate_selection(candidate_metrics, selection_metric)
    current_primary = _metric_for_candidate_selection(current_metrics, selection_metric)
    if candidate_primary != current_primary:
        return candidate_primary > current_primary

    candidate_drawdown = _metric_or_default(candidate_metrics, 'profit_proxy_max_drawdown', math.inf)
    current_drawdown = _metric_or_default(current_metrics, 'profit_proxy_max_drawdown', math.inf)
    if candidate_drawdown != current_drawdown:
        return candidate_drawdown < current_drawdown

    candidate_rank_corr = _metric_or_default(candidate_metrics, 'daily_rank_corr_mean', -math.inf)
    current_rank_corr = _metric_or_default(current_metrics, 'daily_rank_corr_mean', -math.inf)
    if candidate_rank_corr != current_rank_corr:
        return candidate_rank_corr > current_rank_corr

    candidate_mae = _metric_or_default(candidate_metrics, 'mae', math.inf)
    current_mae = _metric_or_default(current_metrics, 'mae', math.inf)
    return candidate_mae < current_mae


def _metric_for_candidate_selection(metrics: dict[str, float | None], selection_metric: str) -> float:
    if selection_metric in {'net_profit_after_degradation', 'profit_per_traded_mwh'}:
        return _metric_or_default(metrics, selection_metric, -math.inf)
    if selection_metric in {'mae', 'rmse', 'pinball_loss', 'weighted_quantile_loss'}:
        return -_metric_or_default(metrics, selection_metric, math.inf)
    return _metric_or_default(metrics, selection_metric, -math.inf)


def _metric_or_default(metrics: dict[str, float | None], metric_name: str, default: float) -> float:
    value = metrics.get(metric_name)
    return default if value is None else float(value)


def _best_iteration_value(booster) -> int:
    best_iteration = getattr(booster, 'best_iteration', None)
    if best_iteration in (None, 0):
        current_iteration = getattr(booster, 'current_iteration', None)
        if callable(current_iteration):
            return int(current_iteration())
        if current_iteration is not None:
            return int(current_iteration)
        return 0
    return int(best_iteration)
