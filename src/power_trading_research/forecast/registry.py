from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..config import ForecastSpec, ProjectConfig

SUPPORTED_MODEL_IDS = (
    "naive_24h",
    "naive_168h",
    "linear_baseline",
    "lightgbm_point",
    "lightgbm_quantile",
)


@dataclass(frozen=True)
class ForecastArtifactLayout:
    model_id: str
    root_dir: Path
    prediction_file: Path
    metrics_file: Path


def validate_forecast_spec(spec: ForecastSpec) -> list[str]:
    issues: list[str] = []
    unknown = [model_id for model_id in spec.model_ids if model_id not in SUPPORTED_MODEL_IDS]
    if unknown:
        issues.append(f"Unknown forecast model ids: {unknown}")
    if spec.point_model not in spec.model_ids:
        issues.append(f"Point model {spec.point_model} is not listed in model_ids.")
    if spec.quantile_model not in spec.model_ids:
        issues.append(f"Quantile model {spec.quantile_model} is not listed in model_ids.")
    if len(spec.model_ids) != len(set(spec.model_ids)):
        issues.append("Forecast model ids must be unique.")
    if spec.point_selection_metric not in {"mae", "net_profit_after_degradation"}:
        issues.append(f"Unsupported point selection metric: {spec.point_selection_metric}")
    if spec.quantile_selection_metric not in {"pinball_loss", "net_profit_after_degradation"}:
        issues.append(f"Unsupported quantile selection metric: {spec.quantile_selection_metric}")
    if sorted(spec.scenario_quantiles) != list(spec.scenario_quantiles):
        issues.append("scenario_quantiles must be sorted in ascending order.")
    if 0.5 not in spec.scenario_quantiles:
        issues.append("scenario_quantiles must include 0.5.")
    if not spec.conformal_interval_levels:
        issues.append("At least one conformal interval level is required.")
    if spec.low_price_threshold_eur_per_mwh < spec.negative_price_threshold_eur_per_mwh:
        issues.append("low_price_threshold_eur_per_mwh must be greater than or equal to negative_price_threshold_eur_per_mwh.")
    if spec.profitable_label_horizon_hours <= 0:
        issues.append("profitable_label_horizon_hours must be positive.")
    if spec.profitable_label_margin_eur_per_mwh < 0:
        issues.append("profitable_label_margin_eur_per_mwh must be non-negative.")
    if spec.profitable_side_threshold_objective not in {"f0_5", "f1", "f2"}:
        issues.append(f"Unsupported profitable_side_threshold_objective: {spec.profitable_side_threshold_objective}")
    if not 0 < spec.spike_tail_probability < 0.5:
        issues.append("spike_tail_probability must be within (0, 0.5).")
    if spec.spike_window_hours <= 0:
        issues.append("spike_window_hours must be positive.")
    if not 0 <= spec.ensemble_linear_weight <= 1:
        issues.append("ensemble_linear_weight must be within [0, 1].")
    if not spec.rolling_statistics:
        issues.append("At least one rolling statistic is required.")
    unsupported_statistics = [name for name in spec.rolling_statistics if name not in {"mean", "std", "min", "max"}]
    if unsupported_statistics:
        issues.append(f"Unsupported rolling statistics: {unsupported_statistics}")
    if spec.lgbm_num_boost_round <= 0:
        issues.append("lgbm_num_boost_round must be positive.")
    if spec.lgbm_early_stopping_rounds <= 0:
        issues.append("lgbm_early_stopping_rounds must be positive.")
    return issues


def build_forecast_layouts(config: ProjectConfig) -> tuple[ForecastArtifactLayout, ...]:
    layouts: list[ForecastArtifactLayout] = []
    for model_id in config.forecast.model_ids:
        root_dir = config.forecast_output_root / model_id
        layouts.append(
            ForecastArtifactLayout(
                model_id=model_id,
                root_dir=root_dir,
                prediction_file=root_dir / "predictions.csv",
                metrics_file=root_dir / "metrics.json",
            )
        )
    return tuple(layouts)
