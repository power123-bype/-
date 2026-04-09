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
