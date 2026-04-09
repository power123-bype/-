from __future__ import annotations

from dataclasses import dataclass

from ..config import ProjectConfig


@dataclass(frozen=True)
class FeatureRegistry:
    forecast_safe_raw_columns: tuple[str, ...]
    analysis_only_raw_columns: tuple[str, ...]
    calendar_features: tuple[str, ...]
    lag_features: tuple[str, ...]
    rolling_features: tuple[str, ...]


SUPPORTED_CALENDAR_FEATURES = (
    "hour_of_day",
    "day_of_week",
    "month_of_year",
    "is_weekend",
)


def default_feature_registry(config: ProjectConfig) -> FeatureRegistry:
    lag_features = tuple(f"target_lag_{lag}h" for lag in config.forecast.lag_hours)
    rolling_features = tuple(
        feature
        for window in config.forecast.rolling_windows
        for feature in (f"target_rolling_mean_{window}h", f"target_rolling_std_{window}h")
    )
    return FeatureRegistry(
        forecast_safe_raw_columns=config.dataset.forecast_safe_columns,
        analysis_only_raw_columns=config.dataset.analysis_only_columns,
        calendar_features=config.forecast.calendar_features,
        lag_features=lag_features,
        rolling_features=rolling_features,
    )


def validate_feature_registry(registry: FeatureRegistry) -> list[str]:
    issues: list[str] = []
    overlap = set(registry.forecast_safe_raw_columns) & set(registry.analysis_only_raw_columns)
    if overlap:
        issues.append(f"Feature registry overlap detected: {sorted(overlap)}")

    unsafe_actuals = [
        column for column in registry.forecast_safe_raw_columns if column.endswith("_actual")
    ]
    if unsafe_actuals:
        issues.append(
            "Forecast-safe columns contain retrospective actual values: "
            + ", ".join(sorted(unsafe_actuals))
        )

    unknown_calendar_features = [
        feature for feature in registry.calendar_features if feature not in SUPPORTED_CALENDAR_FEATURES
    ]
    if unknown_calendar_features:
        issues.append(f"Unsupported calendar features: {unknown_calendar_features}")
    return issues
