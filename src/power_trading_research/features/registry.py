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
    target_ramp_features: tuple[str, ...]
    exogenous_ramp_features: tuple[str, ...]
    previous_day_shape_features: tuple[str, ...]
    cyclical_time_features: tuple[str, ...]
    regime_features: tuple[str, ...]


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
        for statistic in config.forecast.rolling_statistics
        for feature in (f"target_rolling_{statistic}_{window}h",)
    )
    target_ramp_features = tuple(f"target_diff_{lag}h" for lag in config.forecast.ramp_hours)
    exogenous_ramp_features = tuple(
        f"{column}_diff_{lag}h"
        for column in config.dataset.forecast_safe_columns
        for lag in config.forecast.ramp_hours
    )
    previous_day_shape_features = (
        "prev_day_mean",
        "prev_day_min",
        "prev_day_max",
        "prev_day_spread",
    )
    cyclical_time_features = ("hour_sin", "hour_cos", "dow_sin", "dow_cos") if config.forecast.enable_cyclical_time_features else ()
    regime_features = (
        'target_realized_volatility_7d',
        'target_realized_volatility_30d',
        'target_negative_price_share_7d',
        'target_average_daily_spread_7d',
        'target_spike_count_7d',
    )
    return FeatureRegistry(
        forecast_safe_raw_columns=config.dataset.forecast_safe_columns,
        analysis_only_raw_columns=config.dataset.analysis_only_columns,
        calendar_features=config.forecast.calendar_features,
        lag_features=lag_features,
        rolling_features=rolling_features,
        target_ramp_features=target_ramp_features,
        exogenous_ramp_features=exogenous_ramp_features,
        previous_day_shape_features=previous_day_shape_features,
        cyclical_time_features=cyclical_time_features,
        regime_features=regime_features,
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
