from __future__ import annotations

from pathlib import Path

FIGURE_ASSETS = (
    "project_overview_framework.png",
    "market_storage_mechanism.png",
    "price_time_series_distribution.png",
    "renewables_load_price_linkage.png",
    "forecast_comparison.png",
    "quantile_prediction_interval.png",
    "feature_importance.png",
    "storage_soc_profile.png",
    "dispatch_schedule.png",
    "cumulative_profit.png",
    "risk_return_comparison.png",
    "max_drawdown.png",
    "parameter_sensitivity.png",
)


def build_figure_paths(figures_dir: Path) -> tuple[Path, ...]:
    return tuple(figures_dir / name for name in FIGURE_ASSETS)
