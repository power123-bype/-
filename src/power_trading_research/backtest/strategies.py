from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..config import ProjectConfig
from ..degradation import DEGRADATION_ACCOUNTING_MODES, DEGRADATION_COST_SOURCES
from ..optimization import DISPATCH_FIELDS

SUPPORTED_STRATEGY_IDS = (
    "oracle",
    "point_forecast",
    "quantile_conservative",
    "spread_threshold",
    "spread_capture_dispatch",
    "cycle_spread_dispatch",
    "scenario_cvar_dispatch",
    "price_band_dispatch",
    "opportunity_gated_band_dispatch",
)


@dataclass(frozen=True)
class StrategyManifest:
    strategy_ids: tuple[str, ...]
    output_fields: tuple[str, ...]
    output_dir: Path


def validate_backtest_spec(config: ProjectConfig) -> list[str]:
    issues: list[str] = []
    unknown = [strategy for strategy in config.backtest.strategy_ids if strategy not in SUPPORTED_STRATEGY_IDS]
    if unknown:
        issues.append(f"Unknown backtest strategy ids: {unknown}")
    unknown_deployable = [strategy for strategy in config.backtest.deployable_strategy_ids if strategy not in config.backtest.strategy_ids]
    if unknown_deployable:
        issues.append(f"Deployable strategy ids must be included in strategy_ids: {unknown_deployable}")
    if config.backtest.default_risk_strategy not in config.backtest.strategy_ids:
        issues.append("Default risk strategy must be included in strategy_ids.")
    if len(config.backtest.strategy_ids) != len(set(config.backtest.strategy_ids)):
        issues.append("Backtest strategy ids must be unique.")
    if not 0 < config.backtest.risk_quantile < 1:
        issues.append("risk_quantile must be between 0 and 1.")
    if config.backtest.degradation_accounting_mode not in DEGRADATION_ACCOUNTING_MODES:
        issues.append(
            f"Unsupported degradation_accounting_mode: {config.backtest.degradation_accounting_mode}"
        )
    if config.backtest.degradation_cost_source not in DEGRADATION_COST_SOURCES:
        issues.append(f"Unsupported degradation_cost_source: {config.backtest.degradation_cost_source}")
    if config.backtest.degradation_cost_eur_per_mwh < 0:
        issues.append("degradation_cost_eur_per_mwh must be non-negative.")
    if config.backtest.degradation_capex_eur_per_kwh < 0:
        issues.append("degradation_capex_eur_per_kwh must be non-negative.")
    if config.backtest.degradation_cycle_life_efc <= 0:
        issues.append("degradation_cycle_life_efc must be positive.")
    if not 0 < config.backtest.degradation_eol_soh <= 1:
        issues.append("degradation_eol_soh must be within (0, 1].")
    if config.backtest.degradation_replacement_fraction <= 0:
        issues.append("degradation_replacement_fraction must be positive.")
    if config.backtest.tuning_split not in config.split.names():
        issues.append("tuning_split must be one of the configured split names.")
    if config.backtest.planning_horizon_hours < config.backtest.execution_horizon_hours:
        issues.append("planning_horizon_hours must be greater than or equal to execution_horizon_hours.")
    if config.backtest.execution_horizon_hours != config.market.forecast_horizon_hours:
        issues.append("Framework v2 expects execution_horizon_hours to match market.forecast_horizon_hours.")
    if config.backtest.strategy_selection_metric not in {"total_profit", "net_profit_after_degradation", "profit_per_traded_mwh"}:
        issues.append(f"Unsupported strategy selection metric: {config.backtest.strategy_selection_metric}")
    if not config.backtest.risk_multiplier_grid:
        issues.append("risk_multiplier_grid must not be empty.")
    if not config.backtest.spread_threshold_grid_eur_per_mwh:
        issues.append("spread_threshold_grid_eur_per_mwh must not be empty.")
    if not config.backtest.cvar_lambda_grid:
        issues.append("cvar_lambda_grid must not be empty.")
    if not config.backtest.price_band_margin_grid_eur_per_mwh:
        issues.append("price_band_margin_grid_eur_per_mwh must not be empty.")
    if not config.backtest.opportunity_score_gate_grid:
        issues.append("opportunity_score_gate_grid must not be empty.")
    if not config.backtest.charge_opportunity_score_gate_grid:
        issues.append("charge_opportunity_score_gate_grid must not be empty.")
    if not config.backtest.sell_opportunity_score_gate_grid:
        issues.append("sell_opportunity_score_gate_grid must not be empty.")
    if not config.backtest.dispatch_power_scale_grid:
        issues.append("dispatch_power_scale_grid must not be empty.")
    if not config.backtest.max_inventory_days_grid:
        issues.append("max_inventory_days_grid must not be empty.")
    if any(value < 0 for value in config.backtest.max_inventory_days_grid):
        issues.append("max_inventory_days_grid must contain non-negative integers.")
    if config.backtest.regime_min_validation_days < 1:
        issues.append("regime_min_validation_days must be positive.")
    if config.backtest.opportunity_soft_gate_delta < 0:
        issues.append("opportunity_soft_gate_delta must be non-negative.")
    if config.backtest.cycle_signal_bias_eur_per_mwh < 0:
        issues.append("cycle_signal_bias_eur_per_mwh must be non-negative.")
    if not 0 < config.backtest.adaptive_interval_width_quantile < 1:
        issues.append("adaptive_interval_width_quantile must be within (0, 1).")
    return issues


def build_strategy_manifest(config: ProjectConfig) -> StrategyManifest:
    return StrategyManifest(
        strategy_ids=config.backtest.strategy_ids,
        output_fields=DISPATCH_FIELDS,
        output_dir=config.backtest.output_dir,
    )
