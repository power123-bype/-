from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..config import ProjectConfig
from ..optimization import DISPATCH_FIELDS

SUPPORTED_STRATEGY_IDS = ("oracle", "point_forecast", "quantile_conservative")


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
    if config.backtest.default_risk_strategy not in config.backtest.strategy_ids:
        issues.append("Default risk strategy must be included in strategy_ids.")
    if len(config.backtest.strategy_ids) != len(set(config.backtest.strategy_ids)):
        issues.append("Backtest strategy ids must be unique.")
    if not 0 < config.backtest.risk_quantile < 1:
        issues.append("risk_quantile must be between 0 and 1.")
    return issues


def build_strategy_manifest(config: ProjectConfig) -> StrategyManifest:
    return StrategyManifest(
        strategy_ids=config.backtest.strategy_ids,
        output_fields=DISPATCH_FIELDS,
        output_dir=config.backtest.output_dir,
    )
