from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class TimeWindow:
    start: date
    end: date


@dataclass(frozen=True)
class MarketSpec:
    zone: str
    currency: str
    timezone: str
    frequency: str
    forecast_horizon_hours: int
    target_column: str
    load_forecast_column: str


@dataclass(frozen=True)
class DatasetSpec:
    raw_file: Path
    processed_dir: Path
    utc_column: str
    local_column: str
    target_column: str
    required_columns: tuple[str, ...]
    forecast_safe_columns: tuple[str, ...]
    analysis_only_columns: tuple[str, ...]


@dataclass(frozen=True)
class EntsoeSourceSpec:
    enabled: bool
    base_url: str
    token_env_var: str
    area_eic: str
    fixture_file: Path | None = None


@dataclass(frozen=True)
class DataSourceSpec:
    opsd_file: Path
    output_dir: Path
    comparison_report: Path
    entsoe: EntsoeSourceSpec

    @property
    def opsd_baseline_file(self) -> Path:
        return self.output_dir / 'opsd_dk1_baseline.csv'

    @property
    def entsoe_standardized_file(self) -> Path:
        return self.output_dir / 'entsoe_dk1_standardized.csv'

    @property
    def master_dataset_file(self) -> Path:
        return self.output_dir / 'dk1_master_dataset.csv'


@dataclass(frozen=True)
class SplitSpec:
    train: TimeWindow
    validation: TimeWindow
    test: TimeWindow
    stress_test: TimeWindow | None = None

    def items(self) -> tuple[tuple[str, TimeWindow], ...]:
        pairs: list[tuple[str, TimeWindow]] = [
            ('train', self.train),
            ('validation', self.validation),
            ('test', self.test),
        ]
        if self.stress_test is not None:
            pairs.append(('stress_test', self.stress_test))
        return tuple(pairs)

    def names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.items())

    def last_end(self) -> date:
        return max(window.end for _, window in self.items())


@dataclass(frozen=True)
class ForecastSpec:
    model_ids: tuple[str, ...]
    point_model: str
    quantile_model: str
    quantiles: tuple[float, ...]
    calendar_features: tuple[str, ...]
    lag_hours: tuple[int, ...]
    rolling_windows: tuple[int, ...]


@dataclass(frozen=True)
class BatterySpec:
    energy_capacity_mwh: float
    power_capacity_mw: float
    charge_efficiency: float
    discharge_efficiency: float
    initial_soc_mwh: float
    terminal_soc_policy: str


@dataclass(frozen=True)
class BacktestSpec:
    strategy_ids: tuple[str, ...]
    default_risk_strategy: str
    risk_quantile: float
    degradation_cost_eur_per_mwh: float
    output_dir: Path


@dataclass(frozen=True)
class ProjectPaths:
    figures_dir: Path
    tables_dir: Path
    notes_dir: Path


@dataclass(frozen=True)
class ProjectConfig:
    project_root: Path
    project_name: str
    encoding: str
    market: MarketSpec
    dataset: DatasetSpec
    data_sources: DataSourceSpec
    split: SplitSpec
    forecast: ForecastSpec
    battery: BatterySpec
    backtest: BacktestSpec
    paths: ProjectPaths

    @property
    def forecast_output_root(self) -> Path:
        return self.dataset.processed_dir / 'forecast'
