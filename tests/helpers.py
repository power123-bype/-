from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
import csv
import shutil
import uuid

WORKSPACE_TEMP_ROOT = Path(__file__).resolve().parents[1] / '.tmp-tests'
LOCAL_TZ = timezone(timedelta(hours=1))

CONFIG_TEMPLATE = """[project]
name = "????"
encoding = "utf-8"

[market]
zone = "DK_1"
currency = "EUR"
timezone = "Europe/Copenhagen"
frequency = "60min"
forecast_horizon_hours = 24
target_column = "DK_1_price_day_ahead"
load_forecast_column = "DK_1_load_forecast_entsoe_transparency"

[dataset]
raw_file = "{master_raw_file}"
processed_dir = "{processed_dir}"
utc_column = "utc_timestamp"
local_column = "cet_cest_timestamp"
target_column = "DK_1_price_day_ahead"
required_columns = [
    "utc_timestamp",
    "cet_cest_timestamp",
    "DK_1_price_day_ahead",
    "DK_1_load_forecast_entsoe_transparency",
    "DK_1_load_actual_entsoe_transparency",
    "DK_1_solar_generation_forecast_entsoe",
    "DK_1_wind_generation_forecast_entsoe",
    "DK_1_wind_onshore_generation_forecast_entsoe",
    "DK_1_wind_offshore_generation_forecast_entsoe",
    "DK_1_solar_generation_actual",
    "DK_1_wind_generation_actual",
    "DK_1_wind_onshore_generation_actual",
    "DK_1_wind_offshore_generation_actual",
]
forecast_safe_columns = [
    "DK_1_load_forecast_entsoe_transparency",
    "DK_1_solar_generation_forecast_entsoe",
    "DK_1_wind_generation_forecast_entsoe",
]
analysis_only_columns = [
    "DK_1_load_actual_entsoe_transparency",
    "DK_1_solar_generation_actual",
    "DK_1_wind_generation_actual",
    "DK_1_wind_onshore_generation_actual",
    "DK_1_wind_offshore_generation_actual",
]

[data_sources]
opsd_file = "{opsd_raw_file}"
output_dir = "{source_output_dir}"
comparison_report = "{comparison_report}"

[data_sources.entsoe]
enabled = true
base_url = "https://web-api.tp.entsoe.eu/api"
token_env_var = "ENTSOE_API_TOKEN"
area_eic = "10YDK-1--------W"
fixture_file = "{entsoe_fixture_file}"

[split.train]
start = "2019-12-20"
end = "2019-12-27"

[split.validation]
start = "2019-12-28"
end = "2019-12-31"

[split.test]
start = "2020-01-01"
end = "2020-01-03"

[forecast]
model_ids = ["naive_24h", "naive_168h", "linear_baseline", "lightgbm_point", "lightgbm_quantile"]
point_model = "lightgbm_point"
quantile_model = "lightgbm_quantile"
quantiles = [0.1, 0.5, 0.9]
calendar_features = ["hour_of_day", "day_of_week", "month_of_year", "is_weekend"]
lag_hours = [24, 168]
rolling_windows = [24, 168]

[battery]
energy_capacity_mwh = 1.0
power_capacity_mw = 0.5
charge_efficiency = 0.95
discharge_efficiency = 0.95
initial_soc_mwh = 0.5
terminal_soc_policy = "equal_to_initial"

[backtest]
strategy_ids = ["oracle", "point_forecast", "quantile_conservative"]
default_risk_strategy = "quantile_conservative"
risk_quantile = 0.1
degradation_cost_eur_per_mwh = 25.0
output_dir = "{backtest_dir}"

[paths]
figures_dir = "{figures_dir}"
tables_dir = "{tables_dir}"
notes_dir = "{notes_dir}"
"""

MASTER_HEADER = [
    'utc_timestamp',
    'cet_cest_timestamp',
    'DK_1_price_day_ahead',
    'DK_1_load_forecast_entsoe_transparency',
    'DK_1_load_actual_entsoe_transparency',
    'DK_1_solar_generation_forecast_entsoe',
    'DK_1_wind_onshore_generation_forecast_entsoe',
    'DK_1_wind_offshore_generation_forecast_entsoe',
    'DK_1_wind_generation_forecast_entsoe',
    'DK_1_solar_generation_actual',
    'DK_1_wind_onshore_generation_actual',
    'DK_1_wind_offshore_generation_actual',
    'DK_1_wind_generation_actual',
]


def build_sample_dataset(hours: int = 360) -> str:
    header = (
        'utc_timestamp,cet_cest_timestamp,DK_1_price_day_ahead,'
        'DK_1_load_actual_entsoe_transparency,DK_1_load_forecast_entsoe_transparency,DK_1_solar_generation_actual,'
        'DK_1_wind_generation_actual,DK_1_wind_onshore_generation_actual,'
        'DK_1_wind_offshore_generation_actual'
    )
    start_utc = datetime(2019, 12, 19, 23, 0, tzinfo=timezone.utc)
    rows = [header]
    for step in range(hours):
        utc_timestamp = start_utc + timedelta(hours=step)
        local_timestamp = utc_timestamp.astimezone(LOCAL_TZ)
        hour = local_timestamp.hour
        daily_cycle = step % 24
        price = 28.0 + daily_cycle * 0.6 + (step // 24) * 0.2
        load_actual = 92.0 + (daily_cycle * 1.1) + (step % 7)
        load_forecast = load_actual - 1.5
        solar_actual = max(0.0, 10.0 - abs(12 - hour))
        wind_onshore = 12.0 + (step % 5)
        wind_offshore = 4.0 + ((step + 2) % 3)
        wind_total = wind_onshore + wind_offshore
        rows.append(
            ','.join(
                [
                    utc_timestamp.isoformat().replace('+00:00', 'Z'),
                    local_timestamp.isoformat(),
                    f'{price:.3f}',
                    f'{load_actual:.3f}',
                    f'{load_forecast:.3f}',
                    f'{solar_actual:.3f}',
                    f'{wind_total:.3f}',
                    f'{wind_onshore:.3f}',
                    f'{wind_offshore:.3f}',
                ]
            )
        )


    return '\n'.join(rows) + '\n'


def build_sample_entsoe_standardized_dataset(hours: int = 360) -> str:
    start_utc = datetime(2019, 12, 19, 23, 0, tzinfo=timezone.utc)
    rows = [','.join(MASTER_HEADER)]
    for step in range(hours):
        utc_timestamp = start_utc + timedelta(hours=step)
        local_timestamp = utc_timestamp.astimezone(LOCAL_TZ)
        hour = local_timestamp.hour
        daily_cycle = step % 24
        price = 27.8 + daily_cycle * 0.62 + (step // 24) * 0.2
        load_actual = 92.0 + (daily_cycle * 1.1) + (step % 7)
        load_forecast = load_actual - 1.0
        solar_actual = max(0.0, 10.0 - abs(12 - hour))
        solar_forecast = max(0.0, solar_actual - 0.5)
        wind_onshore_actual = 12.0 + (step % 5)
        wind_offshore_actual = 4.0 + ((step + 2) % 3)
        wind_actual = wind_onshore_actual + wind_offshore_actual
        wind_onshore_forecast = wind_onshore_actual - 0.4
        wind_offshore_forecast = wind_offshore_actual - 0.2
        wind_forecast = wind_onshore_forecast + wind_offshore_forecast
        rows.append(
            ','.join(
                [
                    utc_timestamp.isoformat().replace('+00:00', 'Z'),
                    local_timestamp.isoformat(),
                    f'{price:.3f}',
                    f'{load_forecast:.3f}',
                    f'{load_actual:.3f}',
                    f'{solar_forecast:.3f}',
                    f'{wind_onshore_forecast:.3f}',
                    f'{wind_offshore_forecast:.3f}',
                    f'{wind_forecast:.3f}',
                    f'{solar_actual:.3f}',
                    f'{wind_onshore_actual:.3f}',
                    f'{wind_offshore_actual:.3f}',
                    f'{wind_actual:.3f}',
                ]
            )
        )


    return '\n'.join(rows) + '\n'


@contextmanager
def workspace_tempdir():
    WORKSPACE_TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    temp_root = WORKSPACE_TEMP_ROOT / f'case_{uuid.uuid4().hex}'
    temp_root.mkdir(parents=True, exist_ok=False)
    try:
        yield temp_root
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def create_temp_project(
    root: Path,
    dataset_text: str | None = None,
    entsoe_text: str | None = None,
    master_text: str | None = None,
) -> Path:
    (root / 'configs').mkdir(parents=True, exist_ok=True)
    (root / 'data' / 'raw').mkdir(parents=True, exist_ok=True)
    (root / 'data' / 'processed').mkdir(parents=True, exist_ok=True)
    (root / 'data' / 'processed' / 'source_data').mkdir(parents=True, exist_ok=True)
    (root / 'data' / 'processed' / 'backtest').mkdir(parents=True, exist_ok=True)
    (root / 'reports' / 'figures').mkdir(parents=True, exist_ok=True)
    (root / 'reports' / 'tables').mkdir(parents=True, exist_ok=True)
    (root / 'reports' / 'notes').mkdir(parents=True, exist_ok=True)

    opsd_raw_file = root / 'data' / 'raw' / 'opsd_sample.csv'
    opsd_raw_file.write_text(dataset_text or build_sample_dataset(), encoding='utf-8')

    entsoe_fixture_file = root / 'data' / 'raw' / 'entsoe_standardized_sample.csv'
    entsoe_fixture_file.write_text(entsoe_text or build_sample_entsoe_standardized_dataset(), encoding='utf-8')

    master_raw_file = root / 'data' / 'processed' / 'source_data' / 'dk1_master_dataset.csv'
    master_raw_file.write_text(master_text or build_sample_entsoe_standardized_dataset(), encoding='utf-8')

    config_path = root / 'configs' / 'project.toml'
    config_path.write_text(
        CONFIG_TEMPLATE.format(
            master_raw_file=master_raw_file.as_posix(),
            opsd_raw_file=opsd_raw_file.as_posix(),
            source_output_dir=(root / 'data' / 'processed' / 'source_data').as_posix(),
            comparison_report=(root / 'data' / 'processed' / 'source_data' / 'source_comparison.json').as_posix(),
            entsoe_fixture_file=entsoe_fixture_file.as_posix(),
            processed_dir=(root / 'data' / 'processed').as_posix(),
            backtest_dir=(root / 'data' / 'processed' / 'backtest').as_posix(),
            figures_dir=(root / 'reports' / 'figures').as_posix(),
            tables_dir=(root / 'reports' / 'tables').as_posix(),
            notes_dir=(root / 'reports' / 'notes').as_posix(),
        ),
        encoding='utf-8',
    )
    return config_path
