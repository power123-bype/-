from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
import csv
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from ..config import ProjectConfig
from .timezone_utils import utc_to_market_local

PRICE_COLUMN = 'DK_1_price_day_ahead'
LOAD_FORECAST_COLUMN = 'DK_1_load_forecast_entsoe_transparency'
LOAD_ACTUAL_COLUMN = 'DK_1_load_actual_entsoe_transparency'
SOLAR_FORECAST_COLUMN = 'DK_1_solar_generation_forecast_entsoe'
WIND_ONSHORE_FORECAST_COLUMN = 'DK_1_wind_onshore_generation_forecast_entsoe'
WIND_OFFSHORE_FORECAST_COLUMN = 'DK_1_wind_offshore_generation_forecast_entsoe'
WIND_FORECAST_COLUMN = 'DK_1_wind_generation_forecast_entsoe'
SOLAR_ACTUAL_COLUMN = 'DK_1_solar_generation_actual'
WIND_ONSHORE_ACTUAL_COLUMN = 'DK_1_wind_onshore_generation_actual'
WIND_OFFSHORE_ACTUAL_COLUMN = 'DK_1_wind_offshore_generation_actual'
WIND_ACTUAL_COLUMN = 'DK_1_wind_generation_actual'

FINAL_DATA_COLUMNS = (
    PRICE_COLUMN,
    LOAD_FORECAST_COLUMN,
    LOAD_ACTUAL_COLUMN,
    SOLAR_FORECAST_COLUMN,
    WIND_ONSHORE_FORECAST_COLUMN,
    WIND_OFFSHORE_FORECAST_COLUMN,
    WIND_FORECAST_COLUMN,
    SOLAR_ACTUAL_COLUMN,
    WIND_ONSHORE_ACTUAL_COLUMN,
    WIND_OFFSHORE_ACTUAL_COLUMN,
    WIND_ACTUAL_COLUMN,
)

UTC_COLUMN = 'utc_timestamp'
LOCAL_COLUMN = 'cet_cest_timestamp'
ENTSOE_COLUMNS = (UTC_COLUMN, LOCAL_COLUMN, *FINAL_DATA_COLUMNS)


@dataclass(frozen=True)
class EntsoeQuery:
    column_name: str
    params: tuple[tuple[str, str], ...]


def fetch_entsoe_standardized_rows(
    config: ProjectConfig,
    start_utc: datetime,
    end_utc: datetime,
) -> list[dict[str, str]]:
    fixture_file = config.data_sources.entsoe.fixture_file
    if fixture_file is not None:
        return _load_fixture_rows(fixture_file, start_utc, end_utc)
    if not config.data_sources.entsoe.enabled:
        return []

    token = os.getenv(config.data_sources.entsoe.token_env_var, '').strip()
    if not token:
        raise ValueError(
            f"Missing ENTSOE token in environment variable: {config.data_sources.entsoe.token_env_var}"
        )

    area_eic = config.data_sources.entsoe.area_eic
    queries = (
        EntsoeQuery(PRICE_COLUMN, (('documentType', 'A44'), ('in_Domain', area_eic), ('out_Domain', area_eic))),
        EntsoeQuery(LOAD_FORECAST_COLUMN, (('documentType', 'A65'), ('processType', 'A01'), ('outBiddingZone_Domain', area_eic))),
        EntsoeQuery(LOAD_ACTUAL_COLUMN, (('documentType', 'A65'), ('processType', 'A16'), ('outBiddingZone_Domain', area_eic))),
        EntsoeQuery(SOLAR_FORECAST_COLUMN, (('documentType', 'A69'), ('processType', 'A01'), ('in_Domain', area_eic), ('psrType', 'B16'))),
        EntsoeQuery(WIND_OFFSHORE_FORECAST_COLUMN, (('documentType', 'A69'), ('processType', 'A01'), ('in_Domain', area_eic), ('psrType', 'B18'))),
        EntsoeQuery(WIND_ONSHORE_FORECAST_COLUMN, (('documentType', 'A69'), ('processType', 'A01'), ('in_Domain', area_eic), ('psrType', 'B19'))),
        EntsoeQuery(SOLAR_ACTUAL_COLUMN, (('documentType', 'A75'), ('processType', 'A16'), ('in_Domain', area_eic), ('psrType', 'B16'))),
        EntsoeQuery(WIND_OFFSHORE_ACTUAL_COLUMN, (('documentType', 'A75'), ('processType', 'A16'), ('in_Domain', area_eic), ('psrType', 'B18'))),
        EntsoeQuery(WIND_ONSHORE_ACTUAL_COLUMN, (('documentType', 'A75'), ('processType', 'A16'), ('in_Domain', area_eic), ('psrType', 'B19'))),
    )

    series_by_column: dict[str, dict[datetime, float]] = {query.column_name: {} for query in queries}
    for window_start, window_end in iter_entsoe_windows(start_utc, end_utc):
        for query in queries:
            payload = _fetch_xml(
                base_url=config.data_sources.entsoe.base_url,
                token=token,
                params=dict(query.params),
                window_start=window_start,
                window_end=window_end,
            )
            if payload is None:
                continue
            window_series = _parse_entsoe_payload(payload)
            current = series_by_column[query.column_name]
            for timestamp, value in window_series.items():
                current[timestamp] = current.get(timestamp, 0.0) + value

    return _build_standardized_rows(series_by_column, config.market.timezone)


def iter_entsoe_windows(start_utc: datetime, end_utc: datetime) -> list[tuple[datetime, datetime]]:
    windows: list[tuple[datetime, datetime]] = []
    current = start_utc
    while current < end_utc:
        next_year = datetime(current.year + 1, current.month, current.day, current.hour, current.minute, tzinfo=timezone.utc)
        window_end = min(next_year, end_utc)
        windows.append((current, window_end))
        current = window_end
    return windows


def _fetch_xml(
    base_url: str,
    token: str,
    params: dict[str, str],
    window_start: datetime,
    window_end: datetime,
) -> bytes | None:
    query_params = {
        'securityToken': token,
        **params,
        'periodStart': window_start.strftime('%Y%m%d%H%M'),
        'periodEnd': window_end.strftime('%Y%m%d%H%M'),
    }
    url = base_url + '?' + urllib.parse.urlencode(query_params)
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read()
    if b'Acknowledgement_MarketDocument' in payload and b'No matching data found' in payload:
        return None
    return payload


def _parse_entsoe_payload(payload: bytes) -> dict[datetime, float]:
    root = ET.fromstring(payload)
    if _local_name(root.tag) == 'Acknowledgement_MarketDocument':
        reason = ' | '.join(text for text in root.itertext() if text.strip())
        if 'No matching data found' in reason:
            return {}
        raise ValueError(f'ENTSOE request failed: {reason}')

    values: dict[datetime, float] = {}
    for period in root.iter():
        if _local_name(period.tag) != 'Period':
            continue
        start_text = _find_text(period, 'start')
        resolution_text = _find_text(period, 'resolution')
        if start_text is None or resolution_text is None:
            continue
        resolution = _parse_resolution(resolution_text)
        start_dt = _parse_datetime(start_text)
        for point in period:
            if _local_name(point.tag) != 'Point':
                continue
            position_text = _find_text(point, 'position')
            value_text = _find_text(point, 'price.amount') or _find_text(point, 'quantity')
            if position_text is None or value_text is None or value_text.strip() == '':
                continue
            timestamp = start_dt + (int(position_text) - 1) * resolution
            values[timestamp] = values.get(timestamp, 0.0) + float(value_text)
    return values


def _build_standardized_rows(
    series_by_column: dict[str, dict[datetime, float]],
    timezone_name: str,
) -> list[dict[str, str]]:
    hourly_series = _aggregate_series_to_hourly(series_by_column)
    timestamps = sorted({timestamp for series in hourly_series.values() for timestamp in series})
    rows: list[dict[str, str]] = []
    for timestamp in timestamps:
        row = {
            UTC_COLUMN: timestamp.isoformat().replace('+00:00', 'Z'),
            LOCAL_COLUMN: utc_to_market_local(timestamp, timezone_name).isoformat(),
        }
        for column in FINAL_DATA_COLUMNS:
            value = hourly_series.get(column, {}).get(timestamp)
            row[column] = '' if value is None else _format_number(value)
        if row[SOLAR_FORECAST_COLUMN] == '':
            row[SOLAR_FORECAST_COLUMN] = '0'
        row[WIND_FORECAST_COLUMN] = _sum_optional(
            row[WIND_ONSHORE_FORECAST_COLUMN],
            row[WIND_OFFSHORE_FORECAST_COLUMN],
        )
        row[WIND_ACTUAL_COLUMN] = _sum_optional(
            row[WIND_ONSHORE_ACTUAL_COLUMN],
            row[WIND_OFFSHORE_ACTUAL_COLUMN],
        )
        rows.append(row)
    return rows


def _aggregate_series_to_hourly(
    series_by_column: dict[str, dict[datetime, float]],
) -> dict[str, dict[datetime, float]]:
    aggregated: dict[str, dict[datetime, float]] = {}
    for column, series in series_by_column.items():
        hourly_buckets: dict[datetime, list[float]] = defaultdict(list)
        for timestamp, value in series.items():
            hour_timestamp = timestamp.replace(minute=0, second=0, microsecond=0)
            hourly_buckets[hour_timestamp].append(value)
        aggregated[column] = {
            hour_timestamp: sum(values) / len(values)
            for hour_timestamp, values in hourly_buckets.items()
        }
    return aggregated


def _load_fixture_rows(path: Path, start_utc: datetime, end_utc: datetime) -> list[dict[str, str]]:
    with path.open('r', encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    normalized: list[dict[str, str]] = []
    for row in rows:
        timestamp = _parse_datetime(row[UTC_COLUMN])
        if not (start_utc <= timestamp < end_utc):
            continue
        normalized_row = {column: row.get(column, '') for column in ENTSOE_COLUMNS}
        normalized_row[WIND_FORECAST_COLUMN] = _sum_optional(
            normalized_row[WIND_ONSHORE_FORECAST_COLUMN],
            normalized_row[WIND_OFFSHORE_FORECAST_COLUMN],
        )
        normalized_row[WIND_ACTUAL_COLUMN] = _sum_optional(
            normalized_row[WIND_ONSHORE_ACTUAL_COLUMN],
            normalized_row[WIND_OFFSHORE_ACTUAL_COLUMN],
        )
        normalized.append(normalized_row)
    return normalized


def _parse_resolution(value: str) -> timedelta:
    if value == 'PT60M':
        return timedelta(hours=1)
    if value == 'PT30M':
        return timedelta(minutes=30)
    if value == 'PT15M':
        return timedelta(minutes=15)
    raise ValueError(f'Unsupported ENTSOE resolution: {value}')


def _parse_datetime(value: str) -> datetime:
    cleaned = value.strip()
    if cleaned.endswith('Z'):
        cleaned = cleaned[:-1] + '+00:00'
    return datetime.fromisoformat(cleaned).astimezone(timezone.utc)


def _find_text(element: ET.Element, local_name: str) -> str | None:
    for child in element.iter():
        if _local_name(child.tag) == local_name:
            return child.text
    return None


def _local_name(tag: str) -> str:
    return tag.split('}', 1)[-1]


def _format_number(value: float) -> str:
    return format(value, '.10g')


def _sum_optional(left: str, right: str) -> str:
    if left == '' and right == '':
        return ''
    return _format_number((float(left) if left else 0.0) + (float(right) if right else 0.0))
