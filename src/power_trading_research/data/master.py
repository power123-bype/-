from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
import csv
import json

from ..config import ProjectConfig
from .contracts import parse_timestamp
from .entsoe import (
    ENTSOE_COLUMNS,
    FINAL_DATA_COLUMNS,
    LOAD_ACTUAL_COLUMN,
    LOAD_FORECAST_COLUMN,
    LOCAL_COLUMN,
    PRICE_COLUMN,
    SOLAR_ACTUAL_COLUMN,
    SOLAR_FORECAST_COLUMN,
    UTC_COLUMN,
    WIND_ACTUAL_COLUMN,
    WIND_FORECAST_COLUMN,
    WIND_OFFSHORE_ACTUAL_COLUMN,
    WIND_OFFSHORE_FORECAST_COLUMN,
    WIND_ONSHORE_ACTUAL_COLUMN,
    WIND_ONSHORE_FORECAST_COLUMN,
    fetch_entsoe_standardized_rows,
)
from .timezone_utils import local_midnight_to_utc, utc_to_market_local

BUILD_MASTER_SUMMARY_FILE = 'master_data_summary.json'
THESIS_COLUMNS = (
    PRICE_COLUMN,
    LOAD_FORECAST_COLUMN,
    SOLAR_FORECAST_COLUMN,
    WIND_FORECAST_COLUMN,
)
MASTER_COLUMNS = ENTSOE_COLUMNS


@dataclass(frozen=True)
class MasterDataBuildResult:
    opsd_baseline_path: Path
    entsoe_standardized_path: Path
    master_dataset_path: Path
    comparison_report_path: Path
    summary_path: Path
    opsd_row_count: int
    entsoe_row_count: int
    master_row_count: int


def build_master_dataset(config: ProjectConfig) -> MasterDataBuildResult:
    start_utc, end_utc = build_master_window(config)
    config.data_sources.output_dir.mkdir(parents=True, exist_ok=True)

    opsd_rows = build_opsd_baseline_rows(config, start_utc, end_utc)
    entsoe_rows = fetch_entsoe_standardized_rows(config, start_utc, end_utc)
    master_rows, field_selection = merge_source_rows(opsd_rows, entsoe_rows, config.market.timezone)

    _write_csv(config.data_sources.opsd_baseline_file, MASTER_COLUMNS, opsd_rows)
    _write_csv(config.data_sources.entsoe_standardized_file, MASTER_COLUMNS, entsoe_rows)
    _write_csv(config.data_sources.master_dataset_file, MASTER_COLUMNS, master_rows)

    comparison_payload = build_comparison_report(config, opsd_rows, entsoe_rows, master_rows, field_selection)
    config.data_sources.comparison_report.write_text(
        json.dumps(comparison_payload, indent=2, ensure_ascii=False),
        encoding='utf-8',
    )

    summary_path = config.data_sources.output_dir / BUILD_MASTER_SUMMARY_FILE
    summary_payload = {
        'market': config.market.zone,
        'opsd_baseline_path': str(config.data_sources.opsd_baseline_file),
        'entsoe_standardized_path': str(config.data_sources.entsoe_standardized_file),
        'master_dataset_path': str(config.data_sources.master_dataset_file),
        'comparison_report_path': str(config.data_sources.comparison_report),
        'opsd_row_count': len(opsd_rows),
        'entsoe_row_count': len(entsoe_rows),
        'master_row_count': len(master_rows),
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding='utf-8')

    return MasterDataBuildResult(
        opsd_baseline_path=config.data_sources.opsd_baseline_file,
        entsoe_standardized_path=config.data_sources.entsoe_standardized_file,
        master_dataset_path=config.data_sources.master_dataset_file,
        comparison_report_path=config.data_sources.comparison_report,
        summary_path=summary_path,
        opsd_row_count=len(opsd_rows),
        entsoe_row_count=len(entsoe_rows),
        master_row_count=len(master_rows),
    )


def build_master_window(config: ProjectConfig) -> tuple[datetime, datetime]:
    local_start = local_midnight_to_utc(config.split.train.start, config.market.timezone)
    local_end = local_midnight_to_utc(config.split.last_end() + timedelta(days=1), config.market.timezone)
    return local_start, local_end


def build_opsd_baseline_rows(
    config: ProjectConfig,
    start_utc: datetime,
    end_utc: datetime,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen_timestamps: set[str] = set()
    with config.data_sources.opsd_file.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        for source_row in reader:
            timestamp = parse_timestamp(source_row[UTC_COLUMN]).astimezone(timezone.utc)
            if not (start_utc <= timestamp < end_utc):
                continue
            utc_key = timestamp.isoformat().replace('+00:00', 'Z')
            if utc_key in seen_timestamps:
                raise ValueError(f'Duplicate UTC timestamp in OPSD source: {utc_key}')
            seen_timestamps.add(utc_key)
            row = {
                UTC_COLUMN: utc_key,
                LOCAL_COLUMN: parse_timestamp(source_row[LOCAL_COLUMN]).isoformat(),
                PRICE_COLUMN: _clean(source_row.get(PRICE_COLUMN, '')),
                LOAD_FORECAST_COLUMN: _clean(source_row.get(LOAD_FORECAST_COLUMN, '')),
                LOAD_ACTUAL_COLUMN: _clean(source_row.get(LOAD_ACTUAL_COLUMN, '')),
                SOLAR_FORECAST_COLUMN: '',
                WIND_ONSHORE_FORECAST_COLUMN: '',
                WIND_OFFSHORE_FORECAST_COLUMN: '',
                WIND_FORECAST_COLUMN: '',
                SOLAR_ACTUAL_COLUMN: _clean(source_row.get(SOLAR_ACTUAL_COLUMN, '')),
                WIND_ONSHORE_ACTUAL_COLUMN: _clean(source_row.get(WIND_ONSHORE_ACTUAL_COLUMN, '')),
                WIND_OFFSHORE_ACTUAL_COLUMN: _clean(source_row.get(WIND_OFFSHORE_ACTUAL_COLUMN, '')),
                WIND_ACTUAL_COLUMN: _clean(source_row.get(WIND_ACTUAL_COLUMN, '')),
            }
            if row[WIND_ACTUAL_COLUMN] == '':
                row[WIND_ACTUAL_COLUMN] = _sum_optional(
                    row[WIND_ONSHORE_ACTUAL_COLUMN],
                    row[WIND_OFFSHORE_ACTUAL_COLUMN],
                )
            rows.append(row)
    return rows


def merge_source_rows(
    opsd_rows: list[dict[str, str]],
    entsoe_rows: list[dict[str, str]],
    timezone_name: str,
) -> tuple[list[dict[str, str]], dict[str, dict[str, int | str]]]:
    opsd_by_utc = {row[UTC_COLUMN]: row for row in opsd_rows}
    entsoe_by_utc = {row[UTC_COLUMN]: row for row in entsoe_rows}
    timestamps = sorted(set(opsd_by_utc) | set(entsoe_by_utc))
    field_selection = {
        column: {'entsoe_rows': 0, 'opsd_fallback_rows': 0, 'empty_rows': 0, 'primary_source': 'opsd'}
        for column in FINAL_DATA_COLUMNS
    }

    merged_rows: list[dict[str, str]] = []
    for utc_key in timestamps:
        opsd_row = opsd_by_utc.get(utc_key)
        entsoe_row = entsoe_by_utc.get(utc_key)
        local_value = ''
        if entsoe_row is not None and entsoe_row.get(LOCAL_COLUMN, '') != '':
            local_value = entsoe_row[LOCAL_COLUMN]
        elif opsd_row is not None and opsd_row.get(LOCAL_COLUMN, '') != '':
            local_value = opsd_row[LOCAL_COLUMN]
        else:
            local_value = utc_to_market_local(parse_timestamp(utc_key), timezone_name).isoformat()

        merged_row = {UTC_COLUMN: utc_key, LOCAL_COLUMN: local_value}
        for column in FINAL_DATA_COLUMNS:
            entsoe_value = '' if entsoe_row is None else entsoe_row.get(column, '')
            opsd_value = '' if opsd_row is None else opsd_row.get(column, '')
            if entsoe_value != '':
                merged_row[column] = entsoe_value
                field_selection[column]['entsoe_rows'] += 1
            elif opsd_value != '':
                merged_row[column] = opsd_value
                field_selection[column]['opsd_fallback_rows'] += 1
            else:
                merged_row[column] = ''
                field_selection[column]['empty_rows'] += 1
        merged_row[WIND_FORECAST_COLUMN] = _sum_optional(
            merged_row[WIND_ONSHORE_FORECAST_COLUMN],
            merged_row[WIND_OFFSHORE_FORECAST_COLUMN],
        )
        merged_row[WIND_ACTUAL_COLUMN] = _sum_optional(
            merged_row[WIND_ONSHORE_ACTUAL_COLUMN],
            merged_row[WIND_OFFSHORE_ACTUAL_COLUMN],
        )
        merged_rows.append(merged_row)

    for column, summary in field_selection.items():
        summary['primary_source'] = 'entsoe' if summary['entsoe_rows'] >= summary['opsd_fallback_rows'] else 'opsd'
    return merged_rows, field_selection


def build_comparison_report(
    config: ProjectConfig,
    opsd_rows: list[dict[str, str]],
    entsoe_rows: list[dict[str, str]],
    master_rows: list[dict[str, str]],
    field_selection: dict[str, dict[str, int | str]],
) -> dict[str, object]:
    opsd_summary = summarize_rows('opsd_baseline', opsd_rows, config)
    entsoe_summary = summarize_rows('entsoe_standardized', entsoe_rows, config)
    master_summary = summarize_rows('master', master_rows, config)
    new_entsoe_fields = [
        column
        for column in FINAL_DATA_COLUMNS
        if opsd_summary['non_empty_counts'].get(column, 0) == 0 and entsoe_summary['non_empty_counts'].get(column, 0) > 0
    ]
    return {
        'market': config.market.zone,
        'comparison_priority': 'paper_usability',
        'selection_strategy': 'entsoe_preferred_with_opsd_fallback',
        'output_files': {
            'opsd_baseline': str(config.data_sources.opsd_baseline_file),
            'entsoe_standardized': str(config.data_sources.entsoe_standardized_file),
            'master_dataset': str(config.data_sources.master_dataset_file),
            'comparison_report': str(config.data_sources.comparison_report),
        },
        'sources': {
            'opsd_baseline': opsd_summary,
            'entsoe_standardized': entsoe_summary,
            'master': master_summary,
        },
        'entsoe_new_fields_vs_opsd': new_entsoe_fields,
        'field_selection': field_selection,
        'thesis_chain_columns': list(THESIS_COLUMNS),
    }


def summarize_rows(name: str, rows: list[dict[str, str]], config: ProjectConfig) -> dict[str, object]:
    timestamps = [parse_timestamp(row[UTC_COLUMN]).astimezone(timezone.utc) for row in rows]
    timestamps.sort()
    continuity_breaks = 0
    for previous, current in zip(timestamps, timestamps[1:], strict=False):
        if current - previous != timedelta(hours=1):
            continuity_breaks += 1

    non_empty_counts = {column: 0 for column in FINAL_DATA_COLUMNS}
    for row in rows:
        for column in FINAL_DATA_COLUMNS:
            if row.get(column, '') != '':
                non_empty_counts[column] += 1

    row_count = len(rows)
    non_empty_rates = {
        column: (0.0 if row_count == 0 else non_empty_counts[column] / row_count)
        for column in FINAL_DATA_COLUMNS
    }
    forecast_safe_count = sum(1 for column in config.dataset.forecast_safe_columns if non_empty_counts.get(column, 0) > 0)
    supports_thesis_chain = all(non_empty_counts.get(column, 0) > 0 for column in THESIS_COLUMNS)
    return {
        'name': name,
        'row_count': row_count,
        'start_utc': '' if not timestamps else timestamps[0].isoformat().replace('+00:00', 'Z'),
        'end_utc': '' if not timestamps else timestamps[-1].isoformat().replace('+00:00', 'Z'),
        'continuity_break_count': continuity_breaks,
        'non_empty_counts': non_empty_counts,
        'non_empty_rates': non_empty_rates,
        'missing_counts': {column: row_count - non_empty_counts[column] for column in FINAL_DATA_COLUMNS},
        'forecast_safe_usable_column_count': forecast_safe_count,
        'supports_thesis_chain': supports_thesis_chain,
    }


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _clean(value: str | None) -> str:
    return '' if value is None else value.strip()


def _sum_optional(left: str, right: str) -> str:
    if left == '' and right == '':
        return ''
    return format((float(left) if left else 0.0) + (float(right) if right else 0.0), '.10g')
