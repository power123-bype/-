from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..config import ProjectConfig
from .contracts import build_dataset_contract, inspect_csv_contract, parse_timestamp

MODELING_TABLE_NAME = 'modeling_table.csv'
SUMMARY_FILE_NAME = 'prepare_data_summary.json'
SPLIT_COLUMN = 'dataset_split'


@dataclass(frozen=True)
class PreparedDatasetResult:
    modeling_table_path: Path
    split_dir: Path
    summary_path: Path
    total_rows: int
    split_counts: dict[str, int]
    missing_value_counts: dict[str, int]


def prepare_dataset(config: ProjectConfig) -> PreparedDatasetResult:
    contract = build_dataset_contract(config)
    report = inspect_csv_contract(config.dataset.raw_file, contract)
    if not report.ok:
        raise ValueError('Raw dataset contract validation failed: ' + ' | '.join(report.messages))

    numeric_columns = [
        column
        for column in contract.required_columns
        if column not in (contract.utc_column, contract.local_column)
    ]
    output_columns = [contract.utc_column, contract.local_column, *numeric_columns, SPLIT_COLUMN]

    modeling_table_path = config.dataset.processed_dir / MODELING_TABLE_NAME
    split_dir = config.dataset.processed_dir / 'splits'
    summary_path = config.dataset.processed_dir / SUMMARY_FILE_NAME
    config.dataset.processed_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    split_names = config.split.names()
    rows: list[dict[str, str]] = []
    split_rows: dict[str, list[dict[str, str]]] = {name: [] for name in split_names}
    split_counts = {name: 0 for name in split_names}
    missing_value_counts = {column: 0 for column in numeric_columns}
    seen_utc: set[str] = set()

    with config.dataset.raw_file.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        for row_index, row in enumerate(reader, start=1):
            parsed_utc = parse_timestamp(row[contract.utc_column])
            parsed_local = parse_timestamp(row[contract.local_column])
            split_name = _resolve_split(config, parsed_local)
            if split_name is None:
                continue

            utc_key = parsed_utc.isoformat()
            if utc_key in seen_utc:
                raise ValueError(f'Duplicate UTC timestamp found at row {row_index}: {utc_key}')
            seen_utc.add(utc_key)

            prepared_row: dict[str, str] = {
                contract.utc_column: parsed_utc.isoformat(),
                contract.local_column: parsed_local.isoformat(),
                SPLIT_COLUMN: split_name,
            }
            for column in numeric_columns:
                raw_value = row.get(column, '').strip()
                if raw_value == '':
                    missing_value_counts[column] += 1
                    prepared_row[column] = ''
                else:
                    prepared_row[column] = _format_number(_parse_float(raw_value, column, row_index))

            rows.append(prepared_row)
            split_rows[split_name].append(prepared_row)
            split_counts[split_name] += 1

    if not rows:
        raise ValueError('No rows fall inside the configured split windows.')

    _write_csv(modeling_table_path, output_columns, rows)
    for split_name, split_specific_rows in split_rows.items():
        _write_csv(split_dir / f'{split_name}.csv', output_columns, split_specific_rows)

    summary = {
        'prepared_at_utc': datetime.now(timezone.utc).isoformat(),
        'market': config.market.zone,
        'raw_file': str(config.dataset.raw_file),
        'modeling_table': str(modeling_table_path),
        'total_rows': len(rows),
        'split_row_counts': split_counts,
        'missing_value_counts': missing_value_counts,
        'columns': output_columns,
        'utc_min': rows[0][contract.utc_column],
        'utc_max': rows[-1][contract.utc_column],
        'local_min': rows[0][contract.local_column],
        'local_max': rows[-1][contract.local_column],
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

    return PreparedDatasetResult(
        modeling_table_path=modeling_table_path,
        split_dir=split_dir,
        summary_path=summary_path,
        total_rows=len(rows),
        split_counts=split_counts,
        missing_value_counts=missing_value_counts,
    )


def _resolve_split(config: ProjectConfig, local_timestamp: datetime) -> str | None:
    local_date = local_timestamp.date()
    for split_name, window in config.split.items():
        if window.start <= local_date <= window.end:
            return split_name
    return None


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _parse_float(raw_value: str, column: str, row_index: int) -> float:
    try:
        return float(raw_value)
    except ValueError as exc:
        raise ValueError(f'Invalid numeric value for {column} at row {row_index}: {raw_value}') from exc


def _format_number(value: float) -> str:
    return format(value, '.10g')
