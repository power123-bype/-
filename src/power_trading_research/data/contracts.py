from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from ..config import ProjectConfig


@dataclass(frozen=True)
class DatasetContract:
    required_columns: tuple[str, ...]
    utc_column: str
    local_column: str
    target_column: str
    frequency: timedelta


@dataclass(frozen=True)
class ValidationReport:
    ok: bool
    messages: tuple[str, ...]


def build_dataset_contract(config: ProjectConfig) -> DatasetContract:
    return DatasetContract(
        required_columns=config.dataset.required_columns,
        utc_column=config.dataset.utc_column,
        local_column=config.dataset.local_column,
        target_column=config.dataset.target_column,
        frequency=timedelta(hours=1),
    )


def inspect_csv_contract(csv_path: str | Path, contract: DatasetContract) -> ValidationReport:
    path = Path(csv_path)
    if not path.exists():
        return ValidationReport(False, (f"Missing dataset file: {path}",))

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        issues = list(_validate_required_columns(fieldnames, contract))

        previous_utc: datetime | None = None
        row_count = 0
        for row in reader:
            row_count += 1
            utc_value = row.get(contract.utc_column, "")
            local_value = row.get(contract.local_column, "")

            if not utc_value:
                issues.append(f"Row {row_count} is missing {contract.utc_column}.")
                continue

            try:
                parsed_utc = parse_timestamp(utc_value)
            except ValueError:
                issues.append(f"Row {row_count} has invalid UTC timestamp: {utc_value}")
                continue

            if previous_utc is not None and parsed_utc - previous_utc != contract.frequency:
                issues.append(
                    f"UTC timestamps are not continuous at row {row_count}: "
                    f"expected {previous_utc + contract.frequency}, got {parsed_utc}"
                )
            previous_utc = parsed_utc

            if not local_value:
                issues.append(f"Row {row_count} is missing {contract.local_column}.")
                continue

            try:
                parse_timestamp(local_value)
            except ValueError:
                issues.append(f"Row {row_count} has invalid local timestamp: {local_value}")

        if row_count == 0:
            issues.append("Dataset file has no data rows.")

    if issues:
        return ValidationReport(False, tuple(issues))
    return ValidationReport(True, (f"Validated {row_count} rows against the DK_1 hourly contract.",))


def parse_timestamp(value: str) -> datetime:
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"

    try:
        return datetime.fromisoformat(cleaned)
    except ValueError:
        pass

    known_formats = (
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S",
    )
    for fmt in known_formats:
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
    raise ValueError(cleaned)


def _validate_required_columns(fieldnames: tuple[str, ...], contract: DatasetContract) -> tuple[str, ...]:
    missing = [column for column in contract.required_columns if column not in fieldnames]
    return tuple(f"Missing required column: {column}" for column in missing)
