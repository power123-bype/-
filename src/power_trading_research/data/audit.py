from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import csv
import json

from ..config import ProjectConfig
from .contracts import parse_timestamp
from .entsoe import ENTSOE_COLUMNS, FINAL_DATA_COLUMNS, LOCAL_COLUMN, UTC_COLUMN, fetch_entsoe_standardized_rows
from .master import THESIS_COLUMNS, build_opsd_baseline_rows, summarize_rows
from .timezone_utils import local_midnight_to_utc

AUDIT_DIR_NAME = 'audit'
AUDIT_STANDARDIZED_FILE = 'entsoe_coverage_audit_2015_2025.csv'
AUDIT_REPORT_FILE = 'entsoe_coverage_report.json'
AUDIT_SUMMARY_FILE = 'entsoe_coverage_summary.md'
AUDIT_START_DATE = date(2015, 1, 1)
AUDIT_END_DATE = date(2025, 12, 31)
THESIS_CHAIN_MIN_NON_EMPTY_RATE = 0.99
FULL_REQUIRED_MIN_NON_EMPTY_RATE = 0.95
LONG_WINDOW_MIN_YEARS = 3


@dataclass(frozen=True)
class EntsoeCoverageAuditResult:
    standardized_path: Path
    report_path: Path
    summary_path: Path
    row_count: int
    overall_thesis_chain_pass: bool
    recommendation: str


def run_entsoe_coverage_audit(config: ProjectConfig) -> EntsoeCoverageAuditResult:
    start_utc, end_utc = build_audit_window(config)
    audit_dir = config.dataset.processed_dir / AUDIT_DIR_NAME
    audit_dir.mkdir(parents=True, exist_ok=True)

    entsoe_rows = fetch_entsoe_standardized_rows(config, start_utc, end_utc)
    opsd_rows = build_opsd_baseline_rows(config, start_utc, end_utc)

    standardized_path = audit_dir / AUDIT_STANDARDIZED_FILE
    _write_csv(standardized_path, ENTSOE_COLUMNS, entsoe_rows)

    report = build_entsoe_coverage_report(config, entsoe_rows, opsd_rows, standardized_path)
    report_path = audit_dir / AUDIT_REPORT_FILE
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')

    summary_path = audit_dir / AUDIT_SUMMARY_FILE
    summary_path.write_text(build_entsoe_coverage_summary(report), encoding='utf-8')

    return EntsoeCoverageAuditResult(
        standardized_path=standardized_path,
        report_path=report_path,
        summary_path=summary_path,
        row_count=len(entsoe_rows),
        overall_thesis_chain_pass=bool(report['overall_verdict']['thesis_chain_pass_2015_2025']),
        recommendation=str(report['overall_verdict']['recommendation']),
    )


def build_audit_window(config: ProjectConfig) -> tuple[datetime, datetime]:
    start_utc = local_midnight_to_utc(AUDIT_START_DATE, config.market.timezone)
    end_utc = local_midnight_to_utc(AUDIT_END_DATE + timedelta(days=1), config.market.timezone)
    return start_utc, end_utc


def build_entsoe_coverage_report(
    config: ProjectConfig,
    entsoe_rows: list[dict[str, str]],
    opsd_rows: list[dict[str, str]],
    standardized_path: Path,
) -> dict[str, object]:
    entsoe_summary = summarize_rows('entsoe_coverage_audit', entsoe_rows, config)
    opsd_summary = summarize_rows('opsd_baseline_overlap', opsd_rows, config)
    yearly_availability = build_yearly_availability(config, entsoe_rows)
    column_classification = build_column_classification(entsoe_summary)
    longest_window = find_longest_passing_window(yearly_availability)
    overall_verdict = build_overall_verdict(yearly_availability, longest_window)

    current_baseline_report = None
    if config.data_sources.comparison_report.exists():
        current_baseline_report = json.loads(config.data_sources.comparison_report.read_text(encoding='utf-8'))

    return {
        'market': config.market.zone,
        'area_eic': config.data_sources.entsoe.area_eic,
        'audit_window_local': {
            'start': AUDIT_START_DATE.isoformat(),
            'end': AUDIT_END_DATE.isoformat(),
        },
        'audit_window_utc': {
            'start': build_audit_window(config)[0].isoformat().replace('+00:00', 'Z'),
            'end_exclusive': build_audit_window(config)[1].isoformat().replace('+00:00', 'Z'),
        },
        'baseline_preserved': True,
        'current_baseline_artifacts': {
            'dataset_raw_file': str(config.dataset.raw_file),
            'source_comparison_report': str(config.data_sources.comparison_report),
            'current_comparison_report_exists': config.data_sources.comparison_report.exists(),
        },
        'output_files': {
            'entsoe_standardized_audit': str(standardized_path),
            'coverage_report': str(standardized_path.parent / AUDIT_REPORT_FILE),
            'coverage_summary': str(standardized_path.parent / AUDIT_SUMMARY_FILE),
        },
        'thresholds': {
            'thesis_chain_min_non_empty_rate': THESIS_CHAIN_MIN_NON_EMPTY_RATE,
            'full_required_min_non_empty_rate': FULL_REQUIRED_MIN_NON_EMPTY_RATE,
            'long_window_min_years': LONG_WINDOW_MIN_YEARS,
        },
        'audited_columns': list(FINAL_DATA_COLUMNS),
        'thesis_chain_columns': list(THESIS_COLUMNS),
        'required_columns_for_full_check': list(config.dataset.required_columns),
        'entsoe_summary': entsoe_summary,
        'opsd_baseline_overlap_summary': opsd_summary,
        'yearly_availability': yearly_availability,
        'column_classification': column_classification,
        'comparison_layers': {
            'thesis_chain_comparison': build_column_comparison(opsd_summary, entsoe_summary, THESIS_COLUMNS),
            'full_required_column_comparison': build_column_comparison(
                opsd_summary,
                entsoe_summary,
                tuple(column for column in config.dataset.required_columns if column not in (UTC_COLUMN, LOCAL_COLUMN)),
            ),
        },
        'current_baseline_snapshot': current_baseline_report,
        'longest_passing_thesis_chain_window': longest_window,
        'overall_verdict': overall_verdict,
    }


def build_yearly_availability(config: ProjectConfig, rows: list[dict[str, str]]) -> dict[str, dict[str, object]]:
    yearly: dict[str, dict[str, object]] = {}
    for year in range(AUDIT_START_DATE.year, AUDIT_END_DATE.year + 1):
        year_rows = [row for row in rows if parse_timestamp(row[LOCAL_COLUMN]).year == year]
        year_summary = summarize_rows(f'entsoe_{year}', year_rows, config)
        expected_row_count = expected_hour_count_for_local_year(year, config)
        thesis_chain_pass = evaluate_thesis_chain_pass(year_summary, expected_row_count)
        full_required_pass = evaluate_full_required_pass(year_summary, expected_row_count, config)
        year_summary['expected_row_count'] = expected_row_count
        year_summary['thesis_chain_pass'] = thesis_chain_pass
        year_summary['full_required_pass'] = full_required_pass
        yearly[str(year)] = year_summary
    return yearly


def expected_hour_count_for_local_year(year: int, config: ProjectConfig) -> int:
    start_utc = local_midnight_to_utc(date(year, 1, 1), config.market.timezone)
    end_utc = local_midnight_to_utc(date(year + 1, 1, 1), config.market.timezone)
    return int((end_utc - start_utc).total_seconds() // 3600)


def evaluate_thesis_chain_pass(year_summary: dict[str, object], expected_row_count: int) -> bool:
    if year_summary['row_count'] != expected_row_count:
        return False
    if year_summary['continuity_break_count'] != 0:
        return False
    rates = year_summary['non_empty_rates']
    return all(rates.get(column, 0.0) >= THESIS_CHAIN_MIN_NON_EMPTY_RATE for column in THESIS_COLUMNS)


def evaluate_full_required_pass(year_summary: dict[str, object], expected_row_count: int, config: ProjectConfig) -> bool:
    if year_summary['row_count'] != expected_row_count:
        return False
    if year_summary['continuity_break_count'] != 0:
        return False
    rates = year_summary['non_empty_rates']
    data_columns = [column for column in config.dataset.required_columns if column not in (UTC_COLUMN, LOCAL_COLUMN)]
    return all(rates.get(column, 0.0) >= FULL_REQUIRED_MIN_NON_EMPTY_RATE for column in data_columns)


def build_column_classification(entsoe_summary: dict[str, object]) -> dict[str, dict[str, object]]:
    classifications: dict[str, dict[str, object]] = {}
    row_count = int(entsoe_summary.get('row_count', 0) or 0)
    non_empty_rates = entsoe_summary.get('non_empty_rates', {})
    non_empty_counts = entsoe_summary.get('non_empty_counts', {})
    for column in FINAL_DATA_COLUMNS:
        rate = float(non_empty_rates.get(column, 0.0) or 0.0)
        count = int(non_empty_counts.get(column, 0) or 0)
        classifications[column] = {
            'status': classify_column_status(rate, count),
            'non_empty_rate': rate,
            'non_empty_count': count,
            'missing_count': row_count - count,
        }
    return classifications


def classify_column_status(rate: float, count: int) -> str:
    if count == 0 or rate < 0.90:
        return 'not_sufficient_for_thesis_use'
    if rate < 0.99:
        return 'usable_with_gaps'
    return 'fully_usable'


def build_column_comparison(
    opsd_summary: dict[str, object],
    entsoe_summary: dict[str, object],
    columns: tuple[str, ...],
) -> dict[str, dict[str, object]]:
    opsd_counts = opsd_summary.get('non_empty_counts', {})
    opsd_rates = opsd_summary.get('non_empty_rates', {})
    entsoe_counts = entsoe_summary.get('non_empty_counts', {})
    entsoe_rates = entsoe_summary.get('non_empty_rates', {})
    comparison: dict[str, dict[str, object]] = {}
    for column in columns:
        opsd_count = int(opsd_counts.get(column, 0) or 0)
        entsoe_count = int(entsoe_counts.get(column, 0) or 0)
        opsd_rate = float(opsd_rates.get(column, 0.0) or 0.0)
        entsoe_rate = float(entsoe_rates.get(column, 0.0) or 0.0)
        comparison[column] = {
            'opsd_non_empty_count': opsd_count,
            'opsd_non_empty_rate': opsd_rate,
            'entsoe_non_empty_count': entsoe_count,
            'entsoe_non_empty_rate': entsoe_rate,
            'comparison_verdict': compare_column_coverage(opsd_count, opsd_rate, entsoe_count, entsoe_rate),
        }
    return comparison


def compare_column_coverage(opsd_count: int, opsd_rate: float, entsoe_count: int, entsoe_rate: float) -> str:
    if entsoe_count == 0:
        return 'entsoe_missing'
    if opsd_count == 0:
        return 'entsoe_adds_missing_capability'
    if entsoe_rate > opsd_rate:
        return 'entsoe_improves_coverage'
    if entsoe_rate == opsd_rate:
        return 'coverage_equal'
    return 'entsoe_has_more_gaps_than_opsd'


def find_longest_passing_window(yearly_availability: dict[str, dict[str, object]]) -> dict[str, object]:
    best_start: int | None = None
    best_end: int | None = None
    current_start: int | None = None
    previous_year: int | None = None

    for year_text, summary in sorted(yearly_availability.items(), key=lambda item: int(item[0])):
        year = int(year_text)
        passes = bool(summary['thesis_chain_pass'])
        if passes:
            if current_start is None or previous_year is None or year != previous_year + 1:
                current_start = year
            previous_year = year
            if best_start is None or (year - current_start) > (best_end - best_start):
                best_start = current_start
                best_end = year
        else:
            current_start = None
            previous_year = None

    if best_start is None or best_end is None:
        return {
            'exists': False,
            'start_year': None,
            'end_year': None,
            'year_count': 0,
            'meets_long_window_threshold': False,
        }

    year_count = best_end - best_start + 1
    return {
        'exists': True,
        'start_year': best_start,
        'end_year': best_end,
        'year_count': year_count,
        'meets_long_window_threshold': year_count >= LONG_WINDOW_MIN_YEARS,
    }


def build_overall_verdict(
    yearly_availability: dict[str, dict[str, object]],
    longest_window: dict[str, object],
) -> dict[str, object]:
    thesis_chain_pass = all(bool(summary['thesis_chain_pass']) for summary in yearly_availability.values())
    full_required_pass = all(bool(summary['full_required_pass']) for summary in yearly_availability.values())

    if thesis_chain_pass:
        recommendation = 'recommend_future_extended_experiment_branch_2015_2025'
        rationale = 'ENTSO-E alone satisfies the thesis-chain columns for every audited year.'
    elif bool(longest_window['meets_long_window_threshold']):
        recommendation = 'recommend_longest_passing_subwindow_for_future_extension'
        rationale = (
            'ENTSO-E does not pass the full 2015-2025 thesis-chain audit, '
            'but it does support a long contiguous passing sub-window.'
        )
    else:
        recommendation = 'keep_current_2015_2020H1_baseline_as_main_thesis_dataset'
        rationale = 'ENTSO-E does not provide a long enough contiguous passing window for a safe mainline replacement.'

    return {
        'thesis_chain_pass_2015_2025': thesis_chain_pass,
        'full_required_pass_2015_2025': full_required_pass,
        'recommendation': recommendation,
        'rationale': rationale,
    }


def build_entsoe_coverage_summary(report: dict[str, object]) -> str:
    entsoe_summary = report['entsoe_summary']
    overall_verdict = report['overall_verdict']
    longest_window = report['longest_passing_thesis_chain_window']
    column_classification = report['column_classification']
    yearly_availability = report['yearly_availability']

    column_lines = []
    for column, summary in column_classification.items():
        column_lines.append(
            f"- `{column}`: {summary['status']} (non_empty_rate={summary['non_empty_rate']:.6f}, missing_count={summary['missing_count']})"
        )

    yearly_lines = []
    for year, summary in yearly_availability.items():
        yearly_lines.append(
            f"- `{year}`: thesis_chain_pass={summary['thesis_chain_pass']}, full_required_pass={summary['full_required_pass']}, row_count={summary['row_count']}, expected_row_count={summary['expected_row_count']}, continuity_break_count={summary['continuity_break_count']}"
        )

    if longest_window['exists']:
        longest_window_text = (
            f"{longest_window['start_year']} to {longest_window['end_year']} "
            f"({longest_window['year_count']} years)"
        )
    else:
        longest_window_text = 'none'

    return f"""# ENTSO-E Coverage Audit Summary

## Audit Goal
- Determine whether ENTSO-E alone can provide the thesis-required DK1 columns for 2015-01-01 through 2025-12-31.
- Preserve the current OPSD-plus-ENTSO-E baseline results without changing the existing master dataset or experimental outputs.

## Overall Result
- Audited row count: {entsoe_summary['row_count']}
- Returned UTC range: {entsoe_summary['start_utc']} to {entsoe_summary['end_utc']}
- Continuity break count: {entsoe_summary['continuity_break_count']}
- Thesis-chain pass for 2015-2025: {overall_verdict['thesis_chain_pass_2015_2025']}
- Full-required-column pass for 2015-2025: {overall_verdict['full_required_pass_2015_2025']}
- Recommendation: `{overall_verdict['recommendation']}`
- Longest passing thesis-chain sub-window: {longest_window_text}

## Column Classification
{chr(10).join(column_lines)}

## Yearly Verdicts
{chr(10).join(yearly_lines)}

## Thresholds
- fully usable: non_empty_rate >= 0.99
- usable with gaps: 0.90 <= non_empty_rate < 0.99
- not sufficient for thesis use: non_empty_rate < 0.90 or no data
"""


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
