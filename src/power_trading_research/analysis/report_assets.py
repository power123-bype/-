from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..backtest.pipeline import (
    BATTERY_SENSITIVITY_FILE,
    DAILY_RESULTS_FILE,
    HOURLY_DISPATCH_FILE,
    RISK_SENSITIVITY_FILE,
    STRATEGY_SUMMARY_FILE,
)
from ..config import ProjectConfig
from ..degradation import resolve_degradation_spec
from ..forecast import build_forecast_layouts
from ..viz.manifest import build_figure_paths
from .stress_diagnosis import (
    STRESS_TEST_DIAGNOSIS_NOTE_NAME,
    build_stress_test_diagnosis_note,
)

TABLE_ASSETS = (
    "forecast_metrics_summary.csv",
    "forecast_ablation_summary.csv",
    "forecast_metric_profit_ranking_summary.csv",
    "strategy_backtest_summary.csv",
    "deployable_strategy_summary.csv",
    "strategy_regime_summary.csv",
    "low_price_utilization_summary.csv",
    "oracle_gap_decomposition.csv",
    "profit_delta_by_regime.csv",
    "trade_concentration_summary.csv",
    "deployable_regime_parameter_summary.csv",
    "risk_sensitivity_summary.csv",
    "battery_sensitivity_summary.csv",
)

NOTE_ASSETS = (
    "thesis_outline.md",
    "defense_storyline.md",
    "chapter_notes.md",
    STRESS_TEST_DIAGNOSIS_NOTE_NAME,
)

BACKTEST_SUMMARY_NAME = "backtest_summary.json"
REPORT_SUMMARY_FILE = "report_assets_summary.json"
SPLIT_LABELS = {
    "train": "Train",
    "validation": "Validation",
    "test": "Normal test",
    "stress_test": "Stress test",
}


@dataclass(frozen=True)
class ReportAssetManifest:
    figure_files: tuple[Path, ...]
    table_files: tuple[Path, ...]
    note_files: tuple[Path, ...]


@dataclass(frozen=True)
class ReportAssetBuildResult:
    manifest: ReportAssetManifest
    summary_path: Path
    table_row_counts: dict[str, int]
    note_files: tuple[Path, ...]


def build_report_asset_manifest(config: ProjectConfig) -> ReportAssetManifest:
    figure_files = build_figure_paths(config.paths.figures_dir)
    table_files = tuple(config.paths.tables_dir / name for name in TABLE_ASSETS)
    note_files = tuple(config.paths.notes_dir / name for name in NOTE_ASSETS)
    return ReportAssetManifest(
        figure_files=figure_files,
        table_files=table_files,
        note_files=note_files,
    )


def generate_report_assets(config: ProjectConfig) -> ReportAssetBuildResult:
    manifest = build_report_asset_manifest(config)
    config.paths.figures_dir.mkdir(parents=True, exist_ok=True)
    config.paths.tables_dir.mkdir(parents=True, exist_ok=True)
    config.paths.notes_dir.mkdir(parents=True, exist_ok=True)

    table_map = {path.name: path for path in manifest.table_files}
    forecast_rows = _build_forecast_metrics_rows(config)
    forecast_ablation_rows = _build_forecast_ablation_rows(forecast_rows)
    forecast_metric_profit_rows = _build_forecast_metric_profit_rows(forecast_rows)
    backtest_summary = _read_json(config.backtest.output_dir / BACKTEST_SUMMARY_NAME)
    strategy_rows = _build_backtest_table(config.backtest.output_dir / STRATEGY_SUMMARY_FILE, config.market.zone)
    strategy_regime_rows = _build_strategy_regime_rows(config.backtest.output_dir / DAILY_RESULTS_FILE, config.market.zone)
    deployable_rows = _build_deployable_strategy_rows(config, strategy_rows)
    low_price_utilization_rows = _build_low_price_utilization_rows(config, strategy_rows)
    profit_delta_by_regime_rows = _build_profit_delta_by_regime_rows(
        config.backtest.output_dir / DAILY_RESULTS_FILE,
        backtest_summary,
        config.market.zone,
    )
    trade_concentration_rows = _build_trade_concentration_rows(
        config.backtest.output_dir / DAILY_RESULTS_FILE,
        backtest_summary,
        config.market.zone,
    )
    deployable_regime_parameter_rows = _build_deployable_regime_parameter_rows(
        config.backtest.output_dir / DAILY_RESULTS_FILE,
        backtest_summary,
        config.market.zone,
    )
    risk_rows = _build_backtest_table(config.backtest.output_dir / RISK_SENSITIVITY_FILE, config.market.zone)
    battery_rows = _build_backtest_table(config.backtest.output_dir / BATTERY_SENSITIVITY_FILE, config.market.zone)
    source_comparison = _read_optional_json(config.data_sources.comparison_report)

    _write_csv(table_map["forecast_metrics_summary.csv"], _fieldnames(forecast_rows), forecast_rows)
    _write_csv(table_map["forecast_ablation_summary.csv"], _fieldnames(forecast_ablation_rows), forecast_ablation_rows)
    _write_csv(table_map["forecast_metric_profit_ranking_summary.csv"], _fieldnames(forecast_metric_profit_rows), forecast_metric_profit_rows)
    _write_csv(table_map["strategy_backtest_summary.csv"], _fieldnames(strategy_rows), strategy_rows)
    _write_csv(table_map["deployable_strategy_summary.csv"], _fieldnames(deployable_rows), deployable_rows)
    _write_csv(table_map["strategy_regime_summary.csv"], _fieldnames(strategy_regime_rows), strategy_regime_rows)
    _write_csv(table_map["low_price_utilization_summary.csv"], _fieldnames(low_price_utilization_rows), low_price_utilization_rows)
    _write_csv(table_map["profit_delta_by_regime.csv"], _fieldnames(profit_delta_by_regime_rows), profit_delta_by_regime_rows)
    _write_csv(table_map["trade_concentration_summary.csv"], _fieldnames(trade_concentration_rows), trade_concentration_rows)
    _write_csv(table_map["deployable_regime_parameter_summary.csv"], _fieldnames(deployable_regime_parameter_rows), deployable_regime_parameter_rows)
    _write_csv(table_map["risk_sensitivity_summary.csv"], _fieldnames(risk_rows), risk_rows)
    _write_csv(table_map["battery_sensitivity_summary.csv"], _fieldnames(battery_rows), battery_rows)

    oracle_gap_rows = _build_oracle_gap_rows(backtest_summary, config.market.zone)
    _write_csv(table_map["oracle_gap_decomposition.csv"], _fieldnames(oracle_gap_rows), oracle_gap_rows)
    robustness_summary = _read_optional_json(config.dataset.processed_dir / "robustness" / "rolling_robustness_summary.json")
    note_payloads = _build_note_payloads(
        config=config,
        manifest=manifest,
        forecast_rows=forecast_rows,
        strategy_rows=strategy_rows,
        deployable_rows=deployable_rows,
        strategy_regime_rows=strategy_regime_rows,
        low_price_utilization_rows=low_price_utilization_rows,
        profit_delta_by_regime_rows=profit_delta_by_regime_rows,
        trade_concentration_rows=trade_concentration_rows,
        deployable_regime_parameter_rows=deployable_regime_parameter_rows,
        risk_rows=risk_rows,
        battery_rows=battery_rows,
        backtest_summary=backtest_summary,
        robustness_summary=robustness_summary,
        source_comparison=source_comparison,
    )
    for path, content_text in note_payloads.items():
        path.write_text(content_text, encoding="utf-8")

    summary_path = config.paths.tables_dir.parent / REPORT_SUMMARY_FILE
    summary_payload = {
        "market": config.market.zone,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "table_files": {name: str(path) for name, path in table_map.items()},
        "note_files": [str(path) for path in manifest.note_files],
        "planned_figure_files": [str(path) for path in manifest.figure_files],
        "table_row_counts": {
            "forecast_metrics_summary.csv": len(forecast_rows),
            "forecast_ablation_summary.csv": len(forecast_ablation_rows),
            "forecast_metric_profit_ranking_summary.csv": len(forecast_metric_profit_rows),
            "strategy_backtest_summary.csv": len(strategy_rows),
            "deployable_strategy_summary.csv": len(deployable_rows),
            "strategy_regime_summary.csv": len(strategy_regime_rows),
            "low_price_utilization_summary.csv": len(low_price_utilization_rows),
            "oracle_gap_decomposition.csv": len(oracle_gap_rows),
            "profit_delta_by_regime.csv": len(profit_delta_by_regime_rows),
            "trade_concentration_summary.csv": len(trade_concentration_rows),
            "deployable_regime_parameter_summary.csv": len(deployable_regime_parameter_rows),
            "risk_sensitivity_summary.csv": len(risk_rows),
            "battery_sensitivity_summary.csv": len(battery_rows),
        },
        "best_validation_forecast_model": _best_forecast_row(forecast_rows, split="validation", metric="net_profit_after_degradation", higher_is_better=True),
        "best_test_forecast_model": _best_forecast_row(forecast_rows, split="test", metric="mae"),
        "best_stress_test_forecast_model": _best_forecast_row(forecast_rows, split="stress_test", metric="mae"),
        "best_test_strategy": _best_strategy_row(strategy_rows, split="test"),
        "best_test_deployable_strategy": _best_strategy_row(
            strategy_rows,
            split="test",
            exclude_oracle=True,
            deployable_only=True,
            deployable_ids=config.backtest.deployable_strategy_ids,
        ),
        "best_stress_test_strategy": _best_strategy_row(strategy_rows, split="stress_test"),
        "best_stress_test_deployable_strategy": _best_strategy_row(
            strategy_rows,
            split="stress_test",
            exclude_oracle=True,
            deployable_only=True,
            deployable_ids=config.backtest.deployable_strategy_ids,
        ),
        "data_source_summary": _build_source_summary(source_comparison),
        "backtest_summary": backtest_summary,
        "robustness_summary": robustness_summary,
        "oracle_gap_decomposition": oracle_gap_rows,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return ReportAssetBuildResult(
        manifest=manifest,
        summary_path=summary_path,
        table_row_counts=summary_payload["table_row_counts"],
        note_files=manifest.note_files,
    )


def _build_forecast_metrics_rows(config: ProjectConfig) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for layout in build_forecast_layouts(config):
        if not layout.metrics_file.exists():
            raise FileNotFoundError(f"Missing forecast metrics file: {layout.metrics_file}")
        payload = _read_json(layout.metrics_file)
        for split_name, metrics in payload.get("split_metrics", {}).items():
            rows.append(
                {
                    "market": config.market.zone,
                    "model_id": payload.get("model_id", layout.model_id),
                    "backend": payload.get("backend", ""),
                    "split": split_name,
                    "row_count": _format_nullable(metrics.get("row_count")),
                    "mae": _format_nullable(metrics.get("mae")),
                    "rmse": _format_nullable(metrics.get("rmse")),
                    "smape": _format_nullable(metrics.get("smape")),
                    "pinball_loss": _format_nullable(metrics.get("pinball_loss")),
                    "weighted_quantile_loss": _format_nullable(metrics.get("weighted_quantile_loss")),
                    "prediction_interval_coverage": _format_nullable(metrics.get("prediction_interval_coverage")),
                    "coverage_80": _format_nullable(metrics.get("coverage_80")),
                    "coverage_90": _format_nullable(metrics.get("coverage_90")),
                    "interval_width_mean": _format_nullable(metrics.get("interval_width_mean")),
                    "net_profit_after_degradation": _format_nullable(metrics.get("net_profit_after_degradation")),
                    "profit_proxy_max_drawdown": _format_nullable(metrics.get("profit_proxy_max_drawdown")),
                    "profit_per_traded_mwh": _format_nullable(metrics.get("profit_per_traded_mwh")),
                    "daily_top1_hit_rate": _format_nullable(metrics.get("daily_top1_hit_rate")),
                    "daily_bottom1_hit_rate": _format_nullable(metrics.get("daily_bottom1_hit_rate")),
                    "daily_top3_hit_rate": _format_nullable(metrics.get("daily_top3_hit_rate")),
                    "daily_bottom3_hit_rate": _format_nullable(metrics.get("daily_bottom3_hit_rate")),
                    "daily_spread_mae": _format_nullable(metrics.get("daily_spread_mae")),
                    "daily_spread_sign_accuracy": _format_nullable(metrics.get("daily_spread_sign_accuracy")),
                    "daily_spread_capture_ratio": _format_nullable(metrics.get("daily_spread_capture_ratio")),
                    "daily_rank_corr_mean": _format_nullable(metrics.get("daily_rank_corr_mean")),
                    "positive_spike_precision": _format_nullable(metrics.get("positive_spike_precision")),
                    "positive_spike_recall": _format_nullable(metrics.get("positive_spike_recall")),
                    "negative_spike_precision": _format_nullable(metrics.get("negative_spike_precision")),
                    "negative_spike_recall": _format_nullable(metrics.get("negative_spike_recall")),
                    "negative_price_precision": _format_nullable(metrics.get("negative_price_precision")),
                    "negative_price_recall": _format_nullable(metrics.get("negative_price_recall")),
                    "negative_price_f1": _format_nullable(metrics.get("negative_price_f1")),
                    "low_price_precision": _format_nullable(metrics.get("low_price_precision")),
                    "low_price_recall": _format_nullable(metrics.get("low_price_recall")),
                    "low_price_f1": _format_nullable(metrics.get("low_price_f1")),
                    "negative_price_hour_share": _format_nullable(metrics.get("negative_price_hour_share")),
                    "low_price_hour_share": _format_nullable(metrics.get("low_price_hour_share")),
                    "profitable_cycle_precision": _format_nullable(metrics.get("profitable_cycle_precision")),
                    "profitable_cycle_recall": _format_nullable(metrics.get("profitable_cycle_recall")),
                    "profitable_cycle_f1": _format_nullable(metrics.get("profitable_cycle_f1")),
                    "profitable_sell_precision": _format_nullable(metrics.get("profitable_sell_precision")),
                    "profitable_sell_recall": _format_nullable(metrics.get("profitable_sell_recall")),
                    "profitable_sell_f1": _format_nullable(metrics.get("profitable_sell_f1")),
                }
            )
    return sorted(rows, key=lambda row: (row["split"], row["model_id"]))


def _build_forecast_ablation_rows(forecast_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    baseline_by_split = {
        row["split"]: row
        for row in forecast_rows
        if row["model_id"] == "naive_24h"
    }
    ablation_rows: list[dict[str, str]] = []
    for row in forecast_rows:
        baseline = baseline_by_split.get(row["split"])
        baseline_mae = _to_float(baseline.get("mae")) if baseline else None
        baseline_rmse = _to_float(baseline.get("rmse")) if baseline else None
        row_mae = _to_float(row.get("mae"))
        row_rmse = _to_float(row.get("rmse"))
        ablation_rows.append(
            {
                "market": row["market"],
                "split": row["split"],
                "model_id": row["model_id"],
                "reference_model": "naive_24h",
                "mae": row["mae"],
                "rmse": row["rmse"],
                "delta_mae_vs_naive_24h": _format_nullable(
                    None if row_mae is None or baseline_mae is None else row_mae - baseline_mae
                ),
                "delta_rmse_vs_naive_24h": _format_nullable(
                    None if row_rmse is None or baseline_rmse is None else row_rmse - baseline_rmse
                ),
                "improves_over_naive_24h": "" if row_mae is None or baseline_mae is None else (
                    "yes" if row_mae < baseline_mae else "no"
                ),
            }
        )
    return sorted(ablation_rows, key=lambda row: (row["split"], row["model_id"]))


def _build_forecast_metric_profit_rows(forecast_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in forecast_rows:
        grouped.setdefault(row['split'], []).append(row)

    ranked_rows: list[dict[str, str]] = []
    for split_name, split_rows in grouped.items():
        mae_rank = _rank_rows(split_rows, 'mae', higher_is_better=False)
        profit_rank = _rank_rows(split_rows, 'net_profit_after_degradation', higher_is_better=True)
        spread_rank = _rank_rows(split_rows, 'daily_rank_corr_mean', higher_is_better=True)
        for row in split_rows:
            ranked_rows.append(
                {
                    'market': row['market'],
                    'split': split_name,
                    'model_id': row['model_id'],
                    'mae': row.get('mae', ''),
                    'net_profit_after_degradation': row.get('net_profit_after_degradation', ''),
                    'daily_rank_corr_mean': row.get('daily_rank_corr_mean', ''),
                    'mae_rank': str(mae_rank.get(row['model_id'], '')),
                    'profit_rank': str(profit_rank.get(row['model_id'], '')),
                    'daily_rank_corr_rank': str(spread_rank.get(row['model_id'], '')),
                }
            )
    return sorted(ranked_rows, key=lambda row: (row['split'], row['profit_rank'], row['model_id']))


def _build_backtest_table(path: Path, market: str) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing backtest artifact: {path}")
    rows = _read_csv(path)
    for row in rows:
        row.setdefault("market", market)
    return rows


def _build_strategy_regime_rows(path: Path, market: str) -> list[dict[str, str]]:
    daily_rows = _read_csv(path)
    if not daily_rows:
        return []

    expanded_rows: list[dict[str, str]] = []
    for row in daily_rows:
        expanded_rows.append(dict(row, regime_bucket='overall'))

    summarized = _summarize_backtest_rows(
        expanded_rows,
        group_keys=(
            'split',
            'strategy_id',
            'parameter_name',
            'parameter_value',
            'price_band_margin_eur_per_mwh',
            'charge_opportunity_score_gate',
            'sell_opportunity_score_gate',
            'dispatch_power_scale',
            'max_inventory_days',
            'regime_bucket',
            'regime_parameter_source',
        ),
    )
    for row in summarized:
        row.setdefault('market', market)
    return summarized


def _build_oracle_gap_rows(backtest_summary: dict[str, object], market: str) -> list[dict[str, str]]:
    payload = backtest_summary.get('oracle_gap_decomposition', {})
    if not isinstance(payload, dict):
        return []
    rows: list[dict[str, str]] = []
    for split_name, split_payload in payload.items():
        if not isinstance(split_payload, dict):
            continue
        row = {'market': market, 'split': split_name}
        for key, value in split_payload.items():
            row[key] = _format_nullable(value) if isinstance(value, (float, int)) else str(value)
        rows.append(row)
    return rows


def _build_deployable_strategy_rows(
    config: ProjectConfig,
    strategy_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    backtest_summary = _read_json(config.backtest.output_dir / BACKTEST_SUMMARY_NAME)
    selected_strategy = str(backtest_summary.get('selected_deployable_strategy', ''))
    selected_parameter = backtest_summary.get('selected_parameter', {})
    parameter_name = selected_parameter.get('parameter_name', '') if isinstance(selected_parameter, dict) else ''
    parameter_value = selected_parameter.get('parameter_value', '') if isinstance(selected_parameter, dict) else ''
    return [
        row for row in strategy_rows
        if _row_matches_selected_parameter(row, selected_strategy, selected_parameter, parameter_name, parameter_value)
    ]


def _row_matches_selected_parameter(
    row: dict[str, str],
    selected_strategy: str,
    selected_parameter: dict[str, object] | object,
    parameter_name: object,
    parameter_value: object,
) -> bool:
    if row.get('strategy_id') != selected_strategy:
        return False
    if row.get('parameter_name', '') != str(parameter_name):
        return False
    if row.get('parameter_value', '') != str(parameter_value):
        return False
    if not isinstance(selected_parameter, dict):
        return True
    for field_name in (
        'price_band_margin_eur_per_mwh',
        'charge_opportunity_score_gate',
        'sell_opportunity_score_gate',
        'dispatch_power_scale',
        'max_inventory_days',
    ):
        selected_value = selected_parameter.get(field_name)
        if selected_value in (None, ''):
            continue
        if str(row.get(field_name, '')) != str(selected_value):
            return False
    return True


def _build_low_price_utilization_rows(
    config: ProjectConfig,
    strategy_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for row in strategy_rows:
        if row.get('split') not in {'test', 'stress_test'}:
            continue
        if row.get('strategy_id') not in config.backtest.deployable_strategy_ids:
            continue
        rows.append(
            {
                'market': row.get('market', config.market.zone),
                'split': row.get('split', ''),
                'strategy_id': row.get('strategy_id', ''),
                'parameter_name': row.get('parameter_name', ''),
                'parameter_value': row.get('parameter_value', ''),
                'price_band_margin_eur_per_mwh': row.get('price_band_margin_eur_per_mwh', ''),
                'opportunity_score_gate': row.get('opportunity_score_gate', ''),
                'charge_opportunity_score_gate': row.get('charge_opportunity_score_gate', ''),
                'sell_opportunity_score_gate': row.get('sell_opportunity_score_gate', ''),
                'dispatch_power_scale': row.get('dispatch_power_scale', ''),
                'max_inventory_days': row.get('max_inventory_days', ''),
                'regime_parameter_source': row.get('regime_parameter_source', ''),
                'net_profit_after_degradation': row.get('net_profit_after_degradation', ''),
                'charged_hours_actual_lt_0': row.get('charged_hours_actual_lt_0', ''),
                'charged_hours_actual_le_5': row.get('charged_hours_actual_le_5', ''),
                'charged_energy_actual_lt_0_mwh': row.get('charged_energy_actual_lt_0_mwh', ''),
                'charged_energy_actual_le_5_mwh': row.get('charged_energy_actual_le_5_mwh', ''),
                'missed_negative_price_hours': row.get('missed_negative_price_hours', ''),
                'missed_low_price_hours': row.get('missed_low_price_hours', ''),
                'false_charge_hours_gt_10': row.get('false_charge_hours_gt_10', ''),
                'negative_price_utilization': row.get('negative_price_utilization', ''),
                'low_price_utilization': row.get('low_price_utilization', ''),
                'profit_per_low_price_charge_mwh': row.get('profit_per_low_price_charge_mwh', ''),
            }
        )
    return sorted(rows, key=lambda item: (item['split'], item['strategy_id'], item['parameter_value']))


def _build_profit_delta_by_regime_rows(
    daily_results_path: Path,
    backtest_summary: dict[str, object],
    market: str,
) -> list[dict[str, str]]:
    daily_rows = _read_csv(daily_results_path)
    if not daily_rows:
        return []
    selected_strategy = str(backtest_summary.get('selected_deployable_strategy', ''))
    selected_parameter = backtest_summary.get('selected_parameter', {})
    parameter_name = selected_parameter.get('parameter_name', '') if isinstance(selected_parameter, dict) else ''
    parameter_value = selected_parameter.get('parameter_value', '') if isinstance(selected_parameter, dict) else ''
    selected_rows = [
        row for row in daily_rows
        if _row_matches_selected_parameter(row, selected_strategy, selected_parameter, parameter_name, parameter_value)
    ]
    benchmark_ids = ('spread_threshold', 'point_forecast')
    rows: list[dict[str, str]] = []
    for benchmark_id in benchmark_ids:
        benchmark_by_key = {
            (row.get('split', ''), row.get('date', '')): row
            for row in daily_rows
            if row.get('strategy_id') == benchmark_id
        }
        grouped: dict[tuple[str, str], list[float]] = {}
        for row in selected_rows:
            key = (row.get('split', ''), row.get('date', ''))
            benchmark_row = benchmark_by_key.get(key)
            if benchmark_row is None:
                continue
            regime_bucket = row.get('regime_bucket', 'normal')
            selected_profit = _to_float(row.get('net_profit_after_degradation')) or 0.0
            benchmark_profit = _to_float(benchmark_row.get('net_profit_after_degradation')) or 0.0
            grouped.setdefault((row.get('split', ''), regime_bucket), []).append(selected_profit - benchmark_profit)
        for (split_name, regime_bucket), deltas in grouped.items():
            rows.append(
                {
                    'market': market,
                    'split': split_name,
                    'selected_strategy_id': selected_strategy,
                    'benchmark_strategy_id': benchmark_id,
                    'regime_bucket': regime_bucket,
                    'day_count': str(len(deltas)),
                    'nonzero_day_count': str(sum(1 for value in deltas if abs(value) > 1e-12)),
                    'mean_daily_delta': _format_nullable(sum(deltas) / len(deltas) if deltas else 0.0),
                    'total_profit_delta': _format_nullable(sum(deltas)),
                    'positive_days': str(sum(1 for value in deltas if value > 0.0)),
                    'negative_days': str(sum(1 for value in deltas if value < 0.0)),
                }
            )
    return sorted(rows, key=lambda item: (item['split'], item['benchmark_strategy_id'], item['regime_bucket']))


def _build_trade_concentration_rows(
    daily_results_path: Path,
    backtest_summary: dict[str, object],
    market: str,
) -> list[dict[str, str]]:
    daily_rows = _read_csv(daily_results_path)
    if not daily_rows:
        return []
    selected_strategy = str(backtest_summary.get('selected_deployable_strategy', ''))
    selected_parameter = backtest_summary.get('selected_parameter', {})
    parameter_name = selected_parameter.get('parameter_name', '') if isinstance(selected_parameter, dict) else ''
    parameter_value = selected_parameter.get('parameter_value', '') if isinstance(selected_parameter, dict) else ''
    selected_rows = [
        row for row in daily_rows
        if _row_matches_selected_parameter(row, selected_strategy, selected_parameter, parameter_name, parameter_value)
    ]
    rows: list[dict[str, str]] = []
    for benchmark_id in ('spread_threshold', 'point_forecast'):
        benchmark_by_key = {
            (row.get('split', ''), row.get('date', '')): row
            for row in daily_rows
            if row.get('strategy_id') == benchmark_id
        }
        grouped: dict[str, list[float]] = {}
        for row in selected_rows:
            key = (row.get('split', ''), row.get('date', ''))
            benchmark_row = benchmark_by_key.get(key)
            if benchmark_row is None:
                continue
            selected_profit = _to_float(row.get('net_profit_after_degradation')) or 0.0
            benchmark_profit = _to_float(benchmark_row.get('net_profit_after_degradation')) or 0.0
            grouped.setdefault(row.get('split', ''), []).append(selected_profit - benchmark_profit)
        for split_name, deltas in grouped.items():
            positive_deltas = sorted((value for value in deltas if value > 0.0), reverse=True)
            total_positive = sum(positive_deltas)
            rows.append(
                {
                    'market': market,
                    'split': split_name,
                    'selected_strategy_id': selected_strategy,
                    'benchmark_strategy_id': benchmark_id,
                    'nonzero_day_count': str(sum(1 for value in deltas if abs(value) > 1e-12)),
                    'top_1_day_profit_share': _format_nullable(_top_k_profit_share(positive_deltas, total_positive, 1)),
                    'top_3_day_profit_share': _format_nullable(_top_k_profit_share(positive_deltas, total_positive, 3)),
                    'top_5_day_profit_share': _format_nullable(_top_k_profit_share(positive_deltas, total_positive, 5)),
                    'positive_profit_day_count': str(sum(1 for value in deltas if value > 0.0)),
                    'negative_profit_day_count': str(sum(1 for value in deltas if value < 0.0)),
                }
            )
    return sorted(rows, key=lambda item: (item['split'], item['benchmark_strategy_id']))


def _build_deployable_regime_parameter_rows(
    daily_results_path: Path,
    backtest_summary: dict[str, object],
    market: str,
) -> list[dict[str, str]]:
    selected_strategy = str(backtest_summary.get('selected_deployable_strategy', ''))
    selected_parameter = backtest_summary.get('selected_parameter', {})
    if not isinstance(selected_parameter, dict):
        selected_parameter = {}
    daily_rows = _read_csv(daily_results_path)
    rows: list[dict[str, str]] = [
        {
            'market': market,
            'selected_strategy_id': selected_strategy,
            'regime_bucket': 'global',
            'regime_parameter_source': 'global',
            'spread_threshold_eur_per_mwh': str(selected_parameter.get('spread_threshold_eur_per_mwh', '')),
            'price_band_margin_eur_per_mwh': str(selected_parameter.get('price_band_margin_eur_per_mwh', '')),
            'charge_opportunity_score_gate': str(selected_parameter.get('charge_opportunity_score_gate', selected_parameter.get('opportunity_score_gate', ''))),
            'sell_opportunity_score_gate': str(selected_parameter.get('sell_opportunity_score_gate', '')),
            'dispatch_power_scale': str(selected_parameter.get('dispatch_power_scale', '')),
            'max_inventory_days': str(selected_parameter.get('max_inventory_days', '')),
            'validation_day_count': '',
        }
    ]
    regime_parameters = selected_parameter.get('regime_parameters', {})
    validation_day_counts: dict[str, int] = {}
    for row in daily_rows:
        if row.get('split') != 'validation':
            continue
        validation_day_counts[row.get('regime_bucket', 'normal')] = validation_day_counts.get(row.get('regime_bucket', 'normal'), 0) + 1
    if isinstance(regime_parameters, dict):
        for regime_bucket, parameter_payload in regime_parameters.items():
            if not isinstance(parameter_payload, dict):
                continue
            rows.append(
                {
                    'market': market,
                    'selected_strategy_id': selected_strategy,
                    'regime_bucket': regime_bucket,
                    'regime_parameter_source': str(parameter_payload.get('regime_parameter_source', 'regime_specific')),
                    'spread_threshold_eur_per_mwh': str(selected_parameter.get('spread_threshold_eur_per_mwh', '')),
                    'price_band_margin_eur_per_mwh': str(parameter_payload.get('price_band_margin_eur_per_mwh', '')),
                    'charge_opportunity_score_gate': str(parameter_payload.get('charge_opportunity_score_gate', '')),
                    'sell_opportunity_score_gate': str(parameter_payload.get('sell_opportunity_score_gate', '')),
                    'dispatch_power_scale': str(parameter_payload.get('dispatch_power_scale', '')),
                    'max_inventory_days': str(parameter_payload.get('max_inventory_days', '')),
                    'validation_day_count': str(parameter_payload.get('validation_days', validation_day_counts.get(regime_bucket, 0))),
                }
            )
    return rows


def _top_k_profit_share(
    positive_deltas: list[float],
    total_positive: float,
    top_k: int,
) -> float:
    if total_positive <= 0:
        return 0.0
    return sum(positive_deltas[:top_k]) / total_positive


def _build_note_payloads(
    config: ProjectConfig,
    manifest: ReportAssetManifest,
    forecast_rows: list[dict[str, str]],
    strategy_rows: list[dict[str, str]],
    deployable_rows: list[dict[str, str]],
    strategy_regime_rows: list[dict[str, str]],
    low_price_utilization_rows: list[dict[str, str]],
    profit_delta_by_regime_rows: list[dict[str, str]],
    trade_concentration_rows: list[dict[str, str]],
    deployable_regime_parameter_rows: list[dict[str, str]],
    risk_rows: list[dict[str, str]],
    battery_rows: list[dict[str, str]],
    backtest_summary: dict[str, object],
    robustness_summary: dict[str, object] | None,
    source_comparison: dict[str, object] | None,
) -> dict[Path, str]:
    best_validation_model = _best_forecast_row(
        forecast_rows,
        split="validation",
        metric="net_profit_after_degradation",
        higher_is_better=True,
    )
    best_test_model = _best_forecast_row(forecast_rows, split="test", metric="mae")
    best_stress_model = _best_forecast_row(forecast_rows, split="stress_test", metric="mae")
    best_test_strategy = _best_strategy_row(strategy_rows, split="test")
    best_test_deployable = _best_strategy_row(
        strategy_rows,
        split="test",
        exclude_oracle=True,
        deployable_only=True,
        deployable_ids=config.backtest.deployable_strategy_ids,
    )
    best_stress_strategy = _best_strategy_row(strategy_rows, split="stress_test")
    best_stress_deployable = _best_strategy_row(
        strategy_rows,
        split="stress_test",
        exclude_oracle=True,
        deployable_only=True,
        deployable_ids=config.backtest.deployable_strategy_ids,
    )
    selected_deployable_strategy = backtest_summary.get('selected_deployable_strategy', '')
    selected_deployable_parameter = backtest_summary.get('selected_parameter', {})
    best_risk_test = _best_numeric_row(risk_rows, key_name="total_profit", split="test")
    best_risk_stress = _best_numeric_row(risk_rows, key_name="total_profit", split="stress_test")
    best_battery_test = _best_numeric_row(battery_rows, key_name="total_profit", split="test")
    best_battery_stress = _best_numeric_row(battery_rows, key_name="total_profit", split="stress_test")

    split_lines = "\n".join(
        f"- {_split_label(name)}: {window.start} to {window.end}"
        for name, window in config.split.items()
    )
    thesis_chain_columns = _join_values(_source_list(source_comparison, "thesis_chain_columns"))
    entsoe_new_fields = _join_values(_source_list(source_comparison, "entsoe_new_fields_vs_opsd"))
    figure_lines = "\n".join(f"- {path.name}" for path in manifest.figure_files)
    skipped_days = backtest_summary.get("skipped_non_24h_days", 0)
    source_summary = _build_source_summary(source_comparison)
    forecast_safe_text = _join_values(config.dataset.forecast_safe_columns)
    regime_rows_text = len(strategy_regime_rows)
    low_price_rows_text = len(low_price_utilization_rows)
    concentration_rows_text = len(trade_concentration_rows)
    regime_param_rows_text = len(deployable_regime_parameter_rows)
    persistence_line = _out_of_sample_persistence_sentence(robustness_summary)
    concentration_line = _trade_concentration_sentence(trade_concentration_rows)
    regime_sizing_line = _regime_sizing_sentence(deployable_regime_parameter_rows, robustness_summary)
    note_paths = {path.name: path for path in manifest.note_files}
    degradation_spec = resolve_degradation_spec(config.backtest, config.battery)

    thesis_outline = f"""# Thesis Outline Notes

## Study Framing
- Title: Day-Ahead Electricity Price Forecasting and Risk-Constrained Battery Arbitrage
- Market: Danish west price zone ({config.market.zone}), not Danish east.
- Core workflow: forecast next-day hourly day-ahead prices, pass the predicted price path into a receding-horizon battery scheduler, and evaluate realized profit, volatility, and drawdown under real prices.

## Data and Experimental Design
- Final dataset construction: OPSD baseline plus ENTSO-E enhanced data, merged into `dk1_master_dataset.csv`.
- Source-selection rule: prefer ENTSO-E and fill remaining gaps with OPSD.
- Thesis-chain columns: {thesis_chain_columns or 'not available in the comparison report'}.
- ENTSO-E fields added beyond OPSD: {entsoe_new_fields or 'not available in the comparison report'}.
- Forecast-safe raw inputs: {forecast_safe_text}.
- Battery specification: {config.battery.energy_capacity_mwh} MWh / {config.battery.power_capacity_mw} MW with degradation mode `{degradation_spec.accounting_mode}`, source `{degradation_spec.cost_source}`, configured cost {config.backtest.degradation_cost_eur_per_mwh} EUR/MWh, resolved cost {_format_nullable(degradation_spec.resolved_cost_eur_per_mwh)} EUR/MWh.
- Split design:
{split_lines}

## Chapter Order
1. Background and research question
2. Data sources, field selection, and source-merging logic
3. Day-ahead price forecasting models and error metrics
4. Risk-constrained battery arbitrage backtest design
5. Normal-test and stress-test results
6. Limitations and extensions

## Current Snapshot
- Best validation model: {_forecast_sentence(best_validation_model)}
- Best normal-test model: {_forecast_sentence(best_test_model)}
- Best stress-test model: {_forecast_sentence(best_stress_model)}
- Best normal-test upper-bound strategy: {_strategy_sentence(best_test_strategy)}
- Best normal-test deployable strategy: {_strategy_sentence(best_test_deployable)}
- Best stress-test upper-bound strategy: {_strategy_sentence(best_stress_strategy)}
- Best stress-test deployable strategy: {_strategy_sentence(best_stress_deployable)}
- Validation-selected deployable strategy: {selected_deployable_strategy} ({_selected_parameter_sentence(selected_deployable_parameter)})
- Skipped non-24-hour days: {skipped_days}
- Regime summary rows generated: {regime_rows_text}
- Low-price utilization rows generated: {low_price_rows_text}
- Trade-concentration rows generated: {concentration_rows_text}
- Regime-parameter rows generated: {regime_param_rows_text}
- Supporting tables: `forecast_metric_profit_ranking_summary.csv`, `strategy_regime_summary.csv`, `low_price_utilization_summary.csv`, `profit_delta_by_regime.csv`, `trade_concentration_summary.csv`, `deployable_regime_parameter_summary.csv`
- Master dataset supports the thesis chain: {_yes_no(source_summary.get('supports_thesis_chain'))}
"""

    defense_storyline = f"""# Defense Storyline Notes

## One-Sentence Story
- In the Danish west market, test whether day-ahead price forecasts can be converted into realized battery arbitrage value under risk-aware operating rules.

## Suggested Narrative Order
1. Why {config.market.zone}
- {config.market.zone} is the Danish west bidding zone, where high wind penetration makes negative-price and spike regimes economically relevant for storage.

2. Why the data layer was redesigned
- The original OPSD-wide table does not provide the day-ahead wind and solar forecasts needed for this thesis.
- The merged master dataset upgrades the feature space from load forecast plus historical price to load forecast plus renewable forecasts plus historical price.

3. Why normal-test and stress-test splits are both necessary
- The normal test measures trading usefulness in relatively stable market conditions.
- The stress test isolates pandemic-era regime shift as a robustness check instead of letting it distort the ordinary test conclusion.

4. Forecasting findings
- Validation: {_forecast_sentence(best_validation_model)}
- Normal test: {_forecast_sentence(best_test_model)}
- Stress test: {_forecast_sentence(best_stress_model)}

5. Arbitrage findings
- Normal-test upper bound: {_strategy_sentence(best_test_strategy)}
- Normal-test deployable strategy: {_strategy_sentence(best_test_deployable)}
- Stress-test upper bound: {_strategy_sentence(best_stress_strategy)}
- Stress-test deployable strategy: {_strategy_sentence(best_stress_deployable)}
- Validation-selected deployable strategy: {selected_deployable_strategy} ({_selected_parameter_sentence(selected_deployable_parameter)})
- Out-of-sample persistence: {persistence_line}
- Trade concentration: {concentration_line}
- Regime-aware sizing: {regime_sizing_line}

6. Sensitivity results
- Best normal-test risk multiplier: {_risk_sentence(best_risk_test)}
- Best stress-test risk multiplier: {_risk_sentence(best_risk_stress)}
- Best normal-test battery scale: {_battery_sentence(best_battery_test)}
- Best stress-test battery scale: {_battery_sentence(best_battery_stress)}

## Tables to Show First
- `forecast_metrics_summary.csv`
- `forecast_metric_profit_ranking_summary.csv`
- `strategy_backtest_summary.csv`
- `strategy_regime_summary.csv`
- `low_price_utilization_summary.csv`
- `profit_delta_by_regime.csv`
- `trade_concentration_summary.csv`
- `deployable_regime_parameter_summary.csv`
- `risk_sensitivity_summary.csv`
- `battery_sensitivity_summary.csv`
- `source_comparison.json`

## Figure Placeholders
- The repository already reserves {len(manifest.figure_files)} figure filenames for the final write-up.
"""

    chapter_notes = f"""# Chapter Notes

## Data Chapter
- The official data-source statement is now "OPSD baseline plus ENTSO-E enhanced data feeding a merged master dataset".
- The key added ENTSO-E contribution is day-ahead wind and solar forecast coverage.
- Master-data summary: forecast-safe usable column count = {source_summary.get('forecast_safe_usable_column_count', 'unknown')}, thesis-chain support = {_yes_no(source_summary.get('supports_thesis_chain'))}.

## Methods Chapter
- Forecast task: produce the next-day hourly day-ahead price path.
- Decision task: optimize receding-horizon charge-discharge schedules under capacity, power, efficiency, terminal-SOC, and degradation-cost constraints.
- Degradation cost is inside the objective function with mode `{degradation_spec.accounting_mode}` and resolved cost {_format_nullable(degradation_spec.resolved_cost_eur_per_mwh)} EUR/MWh.
- The risk layer is represented by point forecasts, quantile forecasts, and sensitivity analysis.

## Results Chapter
- Best normal-test model: {_forecast_sentence(best_test_model)}
- Best stress-test model: {_forecast_sentence(best_stress_model)}
- Best normal-test deployable strategy: {_strategy_sentence(best_test_deployable)}
- Best stress-test deployable strategy: {_strategy_sentence(best_stress_deployable)}
- Validation-selected deployable strategy: {selected_deployable_strategy} ({_selected_parameter_sentence(selected_deployable_parameter)})
- Skipped non-24-hour days: {skipped_days}
- Metric ranking versus profit ranking is summarized in `forecast_metric_profit_ranking_summary.csv`.
- Regime-conditioned strategy results are summarized in `strategy_regime_summary.csv`.
- Low-price charging diagnostics are summarized in `low_price_utilization_summary.csv`.
- Profit deltas by regime are summarized in `profit_delta_by_regime.csv`.
- Edge concentration is summarized in `trade_concentration_summary.csv`.
- Deployable regime parameters are summarized in `deployable_regime_parameter_summary.csv`.

## Points to State Explicitly
- `oracle` is an upper bound, not a deployable strategy.
- Forecast accuracy improved, but trading monetization remains fragile.
- Conservative strategies may avoid losses by not trading, which is a risk-control outcome rather than a generic strength.
- Out-of-sample persistence: {persistence_line}
- Edge concentration: {concentration_line}
- Regime-aware sizing: {regime_sizing_line}
- Some ENTSO-E wind-forecast columns still have historical gaps; the master dataset handles them with field-level fallback logic.

## Reserved Figure Files
{figure_lines}
"""

    stress_test_diagnosis = build_stress_test_diagnosis_note(
        config=config,
        backtest_summary=backtest_summary,
        strategy_summary_path=config.backtest.output_dir / STRATEGY_SUMMARY_FILE,
        daily_results_path=config.backtest.output_dir / DAILY_RESULTS_FILE,
        hourly_dispatch_path=config.backtest.output_dir / HOURLY_DISPATCH_FILE,
        profit_delta_by_regime_rows=profit_delta_by_regime_rows,
        trade_concentration_rows=trade_concentration_rows,
        deployable_regime_parameter_rows=deployable_regime_parameter_rows,
    )

    return {
        note_paths["thesis_outline.md"]: thesis_outline,
        note_paths["defense_storyline.md"]: defense_storyline,
        note_paths["chapter_notes.md"]: chapter_notes,
        note_paths[STRESS_TEST_DIAGNOSIS_NOTE_NAME]: stress_test_diagnosis,
    }


def _best_forecast_row(
    forecast_rows: list[dict[str, str]],
    split: str,
    metric: str,
    higher_is_better: bool = False,
) -> dict[str, str] | None:
    candidates = [
        row for row in forecast_rows
        if row.get("split") == split and _to_float(row.get(metric)) is not None
    ]
    if not candidates:
        return None
    selector = max if higher_is_better else min
    return selector(candidates, key=lambda row: float(row[metric]))


def _best_strategy_row(
    strategy_rows: list[dict[str, str]],
    split: str,
    exclude_oracle: bool = False,
    deployable_only: bool = False,
    deployable_ids: tuple[str, ...] | None = None,
) -> dict[str, str] | None:
    candidates = [
        row for row in strategy_rows
        if row.get("split") == split and _to_float(row.get("total_profit")) is not None
    ]
    if exclude_oracle:
        candidates = [row for row in candidates if row.get("strategy_id") != "oracle"]
    if deployable_only:
        candidates = [
            row for row in candidates
            if row.get("strategy_id") in set(deployable_ids or ())
        ]
    if not candidates:
        return None
    return max(candidates, key=lambda row: float(row["total_profit"]))


def _best_numeric_row(
    rows: list[dict[str, str]],
    key_name: str,
    split: str | None = None,
) -> dict[str, str] | None:
    candidates = [row for row in rows if _to_float(row.get(key_name)) is not None]
    if split is not None:
        candidates = [row for row in candidates if row.get("split") == split]
    if not candidates:
        return None
    return max(candidates, key=lambda row: float(row[key_name]))


def _forecast_sentence(row: dict[str, str] | None) -> str:
    if row is None:
        return "No available result"
    return (
        f"{_split_label(row['split'])}: {row['model_id']} "
        f"(backend={row.get('backend', '')}, MAE={row['mae']}, RMSE={row['rmse']})"
    )


def _strategy_sentence(row: dict[str, str] | None) -> str:
    if row is None:
        return "No available result"
    return (
        f"{_split_label(row.get('split', ''))}: {row['strategy_id']} "
        f"(total_profit={row.get('total_profit', '')}, max_drawdown={row.get('max_drawdown', '')}, "
        f"total_degradation_cost={row.get('total_degradation_cost', '')})"
    )


def _risk_sentence(row: dict[str, str] | None) -> str:
    if row is None:
        return "No available result"
    return (
        f"{_split_label(row.get('split', ''))}: multiplier={row.get('risk_multiplier', '')} "
        f"(total_profit={row.get('total_profit', '')})"
    )


def _battery_sentence(row: dict[str, str] | None) -> str:
    if row is None:
        return "No available result"
    return (
        f"{_split_label(row.get('split', ''))}: scale={row.get('battery_scale', '')} "
        f"({row.get('energy_capacity_mwh', '')} MWh / {row.get('power_capacity_mw', '')} MW, "
        f"total_profit={row.get('total_profit', '')})"
    )


def _selected_parameter_sentence(parameter: dict[str, object] | object) -> str:
    if not isinstance(parameter, dict):
        return 'no parameter recorded'
    return f"{parameter.get('parameter_name', '')}={parameter.get('parameter_value', '')}"


def _build_source_summary(source_comparison: dict[str, object] | None) -> dict[str, object]:
    if not source_comparison:
        return {}
    sources = source_comparison.get("sources", {})
    master = sources.get("master", {}) if isinstance(sources, dict) else {}
    return {
        "selection_strategy": source_comparison.get("selection_strategy"),
        "entsoe_new_fields_vs_opsd": source_comparison.get("entsoe_new_fields_vs_opsd", []),
        "thesis_chain_columns": source_comparison.get("thesis_chain_columns", []),
        "forecast_safe_usable_column_count": master.get("forecast_safe_usable_column_count"),
        "supports_thesis_chain": master.get("supports_thesis_chain"),
        "continuity_break_count": master.get("continuity_break_count"),
    }


def _source_list(source_comparison: dict[str, object] | None, key: str) -> list[str]:
    if not source_comparison:
        return []
    value = source_comparison.get(key, [])
    if isinstance(value, list):
        return [str(item) for item in value]
    return []


def _rank_rows(
    rows: list[dict[str, str]],
    metric: str,
    higher_is_better: bool,
) -> dict[str, int]:
    filtered = [row for row in rows if _to_float(row.get(metric)) is not None]
    ordered = sorted(
        filtered,
        key=lambda row: float(row[metric]),
        reverse=higher_is_better,
    )
    return {row['model_id']: index + 1 for index, row in enumerate(ordered)}


def _summarize_backtest_rows(
    rows: list[dict[str, str]],
    group_keys: tuple[str, ...],
) -> list[dict[str, str]]:
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        key = tuple(row.get(name, '') for name in group_keys)
        grouped.setdefault(key, []).append(row)

    summary_rows: list[dict[str, str]] = []
    for key, group_rows in grouped.items():
        profits = [_to_float(row.get('daily_profit')) or 0.0 for row in group_rows]
        total_profit = sum(profits)
        throughput = sum(_to_float(row.get('throughput_mwh')) or 0.0 for row in group_rows)
        total_degradation_cost = sum(_to_float(row.get('total_degradation_cost')) or 0.0 for row in group_rows)
        gross_profit = sum(_to_float(row.get('gross_profit_before_degradation')) or 0.0 for row in group_rows)
        traded_days = sum(1 for row in group_rows if (_to_float(row.get('traded_hours')) or 0.0) > 0.0)
        summary_row = {name: value for name, value in zip(group_keys, key, strict=False)}
        summary_row.update(
            {
                'days': str(len(group_rows)),
                'total_profit': _format_nullable(total_profit),
                'net_profit_after_degradation': _format_nullable(total_profit),
                'throughput_mwh': _format_nullable(throughput),
                'profit_per_traded_mwh': '' if throughput == 0 else _format_nullable(total_profit / throughput),
                'max_drawdown': _format_nullable(_compute_drawdown(profits)),
                'total_degradation_cost': _format_nullable(total_degradation_cost),
                'gross_profit_before_degradation': _format_nullable(gross_profit),
                'traded_days': str(traded_days),
            }
        )
        summary_rows.append(summary_row)
    return sorted(summary_rows, key=lambda row: tuple(row.get(key, '') for key in group_keys))


def _compute_drawdown(profits: list[float]) -> float:
    running_total = 0.0
    running_peak = 0.0
    max_drawdown = 0.0
    for profit in profits:
        running_total += profit
        running_peak = max(running_peak, running_total)
        max_drawdown = max(max_drawdown, running_peak - running_total)
    return max_drawdown


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = quantile * (len(ordered) - 1)
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(ordered) - 1)
    if lower_index == upper_index:
        return ordered[lower_index]
    lower_value = ordered[lower_index]
    upper_value = ordered[upper_index]
    weight = position - lower_index
    return lower_value + (upper_value - lower_value) * weight


def _read_json(path: Path) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Missing JSON artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_optional_json(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    return _read_json(path)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fieldnames(rows: list[dict[str, str]]) -> list[str]:
    return list(rows[0].keys()) if rows else []


def _format_nullable(value: float | int | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return format(float(value), ".10g")


def _to_float(value: str | None) -> float | None:
    if value is None:
        return None
    cleaned = value.strip()
    if cleaned == "":
        return None
    return float(cleaned)


def _split_label(name: str) -> str:
    return SPLIT_LABELS.get(name, name)


def _join_values(values: tuple[str, ...] | list[str]) -> str:
    return ", ".join(values)


def _yes_no(value: object) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    return "unknown"


def _out_of_sample_persistence_sentence(robustness_summary: dict[str, object] | None) -> str:
    if not robustness_summary:
        return "robustness summary not available"
    win_rate = _to_float(_format_nullable(robustness_summary.get('test_outperformance_rate_vs_spread_threshold')))
    if win_rate is None:
        return "robustness summary not available"
    if win_rate >= 0.6:
        return f"present, with test outperformance rate {win_rate:.2f} versus spread_threshold across robustness folds"
    if win_rate >= 0.4:
        return f"mixed, with test outperformance rate {win_rate:.2f} versus spread_threshold across robustness folds"
    return f"weak, with test outperformance rate {win_rate:.2f} versus spread_threshold across robustness folds"


def _trade_concentration_sentence(trade_concentration_rows: list[dict[str, str]]) -> str:
    if not trade_concentration_rows:
        return "trade concentration summary not available"
    target_rows = [row for row in trade_concentration_rows if row.get('split') == 'test']
    if not target_rows:
        target_rows = trade_concentration_rows
    top3_shares = [_to_float(row.get('top_3_day_profit_share')) for row in target_rows]
    valid_shares = [value for value in top3_shares if value is not None]
    if not valid_shares:
        return "profit concentration could not be estimated"
    average_top3_share = sum(valid_shares) / len(valid_shares)
    if average_top3_share >= 0.6:
        return f"still concentrated, with top-3 days explaining about {average_top3_share:.2f} of positive profit delta"
    if average_top3_share >= 0.4:
        return f"moderately concentrated, with top-3 days explaining about {average_top3_share:.2f} of positive profit delta"
    return f"less concentrated, with top-3 days explaining about {average_top3_share:.2f} of positive profit delta"


def _regime_sizing_sentence(
    deployable_regime_parameter_rows: list[dict[str, str]],
    robustness_summary: dict[str, object] | None,
) -> str:
    regime_specific_rows = [
        row for row in deployable_regime_parameter_rows
        if row.get('regime_parameter_source') == 'regime_specific'
    ]
    selected_share = None
    if robustness_summary:
        selected_share_payload = robustness_summary.get('selected_regime_specific_day_share', {})
        if isinstance(selected_share_payload, dict):
            selected_share = _to_float(_format_nullable(selected_share_payload.get('test')))
    if not regime_specific_rows:
        return "not active, because deployable selection stayed on global parameters"
    if selected_share is None:
        return "active, but robustness share is not available"
    if selected_share > 0.0:
        return f"active, with regime-specific parameters used on roughly {selected_share:.2f} of robustness test days"
    return "configured, but did not activate on robustness test days"
