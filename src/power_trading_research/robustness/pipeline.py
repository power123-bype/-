from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from statistics import mean, median

from ..backtest import pipeline as backtest_pipeline
from ..config import ProjectConfig, ProjectPaths, SplitSpec, TimeWindow
from ..data import SPLIT_COLUMN
from ..features import FORECAST_DATASET_NAME
from ..forecast import train_forecast_models

FOLD_RESULTS_FILE_NAME = "robustness_fold_results.csv"
SUMMARY_FILE_NAME = "rolling_robustness_summary.json"
NOTE_FILE_NAME = "robustness_note.md"
SIGNIFICANCE_RESULTS_FILE_NAME = "profit_delta_significance.csv"
SIGNIFICANCE_SUMMARY_FILE_NAME = "profit_delta_significance_summary.json"
SIGNIFICANCE_NOTE_FILE_NAME = "profit_delta_significance_note.md"
BOOTSTRAP_BLOCK_SIZE_DAYS = 7
BOOTSTRAP_DRAWS = 5000
SIGN_FLIP_DRAWS = 20000
SIGN_FLIP_EXACT_LIMIT = 18
SIGNIFICANCE_BENCHMARK_IDS = ("spread_threshold", "point_forecast")


@dataclass(frozen=True)
class RobustnessFold:
    fold_id: str
    split: SplitSpec


@dataclass(frozen=True)
class RobustnessRunResult:
    root_dir: Path
    fold_results_path: Path
    summary_path: Path
    note_path: Path
    fold_count: int
    significance_results_path: Path | None = None
    significance_summary_path: Path | None = None
    significance_note_path: Path | None = None


def run_rolling_robustness(
    config: ProjectConfig,
    max_folds: int = 3,
) -> RobustnessRunResult:
    base_dataset_path = config.dataset.processed_dir / "features" / FORECAST_DATASET_NAME
    if not base_dataset_path.exists():
        raise FileNotFoundError(
            f"Missing base forecast dataset for robustness evaluation: {base_dataset_path}. "
            "Run build-features first."
        )

    folds = build_rolling_robustness_folds(config.split, max_folds=max_folds)
    if not folds:
        raise ValueError("No robustness folds could be built from the configured split windows.")

    root_dir = config.dataset.processed_dir / "robustness"
    root_dir.mkdir(parents=True, exist_ok=True)
    config.paths.tables_dir.mkdir(parents=True, exist_ok=True)
    config.paths.notes_dir.mkdir(parents=True, exist_ok=True)

    base_rows, fieldnames = _read_csv(base_dataset_path)
    fold_rows: list[dict[str, str]] = []

    for fold in folds:
        fold_config = _build_fold_config(config, fold)
        _materialize_fold_forecast_dataset(
            rows=base_rows,
            fieldnames=fieldnames,
            config=fold_config,
        )
        train_forecast_models(fold_config)

        point_rows, quantile_rows = backtest_pipeline._load_prediction_rows(fold_config)
        split_market = backtest_pipeline._build_split_market_inputs(point_rows, quantile_rows)
        side_signal_thresholds = backtest_pipeline._load_side_signal_thresholds(fold_config)
        adaptive_interval_width_threshold = backtest_pipeline._compute_interval_width_threshold(split_market, fold_config)
        regime_context = backtest_pipeline._build_regime_context(split_market, fold_config)
        validation_selections = _select_fold_validation_candidates(
            split_market=split_market,
            config=fold_config,
            adaptive_interval_width_threshold=adaptive_interval_width_threshold,
            side_signal_thresholds=side_signal_thresholds,
            regime_context=regime_context,
        )
        selected_selection = dict(validation_selections["selected_deployable"])
        selected_strategy_id = str(selected_selection["strategy_id"])
        spread_selection = dict(validation_selections["spread_threshold"])

        test_selected = _evaluate_selection_on_split(
            split_market=split_market,
            split_name="test",
            strategy_id=selected_strategy_id,
            selection=selected_selection,
            config=fold_config,
            adaptive_interval_width_threshold=adaptive_interval_width_threshold,
            side_signal_thresholds=side_signal_thresholds,
            regime_context=regime_context,
        )
        test_spread = _evaluate_selection_on_split(
            split_market=split_market,
            split_name="test",
            strategy_id="spread_threshold",
            selection=spread_selection,
            config=fold_config,
            adaptive_interval_width_threshold=adaptive_interval_width_threshold,
            side_signal_thresholds=side_signal_thresholds,
            regime_context=regime_context,
        )
        test_selected_daily_rows = _simulate_selection_daily_rows(
            split_market=split_market,
            split_name="test",
            strategy_id=selected_strategy_id,
            selection=selected_selection,
            config=fold_config,
            adaptive_interval_width_threshold=adaptive_interval_width_threshold,
            side_signal_thresholds=side_signal_thresholds,
            regime_context=regime_context,
        )
        test_spread_daily_rows = _simulate_selection_daily_rows(
            split_market=split_market,
            split_name="test",
            strategy_id="spread_threshold",
            selection=spread_selection,
            config=fold_config,
            adaptive_interval_width_threshold=adaptive_interval_width_threshold,
            side_signal_thresholds=side_signal_thresholds,
            regime_context=regime_context,
        )

        fold_row = _build_fold_row(
            fold=fold,
            selected_strategy_id=selected_strategy_id,
            selected_selection=selected_selection,
            spread_selection=spread_selection,
            test_selected=test_selected,
            test_spread=test_spread,
            test_selected_daily_rows=test_selected_daily_rows,
            test_spread_daily_rows=test_spread_daily_rows,
        )

        if fold.split.stress_test is not None:
            stress_selected = _evaluate_selection_on_split(
                split_market=split_market,
                split_name="stress_test",
                strategy_id=selected_strategy_id,
                selection=selected_selection,
                config=fold_config,
                adaptive_interval_width_threshold=adaptive_interval_width_threshold,
                side_signal_thresholds=side_signal_thresholds,
                regime_context=regime_context,
            )
            stress_spread = _evaluate_selection_on_split(
                split_market=split_market,
                split_name="stress_test",
                strategy_id="spread_threshold",
                selection=spread_selection,
                config=fold_config,
                adaptive_interval_width_threshold=adaptive_interval_width_threshold,
                side_signal_thresholds=side_signal_thresholds,
                regime_context=regime_context,
            )
            stress_selected_daily_rows = _simulate_selection_daily_rows(
                split_market=split_market,
                split_name="stress_test",
                strategy_id=selected_strategy_id,
                selection=selected_selection,
                config=fold_config,
                adaptive_interval_width_threshold=adaptive_interval_width_threshold,
                side_signal_thresholds=side_signal_thresholds,
                regime_context=regime_context,
            )
            stress_spread_daily_rows = _simulate_selection_daily_rows(
                split_market=split_market,
                split_name="stress_test",
                strategy_id="spread_threshold",
                selection=spread_selection,
                config=fold_config,
                adaptive_interval_width_threshold=adaptive_interval_width_threshold,
                side_signal_thresholds=side_signal_thresholds,
                regime_context=regime_context,
            )
            _attach_split_metrics(
                row=fold_row,
                split_name="stress_test",
                selected_summary=stress_selected,
                benchmark_summary=stress_spread,
                selected_daily_rows=stress_selected_daily_rows,
                benchmark_daily_rows=stress_spread_daily_rows,
            )

        fold_rows.append(fold_row)

    fold_results_path = config.paths.tables_dir / FOLD_RESULTS_FILE_NAME
    _write_csv(fold_results_path, _fieldnames(fold_rows), fold_rows)

    summary_payload = _build_summary_payload(fold_rows, config)
    summary_path = root_dir / SUMMARY_FILE_NAME
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    note_path = config.paths.notes_dir / NOTE_FILE_NAME
    note_path.write_text(_build_note_text(summary_payload), encoding="utf-8")
    significance_paths = _write_profit_delta_significance_artifacts(config, root_dir)

    return RobustnessRunResult(
        root_dir=root_dir,
        fold_results_path=fold_results_path,
        summary_path=summary_path,
        note_path=note_path,
        fold_count=len(fold_rows),
        significance_results_path=significance_paths[0],
        significance_summary_path=significance_paths[1],
        significance_note_path=significance_paths[2],
    )


def build_rolling_robustness_folds(
    split: SplitSpec,
    max_folds: int = 3,
) -> tuple[RobustnessFold, ...]:
    non_train_days = _window_length_days(split.validation) + _window_length_days(split.test)
    if split.stress_test is not None:
        non_train_days += _window_length_days(split.stress_test)
    minimum_train_days = max(non_train_days, min(_window_length_days(split.train), 365 * 3))

    folds: list[SplitSpec] = []
    current = split
    while len(folds) < max_folds and _window_length_days(current.train) >= minimum_train_days:
        folds.append(current)
        previous = _build_previous_fold(current)
        if previous is None:
            break
        current = previous

    ordered = list(reversed(folds))
    return tuple(
        RobustnessFold(fold_id=f"fold_{index:02d}", split=fold_split)
        for index, fold_split in enumerate(ordered, start=1)
    )


def _build_previous_fold(split: SplitSpec) -> SplitSpec | None:
    previous_validation_length = _window_length_days(split.validation)
    previous_validation_end = split.validation.start - timedelta(days=1)
    previous_validation_start = previous_validation_end - timedelta(days=previous_validation_length - 1)
    previous_train_end = previous_validation_start - timedelta(days=1)
    if previous_train_end < split.train.start:
        return None

    return SplitSpec(
        train=TimeWindow(start=split.train.start, end=previous_train_end),
        validation=TimeWindow(start=previous_validation_start, end=previous_validation_end),
        test=split.validation,
        stress_test=split.test if split.stress_test is not None else None,
    )


def _build_fold_config(
    base_config: ProjectConfig,
    fold: RobustnessFold,
) -> ProjectConfig:
    fold_root = base_config.dataset.processed_dir / "robustness" / fold.fold_id
    processed_dir = fold_root / "processed"
    source_dir = processed_dir / "source_data"
    reports_dir = fold_root / "reports"
    source_dir.mkdir(parents=True, exist_ok=True)

    dataset = replace(base_config.dataset, processed_dir=processed_dir)
    data_sources = replace(
        base_config.data_sources,
        output_dir=source_dir,
        comparison_report=source_dir / "source_comparison.json",
    )
    backtest = replace(base_config.backtest, output_dir=processed_dir / "backtest")
    paths = ProjectPaths(
        figures_dir=reports_dir / "figures",
        tables_dir=reports_dir / "tables",
        notes_dir=reports_dir / "notes",
    )

    return replace(
        base_config,
        dataset=dataset,
        data_sources=data_sources,
        split=fold.split,
        backtest=backtest,
        paths=paths,
    )


def _materialize_fold_forecast_dataset(
    rows: list[dict[str, str]],
    fieldnames: list[str],
    config: ProjectConfig,
) -> Path:
    features_dir = config.dataset.processed_dir / "features"
    features_dir.mkdir(parents=True, exist_ok=True)
    output_path = features_dir / FORECAST_DATASET_NAME

    fold_rows: list[dict[str, str]] = []
    for row in rows:
        local_date = date.fromisoformat(row[config.dataset.local_column][:10])
        split_name = _resolve_split_name(config.split, local_date)
        if split_name is None:
            continue
        prepared_row = dict(row)
        prepared_row[SPLIT_COLUMN] = split_name
        fold_rows.append(prepared_row)

    if not fold_rows:
        raise ValueError(f"No forecast rows fall inside robustness fold {config.split}.")

    _write_csv(output_path, fieldnames, fold_rows)
    return output_path


def _resolve_split_name(split: SplitSpec, local_date: date) -> str | None:
    for split_name, window in split.items():
        if window.start <= local_date <= window.end:
            return split_name
    return None


def _selection_runtime_args(
    strategy_id: str,
    selection: dict[str, str],
) -> dict[str, object]:
    parameter_name = str(selection.get("parameter_name", ""))
    parameter_value = float(selection.get("parameter_value", "0") or "0")
    runtime_args: dict[str, object] = {
        "risk_multiplier": 1.0,
        "spread_threshold": 0.0,
        "cvar_lambda": 0.0,
        "price_band_margin": 0.0,
        "opportunity_score_gate": 0.0,
        "charge_opportunity_score_gate": 0.0,
        "sell_opportunity_score_gate": 0.0,
        "dispatch_power_scale": 1.0,
        "parameter_name": parameter_name,
        "parameter_value": parameter_value,
        "regime_parameters": selection.get("regime_parameters"),
    }
    if strategy_id == "quantile_conservative":
        runtime_args["risk_multiplier"] = parameter_value
    elif strategy_id == "spread_threshold":
        runtime_args["spread_threshold"] = parameter_value
    elif strategy_id == "spread_capture_dispatch":
        runtime_args["spread_threshold"] = parameter_value
    elif strategy_id == "cycle_spread_dispatch":
        runtime_args["spread_threshold"] = float(selection.get("spread_threshold_eur_per_mwh", selection.get("parameter_value", "0")) or "0")
    elif strategy_id == "scenario_cvar_dispatch":
        runtime_args["cvar_lambda"] = parameter_value
    elif strategy_id == "price_band_dispatch":
        runtime_args["price_band_margin"] = float(selection.get("price_band_margin_eur_per_mwh", selection.get("parameter_value", "0")) or "0")
    elif strategy_id == "opportunity_gated_band_dispatch":
        runtime_args["spread_threshold"] = float(selection.get("spread_threshold_eur_per_mwh", "0") or "0")
        runtime_args["price_band_margin"] = float(selection.get("price_band_margin_eur_per_mwh", "0") or "0")
        runtime_args["opportunity_score_gate"] = float(selection.get("opportunity_score_gate", selection.get("parameter_value", "0")) or "0")
        runtime_args["charge_opportunity_score_gate"] = float(selection.get("charge_opportunity_score_gate", selection.get("opportunity_score_gate", selection.get("parameter_value", "0"))) or "0")
        runtime_args["sell_opportunity_score_gate"] = float(selection.get("sell_opportunity_score_gate", runtime_args["charge_opportunity_score_gate"]) or runtime_args["charge_opportunity_score_gate"])
        runtime_args["dispatch_power_scale"] = float(selection.get("dispatch_power_scale", "1") or "1")
    return runtime_args


def _simulate_selection_daily_rows(
    split_market: dict[str, list[dict[str, str]]],
    split_name: str,
    strategy_id: str,
    selection: dict[str, str],
    config: ProjectConfig,
    adaptive_interval_width_threshold: float,
    side_signal_thresholds: dict[str, float],
    regime_context: dict[str, object] | None,
) -> list[dict[str, str]]:
    runtime_args = _selection_runtime_args(strategy_id, selection)
    simulation = backtest_pipeline._simulate_strategy_split(
        split_rows=split_market.get(split_name, []),
        strategy_id=strategy_id,
        battery_spec=config.battery,
        config=config,
        risk_multiplier=float(runtime_args["risk_multiplier"]),
        spread_threshold=float(runtime_args["spread_threshold"]),
        cvar_lambda=float(runtime_args["cvar_lambda"]),
        price_band_margin=float(runtime_args["price_band_margin"]),
        opportunity_score_gate=float(runtime_args["opportunity_score_gate"]),
        charge_opportunity_score_gate=float(runtime_args["charge_opportunity_score_gate"]),
        sell_opportunity_score_gate=float(runtime_args["sell_opportunity_score_gate"]),
        dispatch_power_scale=float(runtime_args["dispatch_power_scale"]),
        battery_label="base",
        market_zone=config.market.zone,
        degradation_cost=config.backtest.degradation_cost_eur_per_mwh,
        degradation_accounting_mode=config.backtest.degradation_accounting_mode,
        parameter_name=str(runtime_args["parameter_name"]),
        parameter_value=float(runtime_args["parameter_value"]),
        adaptive_interval_width_threshold=adaptive_interval_width_threshold,
        side_signal_thresholds=side_signal_thresholds,
        regime_context=regime_context,
        regime_parameters=runtime_args["regime_parameters"] if isinstance(runtime_args["regime_parameters"], dict) else None,
    )
    return simulation["daily_rows"]


def _regime_specific_day_share(rows: list[dict[str, str]]) -> float:
    if not rows:
        return 0.0
    regime_specific_days = sum(1 for row in rows if row.get("regime_parameter_source", "global") == "regime_specific")
    return regime_specific_days / len(rows)


def _build_regime_delta_summary(
    selected_daily_rows: list[dict[str, str]],
    benchmark_daily_rows: list[dict[str, str]],
) -> dict[str, dict[str, object]]:
    benchmark_by_date = {
        row["date"]: row
        for row in benchmark_daily_rows
    }
    grouped: dict[str, list[float]] = {}
    for row in selected_daily_rows:
        benchmark_row = benchmark_by_date.get(row["date"])
        if benchmark_row is None:
            continue
        regime_bucket = row.get("regime_bucket", "normal")
        selected_profit = float(row.get("net_profit_after_degradation", "0") or "0")
        benchmark_profit = float(benchmark_row.get("net_profit_after_degradation", "0") or "0")
        grouped.setdefault(regime_bucket, []).append(selected_profit - benchmark_profit)

    summary: dict[str, dict[str, object]] = {}
    for regime_bucket, deltas in grouped.items():
        summary[regime_bucket] = {
            "day_count": len(deltas),
            "mean_daily_delta": float(mean(deltas)) if deltas else 0.0,
            "total_profit_delta": float(sum(deltas)),
            "positive_days": sum(1 for value in deltas if value > 0.0),
            "negative_days": sum(1 for value in deltas if value < 0.0),
        }
    return summary


def _aggregate_fold_regime_delta(
    fold_rows: list[dict[str, str]],
    split_name: str,
) -> dict[str, dict[str, object]]:
    aggregated: dict[str, dict[str, float]] = {}
    for row in fold_rows:
        payload_text = row.get(f"{split_name}_regime_delta_summary", "")
        if not payload_text:
            continue
        payload = json.loads(payload_text)
        if not isinstance(payload, dict):
            continue
        for regime_bucket, regime_payload in payload.items():
            if not isinstance(regime_payload, dict):
                continue
            target = aggregated.setdefault(
                regime_bucket,
                {
                    "fold_count": 0.0,
                    "day_count": 0.0,
                    "total_profit_delta": 0.0,
                    "mean_daily_delta_sum": 0.0,
                    "positive_days": 0.0,
                    "negative_days": 0.0,
                },
            )
            target["fold_count"] += 1.0
            target["day_count"] += float(regime_payload.get("day_count", 0) or 0)
            target["total_profit_delta"] += float(regime_payload.get("total_profit_delta", 0) or 0)
            target["mean_daily_delta_sum"] += float(regime_payload.get("mean_daily_delta", 0) or 0)
            target["positive_days"] += float(regime_payload.get("positive_days", 0) or 0)
            target["negative_days"] += float(regime_payload.get("negative_days", 0) or 0)

    return {
        regime_bucket: {
            "fold_count": int(values["fold_count"]),
            "day_count": int(values["day_count"]),
            "total_profit_delta": values["total_profit_delta"],
            "mean_daily_delta": (
                values["mean_daily_delta_sum"] / values["fold_count"]
                if values["fold_count"] > 0
                else 0.0
            ),
            "positive_days": int(values["positive_days"]),
            "negative_days": int(values["negative_days"]),
        }
        for regime_bucket, values in aggregated.items()
    }


def _evaluate_selection_on_split(
    split_market: dict[str, list[dict[str, str]]],
    split_name: str,
    strategy_id: str,
    selection: dict[str, str],
    config: ProjectConfig,
    adaptive_interval_width_threshold: float,
    side_signal_thresholds: dict[str, float],
    regime_context: dict[str, object] | None,
) -> dict[str, str]:
    runtime_args = _selection_runtime_args(strategy_id, selection)
    return backtest_pipeline._evaluate_strategy_parameter(
        split_market=split_market,
        split_name=split_name,
        strategy_id=strategy_id,
        battery_spec=config.battery,
        config=config,
        risk_multiplier=runtime_args["risk_multiplier"],
        spread_threshold=runtime_args["spread_threshold"],
        cvar_lambda=runtime_args["cvar_lambda"],
        price_band_margin=runtime_args["price_band_margin"],
        opportunity_score_gate=runtime_args["opportunity_score_gate"],
        charge_opportunity_score_gate=runtime_args["charge_opportunity_score_gate"],
        sell_opportunity_score_gate=runtime_args["sell_opportunity_score_gate"],
        dispatch_power_scale=runtime_args["dispatch_power_scale"],
        parameter_name=runtime_args["parameter_name"],
        parameter_value=runtime_args["parameter_value"],
        adaptive_interval_width_threshold=adaptive_interval_width_threshold,
        side_signal_thresholds=side_signal_thresholds,
        regime_context=regime_context,
        regime_parameters=runtime_args["regime_parameters"],
    )


def _build_fold_row(
    fold: RobustnessFold,
    selected_strategy_id: str,
    selected_selection: dict[str, str],
    spread_selection: dict[str, str],
    test_selected: dict[str, str],
    test_spread: dict[str, str],
    test_selected_daily_rows: list[dict[str, str]],
    test_spread_daily_rows: list[dict[str, str]],
) -> dict[str, str]:
    row = {
        "fold_id": fold.fold_id,
        "train_start": fold.split.train.start.isoformat(),
        "train_end": fold.split.train.end.isoformat(),
        "validation_start": fold.split.validation.start.isoformat(),
        "validation_end": fold.split.validation.end.isoformat(),
        "test_start": fold.split.test.start.isoformat(),
        "test_end": fold.split.test.end.isoformat(),
        "stress_test_start": "" if fold.split.stress_test is None else fold.split.stress_test.start.isoformat(),
        "stress_test_end": "" if fold.split.stress_test is None else fold.split.stress_test.end.isoformat(),
        "selected_deployable_strategy": selected_strategy_id,
        "selected_parameter_name": str(selected_selection.get("parameter_name", "")),
        "selected_parameter_value": str(selected_selection.get("parameter_value", "")),
        "selected_spread_threshold_eur_per_mwh": str(selected_selection.get("spread_threshold_eur_per_mwh", "")),
        "selected_price_band_margin_eur_per_mwh": str(selected_selection.get("price_band_margin_eur_per_mwh", "")),
        "selected_opportunity_score_gate": str(selected_selection.get("opportunity_score_gate", "")),
        "selected_charge_opportunity_score_gate": str(selected_selection.get("charge_opportunity_score_gate", "")),
        "selected_sell_opportunity_score_gate": str(selected_selection.get("sell_opportunity_score_gate", "")),
        "selected_dispatch_power_scale": str(selected_selection.get("dispatch_power_scale", "")),
        "selected_regime_parameter_count": str(len(selected_selection.get("regime_parameters", {}))),
        "selected_validation_profit": str(selected_selection.get("net_profit_after_degradation", "")),
        "selected_validation_max_drawdown": str(selected_selection.get("max_drawdown", "")),
        "spread_validation_profit": str(spread_selection.get("net_profit_after_degradation", "")),
        "spread_validation_max_drawdown": str(spread_selection.get("max_drawdown", "")),
    }
    _attach_split_metrics(
        row=row,
        split_name="test",
        selected_summary=test_selected,
        benchmark_summary=test_spread,
        selected_daily_rows=test_selected_daily_rows,
        benchmark_daily_rows=test_spread_daily_rows,
    )
    return row


def _attach_split_metrics(
    row: dict[str, str],
    split_name: str,
    selected_summary: dict[str, str],
    benchmark_summary: dict[str, str],
    selected_daily_rows: list[dict[str, str]],
    benchmark_daily_rows: list[dict[str, str]],
) -> None:
    selected_profit = float(selected_summary.get("net_profit_after_degradation", "0") or "0")
    benchmark_profit = float(benchmark_summary.get("net_profit_after_degradation", "0") or "0")
    selected_regime_specific_day_share = _regime_specific_day_share(selected_daily_rows)
    regime_delta_summary = _build_regime_delta_summary(selected_daily_rows, benchmark_daily_rows)
    row.update(
        {
            f"{split_name}_selected_profit": _format_number(selected_profit),
            f"{split_name}_selected_max_drawdown": str(selected_summary.get("max_drawdown", "")),
            f"{split_name}_selected_profit_per_traded_mwh": str(selected_summary.get("profit_per_traded_mwh", "")),
            f"{split_name}_selected_traded_days": str(selected_summary.get("traded_days", "")),
            f"{split_name}_selected_opportunity_fallback_days": str(selected_summary.get("opportunity_fallback_days", "")),
            f"{split_name}_selected_regime_specific_day_share": _format_number(selected_regime_specific_day_share),
            f"{split_name}_regime_delta_summary": json.dumps(regime_delta_summary, ensure_ascii=False, sort_keys=True),
            f"{split_name}_spread_profit": _format_number(benchmark_profit),
            f"{split_name}_spread_max_drawdown": str(benchmark_summary.get("max_drawdown", "")),
            f"{split_name}_spread_profit_per_traded_mwh": str(benchmark_summary.get("profit_per_traded_mwh", "")),
            f"{split_name}_profit_delta_vs_spread": _format_number(selected_profit - benchmark_profit),
            f"{split_name}_beats_spread": "1" if selected_profit > benchmark_profit else "0",
        }
    )


def _build_summary_payload(
    fold_rows: list[dict[str, str]],
    config: ProjectConfig,
) -> dict[str, object]:
    test_deltas = [float(row["test_profit_delta_vs_spread"]) for row in fold_rows]
    test_wins = sum(int(row["test_beats_spread"]) for row in fold_rows)
    test_non_negative = sum(1 for row in fold_rows if float(row["test_profit_delta_vs_spread"]) >= 0.0)
    stress_rows = [row for row in fold_rows if row.get("stress_test_start", "") != ""]
    stress_deltas = [float(row["stress_test_profit_delta_vs_spread"]) for row in stress_rows]
    stress_wins = sum(int(row["stress_test_beats_spread"]) for row in stress_rows)
    stress_non_negative = sum(1 for row in stress_rows if float(row["stress_test_profit_delta_vs_spread"]) >= 0.0)
    selected_strategy_counts: dict[str, int] = {}
    for row in fold_rows:
        strategy_id = row["selected_deployable_strategy"]
        selected_strategy_counts[strategy_id] = selected_strategy_counts.get(strategy_id, 0) + 1
    test_regime_specific_shares = [
        float(row["test_selected_regime_specific_day_share"])
        for row in fold_rows
        if row.get("test_selected_regime_specific_day_share", "") != ""
    ]
    stress_regime_specific_shares = [
        float(row["stress_test_selected_regime_specific_day_share"])
        for row in fold_rows
        if row.get("stress_test_selected_regime_specific_day_share", "") != ""
    ]

    return {
        "market": config.market.zone,
        "fold_count": len(fold_rows),
        "fold_ids": [row["fold_id"] for row in fold_rows],
        "test_outperformance_rate_vs_spread_threshold": test_wins / len(fold_rows) if fold_rows else 0.0,
        "test_average_profit_delta_vs_spread_threshold": mean(test_deltas) if test_deltas else 0.0,
        "test_positive_delta_folds": test_wins,
        "test_non_negative_delta_folds": test_non_negative,
        "stress_outperformance_rate_vs_spread_threshold": (
            stress_wins / len(stress_rows) if stress_rows else None
        ),
        "stress_average_profit_delta_vs_spread_threshold": mean(stress_deltas) if stress_deltas else None,
        "stress_positive_delta_folds": stress_wins if stress_rows else None,
        "stress_non_negative_delta_folds": stress_non_negative if stress_rows else None,
        "selected_strategy_counts": selected_strategy_counts,
        "selected_regime_specific_day_share": {
            "test": mean(test_regime_specific_shares) if test_regime_specific_shares else 0.0,
            "stress_test": mean(stress_regime_specific_shares) if stress_regime_specific_shares else None,
        },
        "test_regime_delta_summary": _aggregate_fold_regime_delta(fold_rows, "test"),
        "stress_test_regime_delta_summary": _aggregate_fold_regime_delta(fold_rows, "stress_test"),
        "fold_results": fold_rows,
    }


def _build_note_text(summary: dict[str, object]) -> str:
    fold_count = int(summary["fold_count"])
    test_win_rate = float(summary["test_outperformance_rate_vs_spread_threshold"])
    test_avg_delta = float(summary["test_average_profit_delta_vs_spread_threshold"])
    test_non_negative = int(summary.get("test_non_negative_delta_folds", 0))
    stress_win_rate = summary.get("stress_outperformance_rate_vs_spread_threshold")
    stress_avg_delta = summary.get("stress_average_profit_delta_vs_spread_threshold")
    stress_non_negative = summary.get("stress_non_negative_delta_folds")

    lines = [
        "# Rolling Robustness Note",
        "",
        f"- Fold count: {fold_count}",
        f"- Test win rate vs spread_threshold: {test_win_rate:.3f}",
        f"- Average test profit delta vs spread_threshold: {test_avg_delta:.4f}",
        f"- Test non-negative delta folds: {test_non_negative}/{fold_count}",
    ]
    if stress_win_rate is not None and stress_avg_delta is not None:
        lines.append(f"- Stress win rate vs spread_threshold: {float(stress_win_rate):.3f}")
        lines.append(f"- Average stress profit delta vs spread_threshold: {float(stress_avg_delta):.4f}")
    if stress_non_negative is not None:
        lines.append(f"- Stress non-negative delta folds: {int(stress_non_negative)}/{len(summary.get('fold_results', []))}")
    lines.extend(
        [
            "",
            "Interpretation:",
            "- This robustness check re-trains the forecast stack and re-selects only the deployable strategy candidates on each fold validation window.",
            "- Performance is then measured on fold-level unseen test windows, with spread_threshold kept as the benchmark deployable baseline.",
            "- Use the fold table to distinguish broad out-of-sample persistence from a single-window lucky win or a single-regime gain.",
        ]
    )
    return "\n".join(lines) + "\n"


def _select_fold_validation_candidates(
    split_market: dict[str, list[dict[str, str]]],
    config: ProjectConfig,
    adaptive_interval_width_threshold: float,
    side_signal_thresholds: dict[str, float],
    regime_context: dict[str, object] | None,
) -> dict[str, dict[str, str]]:
    selections: list[dict[str, str]] = []
    deployable_ids = set(config.backtest.deployable_strategy_ids)

    spread_selection = backtest_pipeline._select_spread_threshold_parameter(split_market, config)
    spread_capture_selection = backtest_pipeline._select_spread_capture_parameter(split_market, config, side_signal_thresholds)
    if "quantile_conservative" in deployable_ids:
        selections.append(backtest_pipeline._select_quantile_parameter(split_market, config))
    selections.append(spread_selection)
    if "spread_capture_dispatch" in deployable_ids:
        selections.append(spread_capture_selection)
    if "cycle_spread_dispatch" in deployable_ids:
        selections.append(
            backtest_pipeline._select_cycle_spread_parameter(split_market, config, side_signal_thresholds)
        )
    if "scenario_cvar_dispatch" in deployable_ids:
        selections.append(
            backtest_pipeline._select_cvar_parameter(
                split_market,
                config,
                adaptive_interval_width_threshold,
            )
        )
    if "price_band_dispatch" in deployable_ids:
        selections.append(
            backtest_pipeline._select_price_band_parameter(
                split_market,
                config,
                adaptive_interval_width_threshold,
            )
        )
    if "opportunity_gated_band_dispatch" in deployable_ids:
        opportunity_selection = backtest_pipeline._select_opportunity_gated_parameter(
            split_market,
            config,
            adaptive_interval_width_threshold,
            side_signal_thresholds,
            float(spread_selection["parameter_value"]),
            float(spread_selection.get("profit_per_traded_mwh", "0") or "0"),
        )
        opportunity_selection = backtest_pipeline._attach_regime_specific_opportunity_parameters(
            split_market=split_market,
            config=config,
            adaptive_interval_width_threshold=adaptive_interval_width_threshold,
            side_signal_thresholds=side_signal_thresholds,
            base_spread_threshold=float(spread_selection["parameter_value"]),
            baseline_profit_per_traded_mwh=float(spread_selection.get("profit_per_traded_mwh", "0") or "0"),
            global_selection=opportunity_selection,
            regime_context=regime_context,
        )
        selections.append(opportunity_selection)
    selected_deployable = backtest_pipeline._select_deployable_strategy(selections, config)
    return {
        "spread_threshold": spread_selection,
        "selected_deployable": selected_deployable,
    }


def _write_profit_delta_significance_artifacts(
    config: ProjectConfig,
    root_dir: Path,
) -> tuple[Path | None, Path | None, Path | None]:
    daily_results_path = config.backtest.output_dir / backtest_pipeline.DAILY_RESULTS_FILE
    backtest_summary_path = config.backtest.output_dir / backtest_pipeline.SUMMARY_FILE
    if not daily_results_path.exists() or not backtest_summary_path.exists():
        return None, None, None

    daily_rows, _ = _read_csv(daily_results_path)
    backtest_summary = _read_json(backtest_summary_path)
    selected_strategy_id = str(backtest_summary.get("selected_deployable_strategy", ""))
    if not selected_strategy_id:
        return None, None, None

    significance_rows = _build_profit_delta_significance_rows(
        daily_rows=daily_rows,
        selected_strategy_id=selected_strategy_id,
    )
    significance_results_path = config.paths.tables_dir / SIGNIFICANCE_RESULTS_FILE_NAME
    _write_csv(significance_results_path, _fieldnames(significance_rows), significance_rows)

    significance_summary = {
        "market": config.market.zone,
        "selected_deployable_strategy": selected_strategy_id,
        "comparisons": significance_rows,
    }
    significance_summary_path = root_dir / SIGNIFICANCE_SUMMARY_FILE_NAME
    significance_summary_path.write_text(
        json.dumps(significance_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    significance_note_path = config.paths.notes_dir / SIGNIFICANCE_NOTE_FILE_NAME
    significance_note_path.write_text(
        _build_profit_delta_significance_note(significance_summary),
        encoding="utf-8",
    )
    return significance_results_path, significance_summary_path, significance_note_path


def _build_profit_delta_significance_rows(
    daily_rows: list[dict[str, str]],
    selected_strategy_id: str,
) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    for row in daily_rows:
        grouped.setdefault((row["split"], row["date"]), {})[row["strategy_id"]] = row

    rows: list[dict[str, str]] = []
    for split_name in ("validation", "test", "stress_test"):
        for benchmark_strategy_id in SIGNIFICANCE_BENCHMARK_IDS:
            deltas: list[float] = []
            selected_total_profit = 0.0
            benchmark_total_profit = 0.0
            selected_trade_days = 0
            benchmark_trade_days = 0

            for (group_split, _), strategies in sorted(grouped.items()):
                if group_split != split_name:
                    continue
                selected_row = strategies.get(selected_strategy_id)
                benchmark_row = strategies.get(benchmark_strategy_id)
                if selected_row is None or benchmark_row is None:
                    continue
                selected_profit = float(selected_row.get("net_profit_after_degradation", "0") or "0")
                benchmark_profit = float(benchmark_row.get("net_profit_after_degradation", "0") or "0")
                deltas.append(selected_profit - benchmark_profit)
                selected_total_profit += selected_profit
                benchmark_total_profit += benchmark_profit
                if float(selected_row.get("traded_hours", "0") or "0") > 0:
                    selected_trade_days += 1
                if float(benchmark_row.get("traded_hours", "0") or "0") > 0:
                    benchmark_trade_days += 1

            if not deltas:
                continue

            lower_ci, upper_ci = _moving_block_bootstrap_mean_ci(
                deltas,
                block_size=BOOTSTRAP_BLOCK_SIZE_DAYS,
                draws=BOOTSTRAP_DRAWS,
            )
            sign_flip_p_value, sign_flip_method = _paired_sign_flip_p_value(deltas)
            win_days = sum(1 for value in deltas if value > 0.0)
            loss_days = sum(1 for value in deltas if value < 0.0)
            flat_days = len(deltas) - win_days - loss_days
            nonzero_day_count = win_days + loss_days

            rows.append(
                {
                    "split": split_name,
                    "selected_strategy_id": selected_strategy_id,
                    "benchmark_strategy_id": benchmark_strategy_id,
                    "day_count": str(len(deltas)),
                    "nonzero_day_count": str(nonzero_day_count),
                    "win_days": str(win_days),
                    "loss_days": str(loss_days),
                    "flat_days": str(flat_days),
                    "selected_trade_days": str(selected_trade_days),
                    "benchmark_trade_days": str(benchmark_trade_days),
                    "selected_total_profit": _format_number(selected_total_profit),
                    "benchmark_total_profit": _format_number(benchmark_total_profit),
                    "total_profit_delta": _format_number(selected_total_profit - benchmark_total_profit),
                    "mean_daily_delta": _format_number(mean(deltas)),
                    "median_daily_delta": _format_number(median(deltas)),
                    "bootstrap_block_size_days": str(BOOTSTRAP_BLOCK_SIZE_DAYS),
                    "bootstrap_draws": str(BOOTSTRAP_DRAWS),
                    "bootstrap_mean_delta_ci_lower": _format_number(lower_ci),
                    "bootstrap_mean_delta_ci_upper": _format_number(upper_ci),
                    "sign_flip_method": sign_flip_method,
                    "sign_flip_draws": str(SIGN_FLIP_DRAWS),
                    "sign_flip_p_value": _format_number(sign_flip_p_value),
                }
            )
    return rows


def _build_profit_delta_significance_note(summary: dict[str, object]) -> str:
    selected_strategy_id = str(summary.get("selected_deployable_strategy", ""))
    rows = list(summary.get("comparisons", []))
    lines = [
        "# Profit Delta Significance Note",
        "",
        f"- Selected deployable strategy: {selected_strategy_id}",
        f"- Block bootstrap: {BOOTSTRAP_BLOCK_SIZE_DAYS}-day circular bootstrap, {BOOTSTRAP_DRAWS} draws",
        "- Significance diagnostic: paired sign-flip test on daily profit deltas",
        "",
        "Comparisons:",
    ]
    for row in rows:
        lines.append(
            "- "
            + ", ".join(
                (
                    f"split={row.get('split', '')}",
                    f"benchmark={row.get('benchmark_strategy_id', '')}",
                    f"total_delta={row.get('total_profit_delta', '')}",
                    f"nonzero_days={row.get('nonzero_day_count', '')}/{row.get('day_count', '')}",
                    f"bootstrap95=[{row.get('bootstrap_mean_delta_ci_lower', '')}, {row.get('bootstrap_mean_delta_ci_upper', '')}]",
                    f"sign_flip_p={row.get('sign_flip_p_value', '')}",
                )
            )
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- If the bootstrap interval still straddles zero, the current sample does not support a strong claim of stable average daily edge.",
            "- If nonzero delta days are rare, the strategy edge is event-driven rather than uniformly distributed across the window.",
            "- Use this note together with rolling robustness folds: folds test out-of-sample persistence, while this table tests concentration and daily significance on the official window.",
        ]
    )
    return "\n".join(lines) + "\n"


def _moving_block_bootstrap_mean_ci(
    values: list[float],
    block_size: int,
    draws: int,
) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], values[0]

    sample_means: list[float] = []
    rng = random.Random(42)
    value_count = len(values)
    for _ in range(draws):
        sample: list[float] = []
        while len(sample) < value_count:
            start = rng.randrange(value_count)
            for offset in range(block_size):
                sample.append(values[(start + offset) % value_count])
                if len(sample) >= value_count:
                    break
        sample_means.append(mean(sample))
    sample_means.sort()
    lower_index = max(0, int(0.025 * draws) - 1)
    upper_index = min(draws - 1, int(0.975 * draws))
    return sample_means[lower_index], sample_means[upper_index]


def _paired_sign_flip_p_value(values: list[float]) -> tuple[float, str]:
    nonzero_values = [value for value in values if abs(value) > 1e-12]
    if not nonzero_values:
        return 1.0, "degenerate"

    observed = abs(sum(nonzero_values) / len(values))
    if len(nonzero_values) <= SIGN_FLIP_EXACT_LIMIT:
        extreme_count = 0
        total_masks = 1 << len(nonzero_values)
        for mask in range(total_masks):
            signed_sum = 0.0
            for index, value in enumerate(nonzero_values):
                signed_sum += value if (mask >> index) & 1 else -value
            if abs(signed_sum / len(values)) >= observed - 1e-12:
                extreme_count += 1
        return extreme_count / total_masks, "exact"

    rng = random.Random(42)
    extreme_count = 0
    for _ in range(SIGN_FLIP_DRAWS):
        signed_sum = sum(
            (1.0 if rng.random() < 0.5 else -1.0) * value
            for value in nonzero_values
        )
        if abs(signed_sum / len(values)) >= observed - 1e-12:
            extreme_count += 1
    return extreme_count / SIGN_FLIP_DRAWS, "monte_carlo"


def _read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        return list(reader), fieldnames


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fieldnames(rows: list[dict[str, str]]) -> list[str]:
    if not rows:
        return []
    ordered: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                ordered.append(key)
                seen.add(key)
    return ordered


def _window_length_days(window: TimeWindow) -> int:
    return (window.end - window.start).days + 1


def _format_number(value: float) -> str:
    return format(value, ".10g")
