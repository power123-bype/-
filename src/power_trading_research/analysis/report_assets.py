from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..backtest.pipeline import BATTERY_SENSITIVITY_FILE, RISK_SENSITIVITY_FILE, STRATEGY_SUMMARY_FILE
from ..config import ProjectConfig
from ..forecast import build_forecast_layouts
from ..viz.manifest import build_figure_paths

TABLE_ASSETS = (
    "forecast_metrics_summary.csv",
    "forecast_ablation_summary.csv",
    "strategy_backtest_summary.csv",
    "risk_sensitivity_summary.csv",
    "battery_sensitivity_summary.csv",
)

NOTE_ASSETS = (
    "thesis_outline.md",
    "defense_storyline.md",
    "chapter_notes.md",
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
    strategy_rows = _build_backtest_table(config.backtest.output_dir / STRATEGY_SUMMARY_FILE, config.market.zone)
    risk_rows = _build_backtest_table(config.backtest.output_dir / RISK_SENSITIVITY_FILE, config.market.zone)
    battery_rows = _build_backtest_table(config.backtest.output_dir / BATTERY_SENSITIVITY_FILE, config.market.zone)
    source_comparison = _read_optional_json(config.data_sources.comparison_report)

    _write_csv(table_map["forecast_metrics_summary.csv"], _fieldnames(forecast_rows), forecast_rows)
    _write_csv(table_map["forecast_ablation_summary.csv"], _fieldnames(forecast_ablation_rows), forecast_ablation_rows)
    _write_csv(table_map["strategy_backtest_summary.csv"], _fieldnames(strategy_rows), strategy_rows)
    _write_csv(table_map["risk_sensitivity_summary.csv"], _fieldnames(risk_rows), risk_rows)
    _write_csv(table_map["battery_sensitivity_summary.csv"], _fieldnames(battery_rows), battery_rows)

    backtest_summary = _read_json(config.backtest.output_dir / BACKTEST_SUMMARY_NAME)
    note_payloads = _build_note_payloads(
        config=config,
        manifest=manifest,
        forecast_rows=forecast_rows,
        strategy_rows=strategy_rows,
        risk_rows=risk_rows,
        battery_rows=battery_rows,
        backtest_summary=backtest_summary,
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
            "strategy_backtest_summary.csv": len(strategy_rows),
            "risk_sensitivity_summary.csv": len(risk_rows),
            "battery_sensitivity_summary.csv": len(battery_rows),
        },
        "best_validation_forecast_model": _best_forecast_row(forecast_rows, split="validation", metric="mae"),
        "best_test_forecast_model": _best_forecast_row(forecast_rows, split="test", metric="mae"),
        "best_stress_test_forecast_model": _best_forecast_row(forecast_rows, split="stress_test", metric="mae"),
        "best_test_strategy": _best_strategy_row(strategy_rows, split="test"),
        "best_test_deployable_strategy": _best_strategy_row(strategy_rows, split="test", exclude_oracle=True),
        "best_stress_test_strategy": _best_strategy_row(strategy_rows, split="stress_test"),
        "best_stress_test_deployable_strategy": _best_strategy_row(
            strategy_rows,
            split="stress_test",
            exclude_oracle=True,
        ),
        "data_source_summary": _build_source_summary(source_comparison),
        "backtest_summary": backtest_summary,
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
                    "prediction_interval_coverage": _format_nullable(metrics.get("prediction_interval_coverage")),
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


def _build_backtest_table(path: Path, market: str) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing backtest artifact: {path}")
    rows = _read_csv(path)
    for row in rows:
        row.setdefault("market", market)
    return rows


def _build_note_payloads(
    config: ProjectConfig,
    manifest: ReportAssetManifest,
    forecast_rows: list[dict[str, str]],
    strategy_rows: list[dict[str, str]],
    risk_rows: list[dict[str, str]],
    battery_rows: list[dict[str, str]],
    backtest_summary: dict[str, object],
    source_comparison: dict[str, object] | None,
) -> dict[Path, str]:
    best_validation_model = _best_forecast_row(forecast_rows, split="validation", metric="mae")
    best_test_model = _best_forecast_row(forecast_rows, split="test", metric="mae")
    best_stress_model = _best_forecast_row(forecast_rows, split="stress_test", metric="mae")
    best_test_strategy = _best_strategy_row(strategy_rows, split="test")
    best_test_deployable = _best_strategy_row(strategy_rows, split="test", exclude_oracle=True)
    best_stress_strategy = _best_strategy_row(strategy_rows, split="stress_test")
    best_stress_deployable = _best_strategy_row(strategy_rows, split="stress_test", exclude_oracle=True)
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

    thesis_outline = f"""# Thesis Outline Notes

## Study Framing
- Title: Day-Ahead Electricity Price Forecasting and Risk-Constrained Battery Arbitrage
- Market: Danish west price zone ({config.market.zone}), not Danish east.
- Core workflow: forecast next-day hourly day-ahead prices, pass the predicted price path into the battery scheduler, and evaluate realized profit, volatility, and drawdown under real prices.

## Data and Experimental Design
- Final dataset construction: OPSD baseline plus ENTSO-E enhanced data, merged into `dk1_master_dataset.csv`.
- Source-selection rule: prefer ENTSO-E and fill remaining gaps with OPSD.
- Thesis-chain columns: {thesis_chain_columns or 'not available in the comparison report'}.
- ENTSO-E fields added beyond OPSD: {entsoe_new_fields or 'not available in the comparison report'}.
- Forecast-safe raw inputs: {forecast_safe_text}.
- Battery specification: {config.battery.energy_capacity_mwh} MWh / {config.battery.power_capacity_mw} MW with degradation cost {config.backtest.degradation_cost_eur_per_mwh} EUR/MWh.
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
- Skipped non-24-hour days: {skipped_days}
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

6. Sensitivity results
- Best normal-test risk multiplier: {_risk_sentence(best_risk_test)}
- Best stress-test risk multiplier: {_risk_sentence(best_risk_stress)}
- Best normal-test battery scale: {_battery_sentence(best_battery_test)}
- Best stress-test battery scale: {_battery_sentence(best_battery_stress)}

## Tables to Show First
- `forecast_metrics_summary.csv`
- `strategy_backtest_summary.csv`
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
- Decision task: optimize daily charge-discharge schedules under capacity, power, efficiency, terminal-SOC, and degradation-cost constraints.
- Degradation cost is inside the objective function at {config.backtest.degradation_cost_eur_per_mwh} EUR/MWh.
- The risk layer is represented by point forecasts, quantile forecasts, and sensitivity analysis.

## Results Chapter
- Best normal-test model: {_forecast_sentence(best_test_model)}
- Best stress-test model: {_forecast_sentence(best_stress_model)}
- Best normal-test deployable strategy: {_strategy_sentence(best_test_deployable)}
- Best stress-test deployable strategy: {_strategy_sentence(best_stress_deployable)}
- Skipped non-24-hour days: {skipped_days}

## Points to State Explicitly
- `oracle` is an upper bound, not a deployable strategy.
- If the conservative quantile strategy stays inactive, that needs to be explained as a risk-preference outcome rather than presented as a generic strength.
- Some ENTSO-E wind-forecast columns still have historical gaps; the master dataset handles them with field-level fallback logic.

## Reserved Figure Files
{figure_lines}
"""

    return {
        manifest.note_files[0]: thesis_outline,
        manifest.note_files[1]: defense_storyline,
        manifest.note_files[2]: chapter_notes,
    }


def _best_forecast_row(
    forecast_rows: list[dict[str, str]],
    split: str,
    metric: str,
) -> dict[str, str] | None:
    candidates = [
        row for row in forecast_rows
        if row.get("split") == split and _to_float(row.get(metric)) is not None
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda row: float(row[metric]))


def _best_strategy_row(
    strategy_rows: list[dict[str, str]],
    split: str,
    exclude_oracle: bool = False,
) -> dict[str, str] | None:
    candidates = [
        row for row in strategy_rows
        if row.get("split") == split and _to_float(row.get("total_profit")) is not None
    ]
    if exclude_oracle:
        candidates = [row for row in candidates if row.get("strategy_id") != "oracle"]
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
