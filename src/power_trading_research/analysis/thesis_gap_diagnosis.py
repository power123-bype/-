from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from ..backtest import pipeline as backtest_pipeline
from ..config import ProjectConfig
from ..robustness import pipeline as robustness_pipeline
from . import thesis_core_eval

SCENARIO_SUMMARY_TABLE_NAME = "thesis_gap_scenario_summary.csv"
GAP_TABLE_NAME = "thesis_gap_split_comparison.csv"
SUMMARY_JSON_NAME = "thesis_gap_summary.json"
NOTE_NAME = "thesis_gap_diagnosis.md"


@dataclass(frozen=True)
class ThesisGapDiagnosisResult:
    scenario_summary_table_path: Path
    gap_table_path: Path
    summary_json_path: Path
    note_path: Path
    scenario_count: int


def run_thesis_gap_diagnosis(config: ProjectConfig) -> ThesisGapDiagnosisResult:
    config.paths.tables_dir.mkdir(parents=True, exist_ok=True)
    config.paths.notes_dir.mkdir(parents=True, exist_ok=True)

    scenarios = [
        thesis_core_eval._scenario(config, "base_case", "discharge_only + 15 EUR/MWh", "discharge_only", "manual", 15.0),
        thesis_core_eval._scenario(config, "upper_bound", "discharge_only + 0 EUR/MWh", "discharge_only", "manual", 0.0),
    ]
    scenario_rows: list[dict[str, str]] = []
    by_id_and_split: dict[tuple[str, str], dict[str, str]] = {}

    for scenario in scenarios:
        scenario_config = scenario["config"]
        point_rows, quantile_rows = backtest_pipeline._load_prediction_rows(scenario_config)
        split_market = backtest_pipeline._build_split_market_inputs(point_rows, quantile_rows)
        adaptive_interval_width_threshold = backtest_pipeline._compute_interval_width_threshold(split_market, scenario_config)
        deployable, selection_scope = thesis_core_eval._select_thesis_head_deployable(
            split_market=split_market,
            config=scenario_config,
        )
        runtime_args = robustness_pipeline._selection_runtime_args(deployable["strategy_id"], deployable)
        max_inventory_days = int(float(deployable.get("max_inventory_days", "0") or "0"))

        for split_name in ("validation", "test", "stress_test"):
            summary = backtest_pipeline._evaluate_strategy_parameter(
                split_market=split_market,
                split_name=split_name,
                strategy_id=str(deployable["strategy_id"]),
                battery_spec=scenario_config.battery,
                config=scenario_config,
                risk_multiplier=float(runtime_args["risk_multiplier"]),
                spread_threshold=float(runtime_args["spread_threshold"]),
                cvar_lambda=float(runtime_args["cvar_lambda"]),
                price_band_margin=float(runtime_args["price_band_margin"]),
                opportunity_score_gate=float(runtime_args["opportunity_score_gate"]),
                charge_opportunity_score_gate=float(runtime_args["charge_opportunity_score_gate"]),
                sell_opportunity_score_gate=float(runtime_args["sell_opportunity_score_gate"]),
                dispatch_power_scale=float(runtime_args["dispatch_power_scale"]),
                max_inventory_days=max_inventory_days,
                parameter_name=str(runtime_args["parameter_name"]),
                parameter_value=float(runtime_args["parameter_value"]),
                adaptive_interval_width_threshold=adaptive_interval_width_threshold,
            )
            row = {
                "scenario_id": str(scenario["scenario_id"]),
                "scenario_label": str(scenario["scenario_label"]),
                "split": split_name,
                "selected_deployable_strategy": str(deployable.get("strategy_id", "")),
                "selected_parameter_name": str(deployable.get("parameter_name", "")),
                "selected_parameter_value": str(deployable.get("parameter_value", "")),
                "selection_scope": selection_scope,
                "net_profit_after_degradation": str(summary.get("net_profit_after_degradation", "")),
                "gross_profit_before_degradation": str(summary.get("gross_profit_before_degradation", "")),
                "total_degradation_cost": str(summary.get("total_degradation_cost", "")),
                "throughput_mwh": str(summary.get("throughput_mwh", "")),
                "profit_per_traded_mwh": str(summary.get("profit_per_traded_mwh", "")),
                "traded_hours": str(summary.get("traded_hours", "")),
                "traded_days": str(summary.get("traded_days", "")),
                "charged_hours_actual_lt_0": str(summary.get("charged_hours_actual_lt_0", "")),
                "charged_hours_actual_le_5": str(summary.get("charged_hours_actual_le_5", "")),
                "charged_energy_actual_lt_0_mwh": str(summary.get("charged_energy_actual_lt_0_mwh", "")),
                "charged_energy_actual_le_5_mwh": str(summary.get("charged_energy_actual_le_5_mwh", "")),
                "missed_negative_price_hours": str(summary.get("missed_negative_price_hours", "")),
                "missed_low_price_hours": str(summary.get("missed_low_price_hours", "")),
                "negative_price_utilization": str(summary.get("negative_price_utilization", "")),
                "low_price_utilization": str(summary.get("low_price_utilization", "")),
            }
            scenario_rows.append(row)
            by_id_and_split[(str(scenario["scenario_id"]), split_name)] = row

    gap_rows = _build_gap_rows(by_id_and_split)

    scenario_summary_table_path = config.paths.tables_dir / SCENARIO_SUMMARY_TABLE_NAME
    gap_table_path = config.paths.tables_dir / GAP_TABLE_NAME
    _write_csv(scenario_summary_table_path, scenario_rows)
    _write_csv(gap_table_path, gap_rows)

    summary_json_path = config.paths.tables_dir.parent / SUMMARY_JSON_NAME
    summary_payload = {
        "scenario_rows": scenario_rows,
        "gap_rows": gap_rows,
        "recommendation": _recommend_from_gap(gap_rows),
    }
    summary_json_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    note_path = config.paths.notes_dir / NOTE_NAME
    note_path.write_text(_build_note(scenario_rows, gap_rows, summary_payload["recommendation"]), encoding="utf-8")
    return ThesisGapDiagnosisResult(
        scenario_summary_table_path=scenario_summary_table_path,
        gap_table_path=gap_table_path,
        summary_json_path=summary_json_path,
        note_path=note_path,
        scenario_count=len(scenarios),
    )

def _build_gap_rows(by_id_and_split: dict[tuple[str, str], dict[str, str]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for split_name in ("validation", "test", "stress_test"):
        base_row = by_id_and_split.get(("base_case", split_name))
        upper_row = by_id_and_split.get(("upper_bound", split_name))
        if base_row is None or upper_row is None:
            continue
        base_profit = _to_float(base_row.get("net_profit_after_degradation"))
        upper_profit = _to_float(upper_row.get("net_profit_after_degradation"))
        base_degradation = _to_float(base_row.get("total_degradation_cost"))
        upper_degradation = _to_float(upper_row.get("total_degradation_cost"))
        base_throughput = _to_float(base_row.get("throughput_mwh"))
        upper_throughput = _to_float(upper_row.get("throughput_mwh"))
        base_traded_days = _to_float(base_row.get("traded_days"))
        upper_traded_days = _to_float(upper_row.get("traded_days"))
        base_missed_low = _to_float(base_row.get("missed_low_price_hours"))
        upper_missed_low = _to_float(upper_row.get("missed_low_price_hours"))
        base_low_util = _to_float(base_row.get("low_price_utilization"))
        upper_low_util = _to_float(upper_row.get("low_price_utilization"))

        profit_gap = upper_profit - base_profit
        base_capture = 0.0 if upper_profit <= 0 else base_profit / upper_profit
        degradation_gap = base_degradation - upper_degradation
        throughput_gap = upper_throughput - base_throughput
        traded_day_gap = upper_traded_days - base_traded_days
        missed_low_gap = base_missed_low - upper_missed_low
        low_util_gap = upper_low_util - base_low_util
        rows.append(
            {
                "split": split_name,
                "base_case_profit": _format_number(base_profit),
                "upper_bound_profit": _format_number(upper_profit),
                "profit_gap": _format_number(profit_gap),
                "base_capture_vs_upper_bound": _format_number(base_capture),
                "base_case_degradation_cost": _format_number(base_degradation),
                "upper_bound_degradation_cost": _format_number(upper_degradation),
                "degradation_gap": _format_number(degradation_gap),
                "base_case_throughput_mwh": _format_number(base_throughput),
                "upper_bound_throughput_mwh": _format_number(upper_throughput),
                "throughput_gap_mwh": _format_number(throughput_gap),
                "base_case_traded_days": _format_number(base_traded_days),
                "upper_bound_traded_days": _format_number(upper_traded_days),
                "traded_day_gap": _format_number(traded_day_gap),
                "base_case_missed_low_price_hours": _format_number(base_missed_low),
                "upper_bound_missed_low_price_hours": _format_number(upper_missed_low),
                "missed_low_price_gap": _format_number(missed_low_gap),
                "base_case_low_price_utilization": _format_number(base_low_util),
                "upper_bound_low_price_utilization": _format_number(upper_low_util),
                "low_price_utilization_gap": _format_number(low_util_gap),
                "primary_gap_driver": _primary_gap_driver(
                    profit_gap=profit_gap,
                    degradation_gap=degradation_gap,
                    throughput_gap=throughput_gap,
                    traded_day_gap=traded_day_gap,
                    missed_low_gap=missed_low_gap,
                ),
            }
        )
    return rows


def _primary_gap_driver(
    *,
    profit_gap: float,
    degradation_gap: float,
    throughput_gap: float,
    traded_day_gap: float,
    missed_low_gap: float,
) -> str:
    if profit_gap <= 0:
        return "no_gap"
    if degradation_gap >= 0.6 * profit_gap:
        return "degradation_drag"
    if throughput_gap > 0 and traded_day_gap > 0:
        return "insufficient_trading_frequency"
    if missed_low_gap > 0:
        return "missed_low_price_windows"
    return "mixed_or_exit_quality"


def _recommend_from_gap(gap_rows: list[dict[str, str]]) -> dict[str, str]:
    target_rows = [row for row in gap_rows if row.get("split") in {"test", "stress_test"}]
    if not target_rows:
        return {"focus": "", "reason": "missing test/stress rows"}
    drivers = [row.get("primary_gap_driver", "") for row in target_rows]
    if all(driver == "degradation_drag" for driver in drivers):
        return {
            "focus": "strategy should stay under the fixed base-case cost and improve cycle selection; the gap is dominated by degradation drag.",
            "reason": "Both out-of-sample splits show degradation as the main gap driver.",
        }
    if any(driver == "insufficient_trading_frequency" for driver in drivers):
        return {
            "focus": "increase qualified trading frequency under the base-case cost, starting from entry qualification and cycle admissibility.",
            "reason": "At least one out-of-sample split leaves significant profit on the table through lower throughput and fewer traded days.",
        }
    if any(driver == "missed_low_price_windows" for driver in drivers):
        return {
            "focus": "recover missed low-price windows before adding complexity to exit logic.",
            "reason": "At least one out-of-sample split still misses a material share of low-price charging windows.",
        }
    return {
        "focus": "improve exit quality and opportunity scoring under the fixed base-case cost.",
        "reason": "The gap appears mixed after accounting for degradation and trading frequency.",
    }


def _build_note(
    scenario_rows: list[dict[str, str]],
    gap_rows: list[dict[str, str]],
    recommendation: dict[str, str],
) -> str:
    lines = [
        "# Thesis Gap Diagnosis",
        "",
        "## Scenario Snapshot",
    ]
    for row in scenario_rows:
        lines.append(
            f"- {row['scenario_id']} / {row['split']}: strategy={row['selected_deployable_strategy']}, "
            f"profit={row['net_profit_after_degradation']}, degradation={row['total_degradation_cost']}, "
            f"throughput={row['throughput_mwh']}, traded_days={row['traded_days']}, "
            f"missed_low_price_hours={row['missed_low_price_hours']}"
        )
    lines.extend(["", "## Base Case vs Upper Bound Gap"])
    for row in gap_rows:
        lines.append(
            f"- {row['split']}: profit_gap={row['profit_gap']}, base_capture={row['base_capture_vs_upper_bound']}, "
            f"degradation_gap={row['degradation_gap']}, throughput_gap={row['throughput_gap_mwh']}, "
            f"traded_day_gap={row['traded_day_gap']}, missed_low_price_gap={row['missed_low_price_gap']}, "
            f"primary_gap_driver={row['primary_gap_driver']}"
        )
    lines.extend(
        [
            "",
            "## Recommendation",
            f"- Focus: {recommendation.get('focus', '')}",
            f"- Reason: {recommendation.get('reason', '')}",
            "- Use this note to decide the next strategy change under the fixed `discharge_only + 15 EUR/MWh` thesis base case.",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _to_float(value: str | None) -> float:
    if value is None:
        return 0.0
    cleaned = value.strip()
    if cleaned == "":
        return 0.0
    return float(cleaned)


def _format_number(value: float) -> str:
    return format(value, ".10g")
