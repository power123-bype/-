from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path

from ..backtest import pipeline as backtest_pipeline
from ..config import ProjectConfig
from ..robustness import pipeline as robustness_pipeline

SUMMARY_TABLE_NAME = "thesis_core_eval_summary.csv"
SUMMARY_JSON_NAME = "thesis_core_eval_summary.json"
NOTE_NAME = "thesis_core_eval_note.md"
THESIS_HEAD_CANDIDATE_IDS = ("quantile_conservative", "spread_threshold")


@dataclass(frozen=True)
class ThesisCoreEvalResult:
    summary_table_path: Path
    summary_json_path: Path
    note_path: Path
    scenario_count: int


def run_thesis_core_eval(config: ProjectConfig) -> ThesisCoreEvalResult:
    config.paths.tables_dir.mkdir(parents=True, exist_ok=True)
    config.paths.notes_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    for scenario in _build_scenarios(config):
        scenario_config = scenario["config"]
        point_rows, quantile_rows = backtest_pipeline._load_prediction_rows(scenario_config)
        split_market = backtest_pipeline._build_split_market_inputs(point_rows, quantile_rows)
        side_signal_thresholds = backtest_pipeline._load_side_signal_thresholds(scenario_config)
        adaptive_interval_width_threshold = backtest_pipeline._compute_interval_width_threshold(split_market, scenario_config)
        regime_context = backtest_pipeline._build_regime_context(split_market, scenario_config)
        deployable, selection_scope = _select_thesis_head_deployable(
            split_market=split_market,
            config=scenario_config,
        )
        runtime_args = robustness_pipeline._selection_runtime_args(deployable["strategy_id"], deployable)
        max_inventory_days = int(float(deployable.get("max_inventory_days", "0") or "0"))

        result_row = {
            "scenario_id": scenario["scenario_id"],
            "scenario_label": scenario["scenario_label"],
            "degradation_accounting_mode": scenario_config.backtest.degradation_accounting_mode,
            "degradation_cost_source": scenario_config.backtest.degradation_cost_source,
            "degradation_cost_eur_per_mwh": _format_number(scenario_config.backtest.degradation_cost_eur_per_mwh),
            "selected_deployable_strategy": str(deployable.get("strategy_id", "")),
            "selected_parameter_name": str(deployable.get("parameter_name", "")),
            "selected_parameter_value": str(deployable.get("parameter_value", "")),
            "selection_scope": selection_scope,
        }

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
            result_row[f"{split_name}_net_profit_after_degradation"] = str(summary.get("net_profit_after_degradation", ""))
            result_row[f"{split_name}_total_degradation_cost"] = str(summary.get("total_degradation_cost", ""))
            result_row[f"{split_name}_throughput_mwh"] = str(summary.get("throughput_mwh", ""))
            result_row[f"{split_name}_profit_per_traded_mwh"] = str(summary.get("profit_per_traded_mwh", ""))

        rows.append(result_row)

    summary_table_path = config.paths.tables_dir / SUMMARY_TABLE_NAME
    _write_csv(summary_table_path, rows)
    recommendation = _recommend(rows)

    summary_json_path = config.paths.tables_dir.parent / SUMMARY_JSON_NAME
    summary_json_path.write_text(
        json.dumps({"rows": rows, "recommendation": recommendation}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    note_path = config.paths.notes_dir / NOTE_NAME
    note_path.write_text(_build_note(rows, recommendation), encoding="utf-8")
    return ThesisCoreEvalResult(
        summary_table_path=summary_table_path,
        summary_json_path=summary_json_path,
        note_path=note_path,
        scenario_count=len(rows),
    )


def _build_scenarios(config: ProjectConfig) -> list[dict[str, object]]:
    return [
        _scenario(config, "base_case", "discharge_only + 15 EUR/MWh", "discharge_only", "manual", 15.0),
        _scenario(config, "conservative_case", "both_side_throughput + 25 EUR/MWh", "both_side_throughput", "manual", 25.0),
        _scenario(config, "upper_bound", "discharge_only + 0 EUR/MWh", "discharge_only", "manual", 0.0),
    ]


def _scenario(
    config: ProjectConfig,
    scenario_id: str,
    scenario_label: str,
    mode: str,
    source: str,
    cost: float,
) -> dict[str, object]:
    backtest = replace(
        config.backtest,
        degradation_accounting_mode=mode,
        degradation_cost_source=source,
        degradation_cost_eur_per_mwh=cost,
        charge_opportunity_score_gate_grid=(0.4,),
        sell_opportunity_score_gate_grid=(0.5,),
        price_band_margin_grid_eur_per_mwh=(0.0,),
        dispatch_power_scale_grid=(1.0,),
        max_inventory_days_grid=(2,),
    )
    return {
        "scenario_id": scenario_id,
        "scenario_label": scenario_label,
        "config": replace(config, backtest=backtest),
    }


def _recommend(rows: list[dict[str, str]]) -> dict[str, str]:
    by_id = {row["scenario_id"]: row for row in rows}
    base = by_id.get("base_case")
    conservative = by_id.get("conservative_case")
    if base is None or conservative is None:
        return {"recommended_scenario": "", "reason": "missing scenarios"}

    base_test = float(base.get("test_net_profit_after_degradation", "0") or "0")
    base_stress = float(base.get("stress_test_net_profit_after_degradation", "0") or "0")
    conservative_test = float(conservative.get("test_net_profit_after_degradation", "0") or "0")
    conservative_stress = float(conservative.get("stress_test_net_profit_after_degradation", "0") or "0")
    if base_test >= conservative_test and base_stress >= conservative_stress:
        return {
            "recommended_scenario": "base_case",
            "reason": "Base case dominates conservative case on both test and stress_test in the lightweight core evaluation.",
        }
    return {
        "recommended_scenario": "conservative_case",
        "reason": "Conservative case still wins on at least one out-of-sample split in the lightweight core evaluation.",
    }


def _build_note(rows: list[dict[str, str]], recommendation: dict[str, str]) -> str:
    lines = [
        "# Thesis Core Eval Note",
        "",
        "## Core Scenario Comparison",
    ]
    for row in rows:
        lines.append(
            f"- {row['scenario_label']}: selected={row['selected_deployable_strategy']}, "
            f"scope={row.get('selection_scope', '')}, "
            f"validation={row['validation_net_profit_after_degradation']}, "
            f"test={row['test_net_profit_after_degradation']}, "
            f"stress_test={row['stress_test_net_profit_after_degradation']}"
        )
    lines.extend(
        [
            "",
            "## Recommendation",
            f"- Recommended thesis scenario: {recommendation.get('recommended_scenario', '')}",
            f"- Reason: {recommendation.get('reason', '')}",
            f"- This harness uses a thesis head shortlist: {', '.join(THESIS_HEAD_CANDIDATE_IDS)}.",
            "- It does not replace the full backtest; it exists to keep thesis-stage comparisons fast and stable.",
        ]
    )
    return "\n".join(lines) + "\n"


def _select_thesis_head_deployable(
    *,
    split_market: dict[str, list[dict[str, str]]],
    config: ProjectConfig,
) -> tuple[dict[str, str], str]:
    quantile_selection = backtest_pipeline._select_quantile_parameter(split_market, config)
    spread_selection = backtest_pipeline._select_spread_threshold_parameter(split_market, config)
    deployable = backtest_pipeline._select_deployable_strategy(
        [quantile_selection, spread_selection],
        config,
    )
    return deployable, ",".join(THESIS_HEAD_CANDIDATE_IDS)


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


def _format_number(value: float) -> str:
    return f"{value:.10g}"
