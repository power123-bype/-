from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path

from ..backtest import run_backtest
from ..degradation import resolve_degradation_spec
from ..config import ProjectConfig

SUMMARY_TABLE_NAME = "degradation_sensitivity_summary.csv"
SUMMARY_JSON_NAME = "degradation_sensitivity_summary.json"
NOTE_NAME = "degradation_sensitivity_note.md"


@dataclass(frozen=True)
class DegradationSensitivityResult:
    summary_table_path: Path
    summary_json_path: Path
    note_path: Path
    scenario_count: int


def run_degradation_sensitivity(config: ProjectConfig) -> DegradationSensitivityResult:
    scenario_root = config.backtest.output_dir / "degradation_sensitivity"
    scenario_root.mkdir(parents=True, exist_ok=True)
    config.paths.tables_dir.mkdir(parents=True, exist_ok=True)
    config.paths.notes_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, str]] = []

    for scenario in _build_scenarios(config, scenario_root):
        result = run_backtest(scenario["config"])
        backtest_summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
        strategy_rows = _read_csv(result.strategy_summary_path)
        selected_rows = {
            split_name: _find_selected_split_row(strategy_rows, backtest_summary, split_name)
            for split_name in ("validation", "test", "stress_test")
        }
        degradation_spec = resolve_degradation_spec(scenario["config"].backtest, scenario["config"].battery)
        summary_rows.append(
            {
                "scenario_id": scenario["scenario_id"],
                "scenario_label": scenario["scenario_label"],
                "degradation_accounting_mode": degradation_spec.accounting_mode,
                "degradation_cost_source": degradation_spec.cost_source,
                "degradation_cost_eur_per_mwh": _format(degradation_spec.configured_cost_eur_per_mwh),
                "resolved_degradation_cost_eur_per_mwh": _format(degradation_spec.resolved_cost_eur_per_mwh),
                "resolved_degradation_cost_per_cycle_eur": _format(degradation_spec.resolved_degradation_cost_per_cycle_eur),
                "resolved_degradation_cost_per_mwh_out_eur": _format(degradation_spec.resolved_degradation_cost_per_mwh_out_eur),
                "selected_deployable_strategy": backtest_summary.get("selected_deployable_strategy", ""),
                "selected_parameter_name": str(backtest_summary.get("selected_parameter", {}).get("parameter_name", "")),
                "selected_parameter_value": str(backtest_summary.get("selected_parameter", {}).get("parameter_value", "")),
                "validation_net_profit_after_degradation": _field(selected_rows["validation"], "net_profit_after_degradation"),
                "validation_total_degradation_cost": _field(selected_rows["validation"], "total_degradation_cost"),
                "validation_throughput_mwh": _field(selected_rows["validation"], "throughput_mwh"),
                "validation_profit_per_traded_mwh": _field(selected_rows["validation"], "profit_per_traded_mwh"),
                "test_net_profit_after_degradation": _field(selected_rows["test"], "net_profit_after_degradation"),
                "test_total_degradation_cost": _field(selected_rows["test"], "total_degradation_cost"),
                "test_throughput_mwh": _field(selected_rows["test"], "throughput_mwh"),
                "test_profit_per_traded_mwh": _field(selected_rows["test"], "profit_per_traded_mwh"),
                "stress_test_net_profit_after_degradation": _field(selected_rows["stress_test"], "net_profit_after_degradation"),
                "stress_test_total_degradation_cost": _field(selected_rows["stress_test"], "total_degradation_cost"),
                "stress_test_throughput_mwh": _field(selected_rows["stress_test"], "throughput_mwh"),
                "stress_test_profit_per_traded_mwh": _field(selected_rows["stress_test"], "profit_per_traded_mwh"),
                "scenario_output_dir": str(scenario["config"].backtest.output_dir),
            }
        )

    summary_table_path = config.paths.tables_dir / SUMMARY_TABLE_NAME
    _write_csv(summary_table_path, summary_rows)

    summary_json_path = config.paths.tables_dir.parent / SUMMARY_JSON_NAME
    summary_payload = {
        "scenarios": summary_rows,
        "recommended_base_case": _recommend_base_case(summary_rows),
    }
    summary_json_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    note_path = config.paths.notes_dir / NOTE_NAME
    note_path.write_text(_build_note(summary_rows, summary_payload["recommended_base_case"]), encoding="utf-8")
    return DegradationSensitivityResult(
        summary_table_path=summary_table_path,
        summary_json_path=summary_json_path,
        note_path=note_path,
        scenario_count=len(summary_rows),
    )


def _build_scenarios(config: ProjectConfig, scenario_root: Path) -> list[dict[str, object]]:
    scenarios: list[dict[str, object]] = []
    for value in (0.0, 5.0, 10.0, 15.0, 25.0):
        scenarios.append(
            _scenario_config(
                config=config,
                scenario_root=scenario_root,
                scenario_id=f"discharge_only_manual_{int(value)}",
                scenario_label=f"discharge_only manual {int(value)} EUR/MWh",
                accounting_mode="discharge_only",
                cost_source="manual",
                configured_cost=value,
            )
        )
    scenarios.append(
        _scenario_config(
            config=config,
            scenario_root=scenario_root,
            scenario_id="both_side_manual_25",
            scenario_label="both_side_throughput manual 25 EUR/MWh",
            accounting_mode="both_side_throughput",
            cost_source="manual",
            configured_cost=25.0,
        )
    )
    scenarios.append(
        _scenario_config(
            config=config,
            scenario_root=scenario_root,
            scenario_id="discharge_only_capex_derived",
            scenario_label="discharge_only capex-derived",
            accounting_mode="discharge_only",
            cost_source="capex_derived",
            configured_cost=config.backtest.degradation_cost_eur_per_mwh,
        )
    )
    return scenarios


def _scenario_config(
    config: ProjectConfig,
    scenario_root: Path,
    scenario_id: str,
    scenario_label: str,
    accounting_mode: str,
    cost_source: str,
    configured_cost: float,
) -> dict[str, object]:
    scenario_backtest = replace(
        config.backtest,
        output_dir=scenario_root / scenario_id,
        degradation_accounting_mode=accounting_mode,
        degradation_cost_source=cost_source,
        degradation_cost_eur_per_mwh=configured_cost,
    )
    scenario_config = replace(config, backtest=scenario_backtest)
    return {
        "scenario_id": scenario_id,
        "scenario_label": scenario_label,
        "config": scenario_config,
    }


def _find_selected_split_row(
    strategy_rows: list[dict[str, str]],
    backtest_summary: dict[str, object],
    split_name: str,
) -> dict[str, str] | None:
    selected_strategy = str(backtest_summary.get("selected_deployable_strategy", ""))
    selected_parameter = backtest_summary.get("selected_parameter", {})
    parameter_name = ""
    parameter_value = ""
    if isinstance(selected_parameter, dict):
        parameter_name = str(selected_parameter.get("parameter_name", ""))
        parameter_value = str(selected_parameter.get("parameter_value", ""))

    matches = [
        row for row in strategy_rows
        if row.get("split") == split_name
        and row.get("strategy_id") == selected_strategy
        and row.get("parameter_name", "") == parameter_name
        and row.get("parameter_value", "") == parameter_value
    ]
    if not isinstance(selected_parameter, dict):
        return matches[0] if matches else None

    for field_name in (
        "price_band_margin_eur_per_mwh",
        "charge_opportunity_score_gate",
        "sell_opportunity_score_gate",
        "dispatch_power_scale",
        "max_inventory_days",
    ):
        selected_value = selected_parameter.get(field_name)
        if selected_value in (None, ""):
            continue
        matches = [row for row in matches if str(row.get(field_name, "")) == str(selected_value)]
    return matches[0] if matches else None


def _recommend_base_case(summary_rows: list[dict[str, str]]) -> dict[str, object]:
    base_row = next((row for row in summary_rows if row["scenario_id"] == "discharge_only_manual_15"), None)
    conservative_row = next((row for row in summary_rows if row["scenario_id"] == "both_side_manual_25"), None)
    if base_row is None or conservative_row is None:
        return {"recommended": False, "reason": "missing comparison rows"}

    base_test = float(base_row.get("test_net_profit_after_degradation", "0") or "0")
    base_stress = float(base_row.get("stress_test_net_profit_after_degradation", "0") or "0")
    conservative_test = float(conservative_row.get("test_net_profit_after_degradation", "0") or "0")
    conservative_stress = float(conservative_row.get("stress_test_net_profit_after_degradation", "0") or "0")
    recommended = base_test >= conservative_test and base_stress >= conservative_stress
    reason = (
        "15 discharge-only improves both test and stress_test versus the conservative both-side 25 case."
        if recommended
        else "15 discharge-only does not dominate the conservative both-side 25 case on both out-of-sample splits."
    )
    return {"recommended": recommended, "scenario_id": "discharge_only_manual_15", "reason": reason}


def _build_note(summary_rows: list[dict[str, str]], recommendation: dict[str, object]) -> str:
    lines = [
        "# Degradation Sensitivity Note",
        "",
        "## Scenario Table",
    ]
    for row in summary_rows:
        lines.append(
            f"- {row['scenario_label']}: selected={row['selected_deployable_strategy']}, "
            f"validation={row['validation_net_profit_after_degradation']}, "
            f"test={row['test_net_profit_after_degradation']}, "
            f"stress_test={row['stress_test_net_profit_after_degradation']}, "
            f"resolved_cost={row['resolved_degradation_cost_eur_per_mwh']} EUR/MWh"
        )
    lines.extend(
        [
            "",
            "## Recommendation",
            f"- Recommended thesis base case: {_yes_no(bool(recommendation.get('recommended')))}",
            f"- Reason: {recommendation.get('reason', 'not available')}",
            "- Conservative scenario retained: `both_side_throughput + 25 EUR/MWh`.",
            "- Upper-bound scenario retained: `discharge_only + 0 EUR/MWh`.",
        ]
    )
    return "\n".join(lines) + "\n"


def _field(row: dict[str, str] | None, name: str) -> str:
    if row is None:
        return ""
    return row.get(name, "")


def _format(value: float) -> str:
    return f"{value:.10g}"


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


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
