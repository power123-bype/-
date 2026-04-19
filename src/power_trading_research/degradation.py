from __future__ import annotations

from dataclasses import dataclass

from .config import BacktestSpec, BatterySpec

DEGRADATION_ACCOUNTING_MODES = ("both_side_throughput", "discharge_only")
DEGRADATION_COST_SOURCES = ("manual", "capex_derived")


@dataclass(frozen=True)
class ResolvedDegradationSpec:
    accounting_mode: str
    cost_source: str
    configured_cost_eur_per_mwh: float
    resolved_cost_eur_per_mwh: float
    capex_eur_per_kwh: float
    cycle_life_efc: float
    eol_soh: float
    replacement_fraction: float
    resolved_degradation_cost_per_cycle_eur: float
    resolved_degradation_cost_per_mwh_out_eur: float


def resolve_degradation_spec(backtest_spec: BacktestSpec, battery_spec: BatterySpec) -> ResolvedDegradationSpec:
    configured_cost = float(backtest_spec.degradation_cost_eur_per_mwh)
    accounting_mode = backtest_spec.degradation_accounting_mode
    cost_source = backtest_spec.degradation_cost_source

    if accounting_mode not in DEGRADATION_ACCOUNTING_MODES:
        raise ValueError(f"Unsupported degradation_accounting_mode: {accounting_mode}")
    if cost_source not in DEGRADATION_COST_SOURCES:
        raise ValueError(f"Unsupported degradation_cost_source: {cost_source}")

    capex = float(backtest_spec.degradation_capex_eur_per_kwh)
    cycle_life = float(backtest_spec.degradation_cycle_life_efc)
    eol_soh = float(backtest_spec.degradation_eol_soh)
    replacement_fraction = float(backtest_spec.degradation_replacement_fraction)

    if cost_source == "manual":
        resolved_cost = configured_cost
        resolved_cycle_cost = _manual_cycle_cost(resolved_cost, accounting_mode, battery_spec)
    else:
        replacement_cost = capex * 1000.0 * battery_spec.energy_capacity_mwh * replacement_fraction
        resolved_cycle_cost = replacement_cost / cycle_life
        if accounting_mode == "discharge_only":
            resolved_cost = resolved_cycle_cost / max(battery_spec.energy_capacity_mwh, 1e-9)
        else:
            resolved_cost = resolved_cycle_cost / max(2.0 * battery_spec.energy_capacity_mwh, 1e-9)

    resolved_cost_per_mwh_out = resolved_cycle_cost / max(battery_spec.energy_capacity_mwh, 1e-9)
    return ResolvedDegradationSpec(
        accounting_mode=accounting_mode,
        cost_source=cost_source,
        configured_cost_eur_per_mwh=configured_cost,
        resolved_cost_eur_per_mwh=resolved_cost,
        capex_eur_per_kwh=capex,
        cycle_life_efc=cycle_life,
        eol_soh=eol_soh,
        replacement_fraction=replacement_fraction,
        resolved_degradation_cost_per_cycle_eur=resolved_cycle_cost,
        resolved_degradation_cost_per_mwh_out_eur=resolved_cost_per_mwh_out,
    )


def degradation_billed_energy(
    charge_mwh: float,
    discharge_mwh: float,
    accounting_mode: str,
) -> float:
    if accounting_mode == "discharge_only":
        return discharge_mwh
    return charge_mwh + discharge_mwh


def degradation_penalty(
    charge_mwh: float,
    discharge_mwh: float,
    degradation_cost_eur_per_mwh: float,
    accounting_mode: str,
) -> float:
    return degradation_cost_eur_per_mwh * degradation_billed_energy(charge_mwh, discharge_mwh, accounting_mode)


def degradation_reward(
    action: float,
    price_eur_per_mwh: float,
    degradation_cost_eur_per_mwh: float,
    accounting_mode: str,
) -> float:
    charge = max(action, 0.0)
    discharge = max(-action, 0.0)
    gross_reward = discharge * price_eur_per_mwh - charge * price_eur_per_mwh
    return gross_reward - degradation_penalty(charge, discharge, degradation_cost_eur_per_mwh, accounting_mode)


def effective_cycle_margin(
    buy_price: float,
    sell_price: float,
    battery_spec: BatterySpec,
    degradation_cost_eur_per_mwh: float,
    accounting_mode: str,
) -> float:
    round_trip = battery_spec.charge_efficiency * battery_spec.discharge_efficiency
    charge_energy = 1.0
    discharge_energy = round_trip
    return (
        round_trip * sell_price
        - buy_price
        - degradation_penalty(charge_energy, discharge_energy, degradation_cost_eur_per_mwh, accounting_mode)
    )


def degradation_label(spec: ResolvedDegradationSpec) -> str:
    return (
        f"mode={spec.accounting_mode}, "
        f"source={spec.cost_source}, "
        f"configured={spec.configured_cost_eur_per_mwh}EUR/MWh, "
        f"resolved={spec.resolved_cost_eur_per_mwh:.4f}EUR/MWh"
    )


def _manual_cycle_cost(
    resolved_cost_eur_per_mwh: float,
    accounting_mode: str,
    battery_spec: BatterySpec,
) -> float:
    if accounting_mode == "discharge_only":
        return resolved_cost_eur_per_mwh * battery_spec.energy_capacity_mwh
    return resolved_cost_eur_per_mwh * 2.0 * battery_spec.energy_capacity_mwh
