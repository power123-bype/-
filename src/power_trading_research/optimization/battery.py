from __future__ import annotations

from dataclasses import dataclass

from ..config import BatterySpec

DISPATCH_FIELDS = ('charge', 'discharge', 'soc', 'daily_profit', 'hourly_degradation_cost')


@dataclass(frozen=True)
class DispatchSchema:
    horizon_hours: int
    output_fields: tuple[str, ...]


def validate_battery_spec(spec: BatterySpec) -> list[str]:
    issues: list[str] = []
    if spec.energy_capacity_mwh <= 0:
        issues.append('Battery energy capacity must be positive.')
    if spec.power_capacity_mw <= 0:
        issues.append('Battery power capacity must be positive.')
    if not 0 < spec.charge_efficiency <= 1:
        issues.append('Charge efficiency must be within (0, 1].')
    if not 0 < spec.discharge_efficiency <= 1:
        issues.append('Discharge efficiency must be within (0, 1].')
    if not 0 <= spec.initial_soc_mwh <= spec.energy_capacity_mwh:
        issues.append('Initial SOC must be within [0, energy_capacity_mwh].')
    if spec.terminal_soc_policy != 'equal_to_initial':
        issues.append("Framework v1 only supports terminal_soc_policy='equal_to_initial'.")
    return issues


def build_dispatch_schema(horizon_hours: int = 24) -> DispatchSchema:
    return DispatchSchema(horizon_hours=horizon_hours, output_fields=DISPATCH_FIELDS)
