# Daily-Selector Structural Refactor Handoff

## What Changed

`opportunity_gated_band_dispatch` was structurally refactored without changing its public strategy id or report fields.

The new implementation is spread-backbone first:

- spread-threshold dispatch remains the default candidate;
- a cycle/terminal-value opportunity candidate is evaluated beside it;
- terminal SOC value is added inside the 48-hour DP objective;
- opportunity overrides are accepted only when forecast decision value clears a high-confidence margin.

## Current Formal Result

Formal `daily-selector` backtest completed and refreshed the sidecar artifacts.

Selected deployable:

- `opportunity_gated_band_dispatch`

Selected parameters:

- `charge_opportunity_score_gate = 0.4`
- `sell_opportunity_score_gate = 0.6`
- `spread_threshold = 3`
- `price_band_margin = 0`
- `dispatch_power_scale = 1`
- `max_inventory_days = 0`

Validation ranking:

- `opportunity_gated_band_dispatch = 1419.317`
- `quantile_conservative = 1416.097`
- `spread_threshold = 1407.641`

Test ranking:

- `quantile_conservative = 1377.829`
- `spread_threshold = 1367.7465`
- `opportunity_gated_band_dispatch = 1364.1045`

Stress ranking:

- `quantile_conservative = 1173.1785`
- `opportunity_gated_band_dispatch = 1171.332`
- `spread_threshold = 1155.4275`

## Upgrade Decision

This sidecar is now a valid formal candidate on the configured validation selection metric.

It should not yet be treated as conclusively superior out of sample, because test is still slightly below both main baselines and stress is slightly below `quantile_conservative`.

## Operational Notes

The main bottleneck is runtime, not correctness:

- opportunity parameter search is the slow stage;
- the full namespaced backtest took about 177 minutes after the structural refactor;
- future work should reduce the opportunity grid or add caching before another long iteration.

## Recommended Next Step

Freeze this result as the structural refactor checkpoint, then optimize the opportunity parameter-search runtime before adding more strategy logic.
