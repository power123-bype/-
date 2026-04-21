# Daily-Selector Structural Refactor Note

## Scope

This round keeps the existing `daily-selector` sidecar boundary: no new strategy id, no config schema change, no report schema change, and no shared canonical input change.

The only strategy logic change is inside `opportunity_gated_band_dispatch`.

## What Changed

The strategy moved from local hourly opportunity gating to a structural dispatcher:

- the existing spread-threshold cycle remains the default execution backbone;
- `opportunity_gated_band_dispatch` now attaches a terminal SOC valuation to the 48-hour planning DP;
- candidate days compare the spread backbone against the cycle/terminal opportunity candidate using forecast decision value;
- the strategy only overrides the spread backbone when the opportunity candidate clears a high-confidence chooser margin;
- legacy soft-entry protection and day-level fallback are retained, but local per-hour cycle vetoes no longer block otherwise valid spread cycles.

Terminal SOC valuation uses the mean of the top 50% of the tail `q70` prices, net of the selected spread and margin, then converts remaining SOC into conservative future discharge value.

## Validation

Code-level validation passed:

- `python -m unittest tests.test_backtest_pipeline -q`
- `python -m unittest tests.test_backtest_pipeline tests.test_report_assets -q`

Formal namespaced backtest also completed successfully:

- command path: direct `run_backtest(config)` call with `experiment_id = daily-selector`
- runtime: about 177 minutes
- refreshed artifacts: `data/processed/experiments/daily-selector/backtest/`

## Formal Results

The formal selected deployable is now `opportunity_gated_band_dispatch`.

Validation-selected parameter set:

- `charge_opportunity_score_gate = 0.4`
- `sell_opportunity_score_gate = 0.6`
- `spread_threshold = 3`
- `price_band_margin = 0`
- `dispatch_power_scale = 1`
- `max_inventory_days = 0`

Validation:

- `opportunity_gated_band_dispatch`: `1419.317`
- `quantile_conservative`: `1416.097`
- `spread_threshold`: `1407.641`

Test:

- `opportunity_gated_band_dispatch`: `1364.1045`
- `quantile_conservative`: `1377.829`
- `spread_threshold`: `1367.7465`

Stress test:

- `opportunity_gated_band_dispatch`: `1171.332`
- `quantile_conservative`: `1173.1785`
- `spread_threshold`: `1155.4275`

## Interpretation

This structural refactor succeeds on the formal validation selection surface: the sidecar strategy is selected as deployable under the configured metric.

The out-of-sample picture is mixed:

- validation improves enough to beat both primary baselines;
- test remains slightly below both `quantile_conservative` and `spread_threshold`;
- stress test beats `spread_threshold` but remains just below `quantile_conservative`.

The result is a real promotion candidate, but not a final proof that the sidecar dominates out of sample.

## Next Step

Do not add more local gates immediately.

The next work should focus on reducing the runtime of opportunity parameter search and then testing whether the terminal-value chooser remains stable under a smaller, explicit validation protocol.
