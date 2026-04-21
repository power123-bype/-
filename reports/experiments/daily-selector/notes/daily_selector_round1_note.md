# Daily-Selector Round 1 Note

## Scope

This first-round `daily-selector` sidecar change only modifies the day-level fallback rule inside `opportunity_gated_band_dispatch`. It does not introduce a new strategy id, does not change the shared harness, and does not enter the formal `deployable_strategy_ids`.

## What Changed

The original fallback rule was mainly triggered by a low-price trap pattern:

- at least 2 predicted low-price hours;
- at least 3 charge-gated hours;
- at most 1 sell-gated hour;
- limited point-price range.

The new rule keeps the low-price trap premise but replaces the coarse point-range check with two stronger execution-side checks:

- `future sell sufficiency`
  - after charge-admissible hours appear, there must be at least 2 future sell-gated hours and at least 2 charge-admissible hours with future sell support;
- `cycle margin sufficiency`
  - the best supported future sell price must imply a cycle margin at least as large as the existing entry requirement `spread_threshold + price_band_margin`.

In code terms, fallback is now triggered when:

- there are enough low-price / charge-admissible signals to create a trap pattern; and
- either sell-side support is too weak, or supported cycle margin is still too thin.

The strategy keeps `opportunity_gated_band_dispatch` when:

- the day does not look like a low-price trap; or
- future sell support is sufficient; and
- the best supported cycle margin clears the existing entry requirement.

## Direction of Change

This note compares `opportunity_gated_band_dispatch` in the original baseline versus the `daily-selector` sidecar.

### Test

- `net_profit_after_degradation`: `24.6265 -> 1176.6445`
- `traded_days`: `17 -> 141`
- `profit_per_traded_mwh`: `2.1139 -> 5.7425`
- `opportunity_fallback_days`: `4 -> 9`

### Stress Test

- `net_profit_after_degradation`: `10.9755 -> 946.805`
- `traded_days`: `1 -> 126`
- `profit_per_traded_mwh`: `24.39 -> 5.7400`
- `opportunity_fallback_days`: `44 -> 48`

## Interpretation

The main effect is not that fallback becomes dramatically more frequent. The more important effect is that fallback becomes more selective and more economically grounded: the strategy now falls back when buy-side opportunity is present but future sell support or supported cycle margin is not convincing enough.

This is more consistent with the thesis diagnosis that the current gap is driven by insufficient qualified trading frequency rather than by forecast error alone. The sidecar change substantially increases traded days and total profit for `opportunity_gated_band_dispatch`, while keeping fallback available on structurally weak days.

## Current Position Relative to the Formal Main Line

Even after this first-round sidecar improvement, the formally selected deployable strategy in the namespaced backtest remains `quantile_conservative`.

On the `test` split:

- `quantile_conservative`: `1377.829`
- `spread_threshold`: `1367.7465`
- `opportunity_gated_band_dispatch` after the sidecar change: `1176.6445`

So the current conclusion is:

- this change successfully repairs a large part of the original under-trading problem inside `opportunity_gated_band_dispatch`;
- however, it does not yet outperform the current formal benchmark.

## Thesis Relevance

Yes, this change is more aligned with the thesis goal of repairing insufficient trading frequency.

It does so in a controlled way:

- without expanding the public interface;
- without changing the shared evaluation schema;
- without touching the canonical input;
- and without prematurely promoting the sidecar line into the formal deployable candidate set.
