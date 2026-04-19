# Thesis Core Eval Note

## Core Scenario Comparison
- discharge_only + 15 EUR/MWh: selected=quantile_conservative, scope=quantile_conservative,spread_threshold, validation=1416.097, test=1377.829, stress_test=1173.1785
- both_side_throughput + 25 EUR/MWh: selected=quantile_conservative, scope=quantile_conservative,spread_threshold, validation=117.241, test=36.32, stress_test=-6.243
- discharge_only + 0 EUR/MWh: selected=quantile_conservative, scope=quantile_conservative,spread_threshold, validation=4374.8115, test=4551.7215, stress_test=3990.769

## Recommendation
- Recommended thesis scenario: base_case
- Reason: Base case dominates conservative case on both test and stress_test in the lightweight core evaluation.
- This harness uses a thesis head shortlist: quantile_conservative, spread_threshold.
- It does not replace the full backtest; it exists to keep thesis-stage comparisons fast and stable.
