# Defense Storyline Notes

## One-Sentence Story
- In the Danish west market, test whether day-ahead price forecasts can be converted into realized battery arbitrage value under risk-aware operating rules.

## Suggested Narrative Order
1. Why DK_1
- DK_1 is the Danish west bidding zone, where high wind penetration makes negative-price and spike regimes economically relevant for storage.

2. Why the data layer was redesigned
- The original OPSD-wide table does not provide the day-ahead wind and solar forecasts needed for this thesis.
- The merged master dataset upgrades the feature space from load forecast plus historical price to load forecast plus renewable forecasts plus historical price.

3. Why normal-test and stress-test splits are both necessary
- The normal test measures trading usefulness in relatively stable market conditions.
- The stress test isolates pandemic-era regime shift as a robustness check instead of letting it distort the ordinary test conclusion.

4. Forecasting findings
- Validation: Validation: lightgbm_point (backend=lightgbm_regression, MAE=5.31500637, RMSE=7.601118525)
- Normal test: Normal test: lightgbm_quantile (backend=lightgbm_quantile, MAE=4.453065857, RMSE=6.476334813)
- Stress test: Stress test: linear_baseline (backend=ordinary_least_squares, MAE=5.525191965, RMSE=7.147723489)

5. Arbitrage findings
- Normal-test upper bound: Normal test: oracle (total_profit=51.3315, max_drawdown=0, total_degradation_cost=168.75)
- Normal-test deployable strategy: Normal test: quantile_conservative (total_profit=0, max_drawdown=0, total_degradation_cost=0)
- Stress-test upper bound: Stress test: oracle (total_profit=18.84, max_drawdown=0, total_degradation_cost=137.5)
- Stress-test deployable strategy: Stress test: point_forecast (total_profit=0, max_drawdown=0, total_degradation_cost=0)

6. Sensitivity results
- Best normal-test risk multiplier: Normal test: multiplier=0.5 (total_profit=0)
- Best stress-test risk multiplier: Stress test: multiplier=0 (total_profit=0)
- Best normal-test battery scale: Normal test: scale=0.5 (0.5 MWh / 0.25 MW, total_profit=0)
- Best stress-test battery scale: Stress test: scale=0.5 (0.5 MWh / 0.25 MW, total_profit=0)

## Tables to Show First
- `forecast_metrics_summary.csv`
- `strategy_backtest_summary.csv`
- `risk_sensitivity_summary.csv`
- `battery_sensitivity_summary.csv`
- `source_comparison.json`

## Figure Placeholders
- The repository already reserves 13 figure filenames for the final write-up.
