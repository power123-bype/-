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
- Validation: Validation: lightgbm_point (backend=lightgbm_regression, MAE=2.451004635, RMSE=4.019193233)
- Normal test: Normal test: lightgbm_quantile (backend=lightgbm_quantile, MAE=2.041404494, RMSE=3.329058949)
- Stress test: Stress test: linear_baseline (backend=ordinary_least_squares, MAE=2.485278727, RMSE=3.859091527)

5. Arbitrage findings
- Normal-test upper bound: Normal test: oracle (total_profit=1792.76, max_drawdown=29.6505, total_degradation_cost=2100.75)
- Normal-test deployable strategy: Normal test: quantile_conservative (total_profit=1377.829, max_drawdown=37.2865, total_degradation_cost=1832.25)
- Stress-test upper bound: Stress test: oracle (total_profit=1653.03, max_drawdown=24.573, total_degradation_cost=1870.5)
- Stress-test deployable strategy: Stress test: quantile_conservative (total_profit=1173.1785, max_drawdown=18.646, total_degradation_cost=1431)
- Validation-selected deployable strategy: opportunity_gated_band_dispatch (charge_opportunity_score_gate=0.4)
- Out-of-sample persistence: present, with test outperformance rate 0.67 versus spread_threshold across robustness folds
- Trade concentration: moderately concentrated, with top-3 days explaining about 0.53 of positive profit delta
- Regime-aware sizing: active, but robustness share is not available

6. Sensitivity results
- Best normal-test risk multiplier: Normal test: multiplier=1 (total_profit=997.215)
- Best stress-test risk multiplier: Stress test: multiplier=1 (total_profit=855.2)
- Best normal-test battery scale: Normal test: scale=2 (2 MWh / 1 MW, total_profit=1987.765)
- Best stress-test battery scale: Stress test: scale=2 (2 MWh / 1 MW, total_profit=1710.4)

## Tables to Show First
- `forecast_metrics_summary.csv`
- `forecast_metric_profit_ranking_summary.csv`
- `strategy_backtest_summary.csv`
- `strategy_regime_summary.csv`
- `low_price_utilization_summary.csv`
- `profit_delta_by_regime.csv`
- `trade_concentration_summary.csv`
- `deployable_regime_parameter_summary.csv`
- `risk_sensitivity_summary.csv`
- `battery_sensitivity_summary.csv`
- `source_comparison.json`

## Figure Placeholders
- The repository already reserves 13 figure filenames for the final write-up.
