# Chapter Notes

## Data Chapter
- The official data-source statement is now "OPSD baseline plus ENTSO-E enhanced data feeding a merged master dataset".
- The key added ENTSO-E contribution is day-ahead wind and solar forecast coverage.
- Master-data summary: forecast-safe usable column count = 3, thesis-chain support = yes.

## Methods Chapter
- Forecast task: produce the next-day hourly day-ahead price path.
- Decision task: optimize receding-horizon charge-discharge schedules under capacity, power, efficiency, terminal-SOC, and degradation-cost constraints.
- Degradation cost is inside the objective function with mode `discharge_only` and resolved cost 15 EUR/MWh.
- The risk layer is represented by point forecasts, quantile forecasts, and sensitivity analysis.

## Results Chapter
- Best normal-test model: Normal test: lightgbm_quantile (backend=lightgbm_quantile, MAE=2.041404494, RMSE=3.329058949)
- Best stress-test model: Stress test: linear_baseline (backend=ordinary_least_squares, MAE=2.485278727, RMSE=3.859091527)
- Best normal-test deployable strategy: Normal test: quantile_conservative (total_profit=1377.829, max_drawdown=37.2865, total_degradation_cost=1832.25)
- Best stress-test deployable strategy: Stress test: quantile_conservative (total_profit=1173.1785, max_drawdown=18.646, total_degradation_cost=1431)
- Validation-selected deployable strategy: opportunity_gated_band_dispatch (charge_opportunity_score_gate=0.4)
- Skipped non-24-hour days: 14
- Metric ranking versus profit ranking is summarized in `forecast_metric_profit_ranking_summary.csv`.
- Regime-conditioned strategy results are summarized in `strategy_regime_summary.csv`.
- Low-price charging diagnostics are summarized in `low_price_utilization_summary.csv`.
- Profit deltas by regime are summarized in `profit_delta_by_regime.csv`.
- Edge concentration is summarized in `trade_concentration_summary.csv`.
- Deployable regime parameters are summarized in `deployable_regime_parameter_summary.csv`.

## Points to State Explicitly
- `oracle` is an upper bound, not a deployable strategy.
- Forecast accuracy improved, but trading monetization remains fragile.
- Conservative strategies may avoid losses by not trading, which is a risk-control outcome rather than a generic strength.
- Out-of-sample persistence: present, with test outperformance rate 0.67 versus spread_threshold across robustness folds
- Edge concentration: moderately concentrated, with top-3 days explaining about 0.53 of positive profit delta
- Regime-aware sizing: active, but robustness share is not available
- Some ENTSO-E wind-forecast columns still have historical gaps; the master dataset handles them with field-level fallback logic.

## Reserved Figure Files
- project_overview_framework.png
- market_storage_mechanism.png
- price_time_series_distribution.png
- renewables_load_price_linkage.png
- forecast_comparison.png
- quantile_prediction_interval.png
- feature_importance.png
- storage_soc_profile.png
- dispatch_schedule.png
- cumulative_profit.png
- risk_return_comparison.png
- max_drawdown.png
- parameter_sensitivity.png
