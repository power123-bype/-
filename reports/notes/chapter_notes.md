# Chapter Notes

## Data Chapter
- The official data-source statement is now "OPSD baseline plus ENTSO-E enhanced data feeding a merged master dataset".
- The key added ENTSO-E contribution is day-ahead wind and solar forecast coverage.
- Master-data summary: forecast-safe usable column count = 3, thesis-chain support = yes.

## Methods Chapter
- Forecast task: produce the next-day hourly day-ahead price path.
- Decision task: optimize daily charge-discharge schedules under capacity, power, efficiency, terminal-SOC, and degradation-cost constraints.
- Degradation cost is inside the objective function at 25.0 EUR/MWh.
- The risk layer is represented by point forecasts, quantile forecasts, and sensitivity analysis.

## Results Chapter
- Best normal-test model: Normal test: lightgbm_quantile (backend=lightgbm_quantile, MAE=4.453065857, RMSE=6.476334813)
- Best stress-test model: Stress test: linear_baseline (backend=ordinary_least_squares, MAE=5.525191965, RMSE=7.147723489)
- Best normal-test deployable strategy: Normal test: quantile_conservative (total_profit=0, max_drawdown=0, total_degradation_cost=0)
- Best stress-test deployable strategy: Stress test: point_forecast (total_profit=0, max_drawdown=0, total_degradation_cost=0)
- Skipped non-24-hour days: 13

## Points to State Explicitly
- `oracle` is an upper bound, not a deployable strategy.
- If the conservative quantile strategy stays inactive, that needs to be explained as a risk-preference outcome rather than presented as a generic strength.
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
