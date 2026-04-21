# Thesis Outline Notes

## Study Framing
- Title: Day-Ahead Electricity Price Forecasting and Risk-Constrained Battery Arbitrage
- Market: Danish west price zone (DK_1), not Danish east.
- Core workflow: forecast next-day hourly day-ahead prices, pass the predicted price path into a receding-horizon battery scheduler, and evaluate realized profit, volatility, and drawdown under real prices.

## Data and Experimental Design
- Final dataset construction: OPSD baseline plus ENTSO-E enhanced data, merged into `dk1_master_dataset.csv`.
- Source-selection rule: prefer ENTSO-E and fill remaining gaps with OPSD.
- Thesis-chain columns: DK_1_price_day_ahead, DK_1_load_forecast_entsoe_transparency, DK_1_solar_generation_forecast_entsoe, DK_1_wind_generation_forecast_entsoe.
- ENTSO-E fields added beyond OPSD: DK_1_solar_generation_forecast_entsoe, DK_1_wind_onshore_generation_forecast_entsoe, DK_1_wind_offshore_generation_forecast_entsoe, DK_1_wind_generation_forecast_entsoe.
- Forecast-safe raw inputs: DK_1_load_forecast_entsoe_transparency, DK_1_solar_generation_forecast_entsoe, DK_1_wind_generation_forecast_entsoe.
- Battery specification: 1.0 MWh / 0.5 MW with degradation mode `discharge_only`, source `manual`, configured cost 15.0 EUR/MWh, resolved cost 15 EUR/MWh.
- Split design:
- Train: 2015-01-01 to 2018-12-31
- Validation: 2019-01-01 to 2019-06-30
- Normal test: 2019-07-01 to 2019-12-31
- Stress test: 2020-01-01 to 2020-06-30

## Chapter Order
1. Background and research question
2. Data sources, field selection, and source-merging logic
3. Day-ahead price forecasting models and error metrics
4. Risk-constrained battery arbitrage backtest design
5. Normal-test and stress-test results
6. Limitations and extensions

## Current Snapshot
- Best validation model: Validation: lightgbm_point (backend=lightgbm_regression, MAE=2.451004635, RMSE=4.019193233)
- Best normal-test model: Normal test: lightgbm_quantile (backend=lightgbm_quantile, MAE=2.041404494, RMSE=3.329058949)
- Best stress-test model: Stress test: linear_baseline (backend=ordinary_least_squares, MAE=2.485278727, RMSE=3.859091527)
- Best normal-test upper-bound strategy: Normal test: oracle (total_profit=1792.76, max_drawdown=29.6505, total_degradation_cost=2100.75)
- Best normal-test deployable strategy: Normal test: quantile_conservative (total_profit=1377.829, max_drawdown=37.2865, total_degradation_cost=1832.25)
- Best stress-test upper-bound strategy: Stress test: oracle (total_profit=1653.03, max_drawdown=24.573, total_degradation_cost=1870.5)
- Best stress-test deployable strategy: Stress test: quantile_conservative (total_profit=1173.1785, max_drawdown=18.646, total_degradation_cost=1431)
- Validation-selected deployable strategy: opportunity_gated_band_dispatch (charge_opportunity_score_gate=0.4)
- Skipped non-24-hour days: 14
- Regime summary rows generated: 36
- Low-price utilization rows generated: 14
- Trade-concentration rows generated: 8
- Regime-parameter rows generated: 3
- Supporting tables: `forecast_metric_profit_ranking_summary.csv`, `strategy_regime_summary.csv`, `low_price_utilization_summary.csv`, `profit_delta_by_regime.csv`, `trade_concentration_summary.csv`, `deployable_regime_parameter_summary.csv`
- Master dataset supports the thesis chain: yes
