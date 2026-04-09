# Thesis Outline Notes

## Study Framing
- Title: Day-Ahead Electricity Price Forecasting and Risk-Constrained Battery Arbitrage
- Market: Danish west price zone (DK_1), not Danish east.
- Core workflow: forecast next-day hourly day-ahead prices, pass the predicted price path into the battery scheduler, and evaluate realized profit, volatility, and drawdown under real prices.

## Data and Experimental Design
- Final dataset construction: OPSD baseline plus ENTSO-E enhanced data, merged into `dk1_master_dataset.csv`.
- Source-selection rule: prefer ENTSO-E and fill remaining gaps with OPSD.
- Thesis-chain columns: DK_1_price_day_ahead, DK_1_load_forecast_entsoe_transparency, DK_1_solar_generation_forecast_entsoe, DK_1_wind_generation_forecast_entsoe.
- ENTSO-E fields added beyond OPSD: DK_1_solar_generation_forecast_entsoe, DK_1_wind_onshore_generation_forecast_entsoe, DK_1_wind_offshore_generation_forecast_entsoe, DK_1_wind_generation_forecast_entsoe.
- Forecast-safe raw inputs: DK_1_load_forecast_entsoe_transparency, DK_1_solar_generation_forecast_entsoe, DK_1_wind_generation_forecast_entsoe.
- Battery specification: 1.0 MWh / 0.5 MW with degradation cost 25.0 EUR/MWh.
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
- Best validation model: Validation: lightgbm_point (backend=lightgbm_regression, MAE=5.31500637, RMSE=7.601118525)
- Best normal-test model: Normal test: lightgbm_quantile (backend=lightgbm_quantile, MAE=4.453065857, RMSE=6.476334813)
- Best stress-test model: Stress test: linear_baseline (backend=ordinary_least_squares, MAE=5.525191965, RMSE=7.147723489)
- Best normal-test upper-bound strategy: Normal test: oracle (total_profit=51.3315, max_drawdown=0, total_degradation_cost=168.75)
- Best normal-test deployable strategy: Normal test: quantile_conservative (total_profit=0, max_drawdown=0, total_degradation_cost=0)
- Best stress-test upper-bound strategy: Stress test: oracle (total_profit=18.84, max_drawdown=0, total_degradation_cost=137.5)
- Best stress-test deployable strategy: Stress test: point_forecast (total_profit=0, max_drawdown=0, total_degradation_cost=0)
- Skipped non-24-hour days: 13
- Master dataset supports the thesis chain: yes
