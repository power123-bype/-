# Thesis Gap Diagnosis

## Scenario Snapshot
- base_case / validation: strategy=quantile_conservative, profit=1416.097, degradation=1468.5, throughput=196.8, traded_days=145, missed_low_price_hours=122
- base_case / test: strategy=quantile_conservative, profit=1377.829, degradation=1832.25, throughput=244.45, traded_days=155, missed_low_price_hours=36
- base_case / stress_test: strategy=quantile_conservative, profit=1173.1785, degradation=1431, throughput=191.35, traded_days=139, missed_low_price_hours=416
- upper_bound / validation: strategy=quantile_conservative, profit=4374.8115, degradation=0, throughput=676.4, traded_days=179, missed_low_price_hours=106
- upper_bound / test: strategy=quantile_conservative, profit=4551.7215, degradation=0, throughput=664.45, traded_days=182, missed_low_price_hours=32
- upper_bound / stress_test: strategy=quantile_conservative, profit=3990.769, degradation=0, throughput=644.3, traded_days=177, missed_low_price_hours=320

## Base Case vs Upper Bound Gap
- validation: profit_gap=2958.7145, base_capture=0.3236932608, degradation_gap=1468.5, throughput_gap=479.6, traded_day_gap=34, missed_low_price_gap=16, primary_gap_driver=insufficient_trading_frequency
- test: profit_gap=3173.8925, base_capture=0.3027050315, degradation_gap=1832.25, throughput_gap=420, traded_day_gap=27, missed_low_price_gap=4, primary_gap_driver=insufficient_trading_frequency
- stress_test: profit_gap=2817.5905, base_capture=0.2939730413, degradation_gap=1431, throughput_gap=452.95, traded_day_gap=38, missed_low_price_gap=96, primary_gap_driver=insufficient_trading_frequency

## Recommendation
- Focus: increase qualified trading frequency under the base-case cost, starting from entry qualification and cycle admissibility.
- Reason: At least one out-of-sample split leaves significant profit on the table through lower throughput and fewer traded days.
- Use this note to decide the next strategy change under the fixed `discharge_only + 15 EUR/MWh` thesis base case.
