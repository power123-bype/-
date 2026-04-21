# Stress Test 脆弱性诊断

## 核心结论
- 当前 validation-selected deployable 仍是 `opportunity_gated_band_dispatch`，正式参数为 `spread_threshold=3, charge_gate=0.4, sell_gate=0.6, price_band_margin=0, dispatch_power_scale=1, max_inventory_days=0`。
- 当前 edge 判断：当前正向 delta 没有表现出很强的少数日集中。
- stress_test 主要失效区间：失效主要落在 `negative_price_heavy`：相对 spread_threshold 的 total_profit_delta=-15.435；`uncertain_stress` 仅贡献 31.3395。
- regime-specific 参数判断：变化幅度偏小，更像“形式上启用但行为差异有限”：uncertain_stress 仅变动 0 项, negative_price_heavy 仅变动 0 项。
- 主导原因判断：更像 degradation 吞噬薄利润，但仍需警惕 exit 时机不足导致 gross spread 偏薄。

## 一致性核对
- test: selected strategy=opportunity_gated_band_dispatch，profit / traded_days / fallback_days 存在不一致。
- stress_test: selected strategy=opportunity_gated_band_dispatch，profit / traded_days / fallback_days 一致。
- profit_delta_by_regime.csv 与 stress_test 日级 delta 可回收一致。
- trade_concentration_summary.csv 的 top-k share 可由正向 delta 日复算。
- deployable_regime_parameter_summary.csv 与 selected 日级 active 参数 一致。

## 官方证据表摘要
### Profit Delta By Regime
| split | benchmark_strategy_id | regime_bucket | day_count | nonzero_day_count | total_profit_delta | positive_days | negative_days |
| --- | --- | --- | --- | --- | --- | --- | --- |
| stress_test | point_forecast | negative_price_heavy | 92 | 48 | -11.0935 | 25 | 23 |
| stress_test | point_forecast | uncertain_stress | 85 | 56 | 49.994 | 34 | 22 |
| stress_test | spread_threshold | negative_price_heavy | 92 | 30 | -15.435 | 11 | 19 |
| stress_test | spread_threshold | uncertain_stress | 85 | 17 | 31.3395 | 13 | 4 |
| test | point_forecast | negative_price_heavy | 152 | 79 | -3.212 | 36 | 43 |
| test | point_forecast | uncertain_stress | 30 | 10 | 2.2405 | 6 | 4 |
| test | spread_threshold | negative_price_heavy | 152 | 14 | -3.751 | 7 | 7 |
| test | spread_threshold | uncertain_stress | 30 | 2 | 0.109 | 1 | 1 |

### Trade Concentration
| split | benchmark_strategy_id | nonzero_day_count | top_1_day_profit_share | top_3_day_profit_share | top_5_day_profit_share | positive_profit_day_count | negative_profit_day_count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| stress_test | point_forecast | 104 | 0.101374632 | 0.2508013243 | 0.3741747045 | 59 | 45 |
| stress_test | spread_threshold | 47 | 0.2412818361 | 0.5345207192 | 0.7134619824 | 24 | 23 |
| test | point_forecast | 89 | 0.1020134347 | 0.267816781 | 0.3842698214 | 42 | 47 |
| test | spread_threshold | 16 | 0.3070321152 | 0.7971223373 | 0.9212917725 | 8 | 8 |

### Deployable Regime Parameters
| regime_bucket | regime_parameter_source | charge_opportunity_score_gate | sell_opportunity_score_gate | price_band_margin_eur_per_mwh | dispatch_power_scale | max_inventory_days | validation_day_count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| global | global | 0.4 | 0.6 | 0 | 1 | 0 |  |
| uncertain_stress | regime_specific | 0.4 | 0.6 | 0 | 1 | 0 | 58 |
| negative_price_heavy | regime_specific | 0.4 | 0.6 | 0 | 1 | 0 | 122 |

## Selected Deployable 的 split / regime 行为
| split | regime_bucket | day_count | traded_day_count | positive_profit_day_count | negative_profit_day_count | fallback_day_count | regime_specific_day_count | total_profit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stress_test | negative_price_heavy | 92 | 62 | 43 | 19 | 92 | 92 | 565.1955 |
| stress_test | uncertain_stress | 85 | 74 | 50 | 24 | 85 | 85 | 606.1365 |
| test | negative_price_heavy | 151 | 120 | 90 | 30 | 151 | 151 | 1037.9525 |
| test | uncertain_stress | 30 | 28 | 22 | 6 | 30 | 30 | 314.069 |

## Stress Test 非零 delta 日
### 相对 spread_threshold
| date | regime_bucket | selected_profit | benchmark_profit | delta | selected_traded_hours | benchmark_traded_hours | selected_fallback_triggered |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2020-01-05 | negative_price_heavy | 8.145 | 0 | 8.145 | 1 | 0 | 1 |
| 2020-01-06 | negative_price_heavy | -13.122 | -1.458 | -11.664 | 1 | 1 | 1 |
| 2020-01-07 | negative_price_heavy | 28.818 | 30.1695 | -1.3515 | 2 | 3 | 1 |
| 2020-01-09 | negative_price_heavy | 18.279 | 16.9015 | 1.3775 | 4 | 5 | 1 |
| 2020-01-10 | negative_price_heavy | 14.58 | 15.8615 | -1.2815 | 1 | 2 | 1 |
| 2020-01-17 | negative_price_heavy | 21.4245 | 0 | 21.4245 | 2 | 0 | 1 |
| 2020-01-19 | negative_price_heavy | 0 | 14.402 | -14.402 | 0 | 2 | 1 |
| 2020-01-21 | negative_price_heavy | -8.0685 | -8.965 | 0.8965 | 1 | 1 | 1 |
| 2020-01-22 | negative_price_heavy | 11.061 | 9.8565 | 1.2045 | 3 | 2 | 1 |
| 2020-01-24 | negative_price_heavy | -15.147 | -7.5195 | -7.6275 | 2 | 1 | 1 |
| 2020-01-25 | negative_price_heavy | 16.443 | 17.0145 | -0.5715 | 3 | 2 | 1 |
| 2020-01-27 | negative_price_heavy | 0 | -7.744 | 7.744 | 0 | 1 | 1 |
| 2020-01-28 | negative_price_heavy | 0 | 10.809 | -10.809 | 0 | 1 | 1 |
| 2020-01-31 | negative_price_heavy | 2.378 | 4.3695 | -1.9915 | 3 | 4 | 1 |
| 2020-02-07 | negative_price_heavy | 34.882 | 28.324 | 6.558 | 2 | 4 | 1 |
| 2020-02-08 | uncertain_stress | 0 | 0.207 | -0.207 | 0 | 1 | 1 |
| 2020-02-12 | negative_price_heavy | -1.443 | -1.4395 | -0.0035 | 3 | 3 | 1 |
| 2020-02-14 | negative_price_heavy | 6.562 | 6.9295 | -0.3675 | 5 | 6 | 1 |
| 2020-02-17 | negative_price_heavy | -1.3725 | 0.14 | -1.5125 | 2 | 1 | 1 |
| 2020-02-18 | negative_price_heavy | -4.4685 | -0.6075 | -3.861 | 3 | 2 | 1 |
| 2020-02-20 | uncertain_stress | 10.6065 | 10.39 | 0.2165 | 5 | 6 | 1 |
| 2020-03-14 | uncertain_stress | 15.973 | 15.6825 | 0.2905 | 2 | 3 | 1 |
| 2020-03-15 | uncertain_stress | -0.0475 | -0.048 | 0.0005 | 3 | 3 | 1 |
| 2020-03-25 | uncertain_stress | 0.7055 | -0.2885 | 0.994 | 2 | 1 | 1 |
| 2020-03-26 | uncertain_stress | 8.4915 | 0 | 8.4915 | 1 | 0 | 1 |
| 2020-03-27 | uncertain_stress | 5.3775 | 11.037 | -5.6595 | 1 | 3 | 1 |
| 2020-03-28 | uncertain_stress | -2.2195 | -4.141 | 1.9215 | 2 | 2 | 1 |
| 2020-03-31 | uncertain_stress | 21.106 | 3.5595 | 17.5465 | 3 | 4 | 1 |
| 2020-04-01 | uncertain_stress | -0.3865 | -0.54 | 0.1535 | 2 | 2 | 1 |
| 2020-04-03 | negative_price_heavy | -3.3785 | -3.2125 | -0.166 | 3 | 3 | 1 |
| 2020-04-12 | uncertain_stress | 0.37 | 0.3615 | 0.0085 | 1 | 2 | 1 |
| 2020-04-13 | uncertain_stress | 40.1395 | 39.3885 | 0.751 | 4 | 3 | 1 |
| 2020-04-14 | uncertain_stress | 16.053 | 13.932 | 2.121 | 2 | 4 | 1 |
| 2020-04-16 | uncertain_stress | -2.2105 | -0.7955 | -1.415 | 5 | 4 | 1 |
| 2020-05-08 | uncertain_stress | 4.5125 | -1.6885 | 6.201 | 6 | 5 | 1 |
| 2020-05-09 | negative_price_heavy | 9.495 | 15.602 | -6.107 | 1 | 3 | 1 |
| 2020-05-11 | negative_price_heavy | 2.9315 | 2.938 | -0.0065 | 3 | 3 | 1 |
| 2020-05-18 | negative_price_heavy | 0.7455 | 0 | 0.7455 | 1 | 0 | 1 |
| 2020-05-19 | negative_price_heavy | -0.808 | 0 | -0.808 | 1 | 0 | 1 |
| 2020-05-21 | negative_price_heavy | 0.398 | 0.279 | 0.119 | 3 | 2 | 1 |
| 2020-05-24 | negative_price_heavy | 10.027 | 9.6855 | 0.3415 | 4 | 3 | 1 |
| 2020-05-29 | uncertain_stress | 16.84 | 17.154 | -0.314 | 2 | 2 | 1 |
| 2020-05-31 | uncertain_stress | 4.2 | 3.961 | 0.239 | 2 | 3 | 1 |
| 2020-06-01 | negative_price_heavy | -0.152 | 0 | -0.152 | 1 | 0 | 1 |
| 2020-06-15 | negative_price_heavy | 1.3035 | 0 | 1.3035 | 1 | 0 | 1 |
| 2020-06-16 | negative_price_heavy | -1.2395 | 0 | -1.2395 | 1 | 0 | 1 |
| 2020-06-30 | negative_price_heavy | 9.696 | 11.0685 | -1.3725 | 7 | 8 | 1 |

### 相对 point_forecast
| date | regime_bucket | selected_profit | benchmark_profit | delta | selected_traded_hours | benchmark_traded_hours | selected_fallback_triggered |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2020-01-05 | negative_price_heavy | 8.145 | 7.24 | 0.905 | 1 | 1 | 1 |
| 2020-01-07 | negative_price_heavy | 28.818 | 30.1695 | -1.3515 | 2 | 3 | 1 |
| 2020-01-09 | negative_price_heavy | 18.279 | 16.9015 | 1.3775 | 4 | 5 | 1 |
| 2020-01-10 | negative_price_heavy | 14.58 | 15.9125 | -1.3325 | 1 | 4 | 1 |
| 2020-01-14 | negative_price_heavy | 4.7475 | 6.0895 | -1.342 | 2 | 6 | 1 |
| 2020-01-16 | negative_price_heavy | -9.711 | -10.777 | 1.066 | 1 | 2 | 1 |
| 2020-01-17 | negative_price_heavy | 21.4245 | 12.1905 | 9.234 | 2 | 1 | 1 |
| 2020-01-19 | negative_price_heavy | 0 | 14.5935 | -14.5935 | 0 | 3 | 1 |
| 2020-01-20 | negative_price_heavy | 0 | 0.3895 | -0.3895 | 0 | 1 | 1 |
| 2020-01-25 | negative_price_heavy | 16.443 | 16.049 | 0.394 | 3 | 3 | 1 |
| 2020-01-27 | negative_price_heavy | 0 | -17.505 | 17.505 | 0 | 2 | 1 |
| 2020-01-28 | negative_price_heavy | 0 | 14.341 | -14.341 | 0 | 4 | 1 |
| 2020-01-30 | negative_price_heavy | 0 | 2.864 | -2.864 | 0 | 1 | 1 |
| 2020-01-31 | negative_price_heavy | 2.378 | 4.614 | -2.236 | 3 | 6 | 1 |
| 2020-02-01 | negative_price_heavy | 0 | 1.397 | -1.397 | 0 | 3 | 1 |
| 2020-02-02 | negative_price_heavy | 32.485 | 33.0875 | -0.6025 | 5 | 6 | 1 |
| 2020-02-03 | negative_price_heavy | 4.9275 | 4.2085 | 0.719 | 6 | 7 | 1 |
| 2020-02-04 | negative_price_heavy | 16.812 | 18.058 | -1.246 | 4 | 5 | 1 |
| 2020-02-05 | negative_price_heavy | 0.249 | -0.4325 | 0.6815 | 5 | 7 | 1 |
| 2020-02-07 | negative_price_heavy | 34.882 | 28.324 | 6.558 | 2 | 4 | 1 |
| 2020-02-08 | uncertain_stress | 0 | 0.207 | -0.207 | 0 | 1 | 1 |
| 2020-02-09 | negative_price_heavy | 0 | -0.009 | 0.009 | 0 | 1 | 1 |
| 2020-02-10 | negative_price_heavy | 0 | 1.3885 | -1.3885 | 0 | 3 | 1 |
| 2020-02-12 | negative_price_heavy | -1.443 | -0.156 | -1.287 | 3 | 1 | 1 |
| 2020-02-18 | negative_price_heavy | -4.4685 | 0.792 | -5.2605 | 3 | 5 | 1 |
| 2020-02-20 | uncertain_stress | 10.6065 | 10.39 | 0.2165 | 5 | 6 | 1 |
| 2020-02-25 | uncertain_stress | -0.1025 | 0.938 | -1.0405 | 4 | 6 | 1 |
| 2020-02-26 | uncertain_stress | -5.949 | 2.304 | -8.253 | 1 | 4 | 1 |
| 2020-02-27 | uncertain_stress | 36.944 | 19.8865 | 17.0575 | 3 | 5 | 1 |
| 2020-02-28 | uncertain_stress | 0 | 2.3585 | -2.3585 | 0 | 6 | 1 |
| 2020-03-06 | uncertain_stress | -12.7875 | -12.512 | -0.2755 | 5 | 7 | 1 |
| 2020-03-07 | uncertain_stress | 21.87 | 22.9095 | -1.0395 | 2 | 3 | 1 |
| 2020-03-09 | uncertain_stress | 35.347 | 35.111 | 0.236 | 3 | 4 | 1 |
| 2020-03-10 | uncertain_stress | -2.79 | -3.085 | 0.295 | 2 | 3 | 1 |
| 2020-03-11 | uncertain_stress | -0.171 | -0.1965 | 0.0255 | 2 | 3 | 1 |
| 2020-03-12 | uncertain_stress | -1.424 | -0.348 | -1.076 | 6 | 8 | 1 |
| 2020-03-13 | uncertain_stress | -2.699 | -10.8775 | 8.1785 | 6 | 9 | 1 |
| 2020-03-14 | uncertain_stress | 15.973 | 15.8985 | 0.0745 | 2 | 5 | 1 |
| 2020-03-15 | uncertain_stress | -0.0475 | -6.1005 | 6.053 | 3 | 5 | 1 |
| 2020-03-19 | uncertain_stress | 20.006 | 20.4165 | -0.4105 | 12 | 13 | 1 |
| 2020-03-20 | uncertain_stress | 9.4535 | 8.5235 | 0.93 | 9 | 10 | 1 |
| 2020-03-21 | uncertain_stress | 2.304 | 1.989 | 0.315 | 1 | 3 | 1 |
| 2020-03-22 | uncertain_stress | 4.8225 | 5.045 | -0.2225 | 3 | 4 | 1 |
| 2020-03-23 | uncertain_stress | 6.809 | 4.41 | 2.399 | 8 | 11 | 1 |
| 2020-03-24 | uncertain_stress | -1.3275 | 3.1815 | -4.509 | 3 | 5 | 1 |
| 2020-03-25 | uncertain_stress | 0.7055 | 8.6575 | -7.952 | 2 | 2 | 1 |
| 2020-03-26 | uncertain_stress | 8.4915 | 1.9045 | 6.587 | 1 | 3 | 1 |
| 2020-03-28 | uncertain_stress | -2.2195 | -4.141 | 1.9215 | 2 | 2 | 1 |
| 2020-03-31 | uncertain_stress | 21.106 | 3.1575 | 17.9485 | 3 | 6 | 1 |
| 2020-04-04 | negative_price_heavy | 17.8095 | 16.0025 | 1.807 | 2 | 6 | 1 |
| 2020-04-05 | uncertain_stress | 7.2305 | 7.1595 | 0.071 | 6 | 6 | 1 |
| 2020-04-06 | uncertain_stress | 17.994 | 17.308 | 0.686 | 6 | 8 | 1 |
| 2020-04-07 | uncertain_stress | -0.297 | 10.998 | -11.295 | 7 | 8 | 1 |
| 2020-04-08 | uncertain_stress | 18.6355 | 8.0025 | 10.633 | 3 | 6 | 1 |
| 2020-04-10 | uncertain_stress | 14.2295 | 14.351 | -0.1215 | 6 | 8 | 1 |
| 2020-04-11 | uncertain_stress | -0.7145 | -3.004 | 2.2895 | 4 | 5 | 1 |
| 2020-04-12 | uncertain_stress | 0.37 | -3.8175 | 4.1875 | 1 | 5 | 1 |
| 2020-04-13 | uncertain_stress | 40.1395 | 39.3885 | 0.751 | 4 | 3 | 1 |
| 2020-04-14 | uncertain_stress | 16.053 | 14.0865 | 1.9665 | 2 | 3 | 1 |
| 2020-04-16 | uncertain_stress | -2.2105 | -0.925 | -1.2855 | 5 | 5 | 1 |
| 2020-04-17 | uncertain_stress | 22.8505 | 21.614 | 1.2365 | 5 | 9 | 1 |
| 2020-04-18 | uncertain_stress | 0 | 0.603 | -0.603 | 0 | 2 | 1 |
| 2020-04-21 | uncertain_stress | -3.6675 | -3.7945 | 0.127 | 5 | 6 | 1 |
| 2020-04-22 | uncertain_stress | -0.7185 | -0.9245 | 0.206 | 7 | 7 | 1 |
| 2020-04-23 | uncertain_stress | 31.4795 | 31.944 | -0.4645 | 8 | 9 | 1 |
| 2020-04-25 | uncertain_stress | 13.8295 | 10.809 | 3.0205 | 3 | 6 | 1 |
| 2020-04-26 | uncertain_stress | -8.7075 | -8.9855 | 0.278 | 2 | 3 | 1 |
| 2020-04-28 | uncertain_stress | 0.647 | -1.457 | 2.104 | 1 | 2 | 1 |
| 2020-04-29 | uncertain_stress | 0 | -2.106 | 2.106 | 0 | 2 | 1 |
| 2020-05-02 | uncertain_stress | 6.0545 | 6.2615 | -0.207 | 4 | 6 | 1 |
| 2020-05-04 | uncertain_stress | 11.8305 | 1.8715 | 9.959 | 4 | 7 | 1 |
| 2020-05-05 | uncertain_stress | 0.553 | 5.6075 | -5.0545 | 1 | 2 | 1 |
| 2020-05-06 | uncertain_stress | -3.0375 | -4.0995 | 1.062 | 1 | 3 | 1 |
| 2020-05-09 | negative_price_heavy | 9.495 | 9.2095 | 0.2855 | 1 | 2 | 1 |
| 2020-05-11 | negative_price_heavy | 2.9315 | 3.505 | -0.5735 | 3 | 5 | 1 |
| 2020-05-12 | negative_price_heavy | 5.4855 | 4.615 | 0.8705 | 4 | 7 | 1 |
| 2020-05-15 | negative_price_heavy | 0 | -1.3005 | 1.3005 | 0 | 2 | 1 |
| 2020-05-17 | negative_price_heavy | 10.324 | 8.2695 | 2.0545 | 3 | 4 | 1 |
| 2020-05-18 | negative_price_heavy | 0.7455 | -7.22 | 7.9655 | 1 | 6 | 1 |
| 2020-05-19 | negative_price_heavy | -0.808 | 9.927 | -10.735 | 1 | 1 | 1 |
| 2020-05-20 | negative_price_heavy | 29.674 | 23.887 | 5.787 | 3 | 6 | 1 |
| 2020-05-21 | negative_price_heavy | 0.398 | 5.123 | -4.725 | 3 | 4 | 1 |
| 2020-05-24 | negative_price_heavy | 10.027 | 9.6855 | 0.3415 | 4 | 3 | 1 |
| 2020-05-26 | uncertain_stress | 34.7985 | 33.753 | 1.0455 | 8 | 8 | 1 |
| 2020-05-27 | uncertain_stress | 0 | -12.2145 | 12.2145 | 0 | 4 | 1 |
| 2020-05-28 | uncertain_stress | -14.01 | -0.783 | -13.227 | 2 | 1 | 1 |
| 2020-05-29 | uncertain_stress | 16.84 | 17.95 | -1.11 | 2 | 2 | 1 |
| 2020-06-01 | negative_price_heavy | -0.152 | -2.984 | 2.832 | 1 | 2 | 1 |
| 2020-06-04 | uncertain_stress | -0.855 | 3.0195 | -3.8745 | 2 | 4 | 1 |
| 2020-06-08 | uncertain_stress | 11.3625 | 23.58 | -12.2175 | 1 | 2 | 1 |
| 2020-06-09 | uncertain_stress | 16.2115 | 5.6455 | 10.566 | 4 | 5 | 1 |
| 2020-06-10 | uncertain_stress | 4.0585 | 4.0075 | 0.051 | 4 | 6 | 1 |
| 2020-06-15 | negative_price_heavy | 1.3035 | 11.7315 | -10.428 | 1 | 1 | 1 |
| 2020-06-16 | negative_price_heavy | -1.2395 | 14.625 | -15.8645 | 1 | 3 | 1 |
| 2020-06-17 | negative_price_heavy | 37.797 | 13.7445 | 24.0525 | 3 | 5 | 1 |
| 2020-06-19 | negative_price_heavy | 0.27 | -0.6035 | 0.8735 | 2 | 4 | 1 |
| 2020-06-20 | negative_price_heavy | 0 | 1.917 | -1.917 | 0 | 2 | 1 |
| 2020-06-22 | negative_price_heavy | 0 | -0.4095 | 0.4095 | 0 | 2 | 1 |
| 2020-06-23 | negative_price_heavy | 11.8305 | 26.973 | -15.1425 | 1 | 2 | 1 |
| 2020-06-24 | negative_price_heavy | 27.2165 | 15.1295 | 12.087 | 4 | 5 | 1 |
| 2020-06-26 | negative_price_heavy | 0 | -0.8565 | 0.8565 | 0 | 5 | 1 |
| 2020-06-28 | negative_price_heavy | -0.417 | 11.04 | -11.457 | 3 | 5 | 1 |
| 2020-06-29 | negative_price_heavy | 21.167 | 10.6735 | 10.4935 | 3 | 7 | 1 |
| 2020-06-30 | negative_price_heavy | 9.696 | 10.781 | -1.085 | 7 | 9 | 1 |

## 跨日库存 Episode
| open_day | open_regime | close_day | close_regime | elapsed_days | episode_net_profit | episode_gross_profit_before_degradation | episode_total_degradation_cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2020-01-04 | negative_price_heavy | 2020-01-05 | negative_price_heavy | 1 | 7.133 | 14.633 | 7.5 |
| 2020-01-06 | negative_price_heavy | 2020-01-07 | negative_price_heavy | 1 | 15.696 | 29.196 | 13.5 |
| 2020-01-08 | negative_price_heavy | 2020-01-09 | negative_price_heavy | 1 | 18.0965 | 32.3465 | 14.25 |
| 2020-01-12 | negative_price_heavy | 2020-01-13 | negative_price_heavy | 1 | 11.5375 | 25.7875 | 14.25 |
| 2020-01-15 | negative_price_heavy | 2020-01-17 | negative_price_heavy | 2 | 25.589 | 46.589 | 21 |
| 2020-01-16 | negative_price_heavy | 2020-01-22 | negative_price_heavy | 6 | 1.35 | 14.85 | 13.5 |
| 2020-01-21 | negative_price_heavy | 2020-01-25 | negative_price_heavy | 4 | 8.3745 | 22.6245 | 14.25 |
| 2020-01-24 | negative_price_heavy | 2020-02-04 | negative_price_heavy | 11 | 1.665 | 15.165 | 13.5 |
| 2020-02-02 | negative_price_heavy | 2020-02-07 | negative_price_heavy | 5 | 67.367 | 95.117 | 27.75 |
| 2020-02-03 | negative_price_heavy | 2020-02-13 | negative_price_heavy | 10 | 34.125 | 62.625 | 28.5 |
| 2020-02-05 | negative_price_heavy | 2020-02-14 | negative_price_heavy | 9 | 6.811 | 34.561 | 27.75 |
| 2020-02-06 | negative_price_heavy | 2020-02-19 | negative_price_heavy | 13 | 14.02 | 28.27 | 14.25 |
| 2020-02-12 | negative_price_heavy | 2020-02-20 | uncertain_stress | 8 | 9.1635 | 23.4135 | 14.25 |
| 2020-02-16 | negative_price_heavy | 2020-02-24 | negative_price_heavy | 8 | 28.6275 | 42.8775 | 14.25 |
| 2020-02-18 | negative_price_heavy | 2020-02-27 | uncertain_stress | 9 | 32.4755 | 53.4755 | 21 |
| 2020-02-23 | negative_price_heavy | 2020-03-04 | uncertain_stress | 10 | 48.778 | 69.028 | 20.25 |
| 2020-02-25 | uncertain_stress | 2020-03-07 | uncertain_stress | 11 | 21.7675 | 42.0175 | 20.25 |
| 2020-02-26 | uncertain_stress | 2020-03-09 | uncertain_stress | 12 | 29.398 | 43.648 | 14.25 |
| 2020-02-29 | uncertain_stress | 2020-03-14 | uncertain_stress | 14 | 7.9945 | 22.2445 | 14.25 |
| 2020-03-06 | uncertain_stress | 2020-03-16 | uncertain_stress | 10 | 22.356 | 43.356 | 21 |
| 2020-03-08 | uncertain_stress | 2020-03-20 | uncertain_stress | 12 | 0.5695 | 28.3195 | 27.75 |
| 2020-03-12 | uncertain_stress | 2020-03-21 | uncertain_stress | 9 | 0.88 | 21.13 | 20.25 |
| 2020-03-13 | uncertain_stress | 2020-03-26 | uncertain_stress | 13 | 5.7925 | 26.0425 | 20.25 |
| 2020-03-15 | uncertain_stress | 2020-03-27 | uncertain_stress | 12 | 5.33 | 12.08 | 6.75 |
| 2020-03-19 | uncertain_stress | 2020-03-31 | uncertain_stress | 12 | 41.112 | 82.362 | 41.25 |
| 2020-03-22 | uncertain_stress | 2020-04-01 | uncertain_stress | 10 | 4.436 | 18.686 | 14.25 |
| 2020-03-24 | uncertain_stress | 2020-04-04 | negative_price_heavy | 11 | 16.482 | 37.482 | 21 |
| 2020-03-28 | uncertain_stress | 2020-04-06 | uncertain_stress | 9 | 15.7745 | 36.0245 | 20.25 |
| 2020-04-03 | negative_price_heavy | 2020-04-08 | uncertain_stress | 5 | 15.257 | 28.757 | 13.5 |
| 2020-04-05 | uncertain_stress | 2020-04-10 | uncertain_stress | 5 | 21.46 | 55.96 | 34.5 |
| 2020-04-07 | uncertain_stress | 2020-04-12 | uncertain_stress | 5 | 0.073 | 27.823 | 27.75 |
| 2020-04-09 | uncertain_stress | 2020-04-14 | uncertain_stress | 5 | 25.854 | 60.354 | 34.5 |
| 2020-04-11 | uncertain_stress | 2020-04-17 | uncertain_stress | 6 | 22.136 | 49.886 | 27.75 |
| 2020-04-13 | uncertain_stress | 2020-04-20 | uncertain_stress | 7 | 48.0025 | 69.0025 | 21 |
| 2020-04-16 | uncertain_stress | 2020-04-23 | uncertain_stress | 7 | 29.269 | 63.769 | 34.5 |
| 2020-04-19 | uncertain_stress | 2020-04-25 | uncertain_stress | 6 | 16.6655 | 30.1655 | 13.5 |
| 2020-04-21 | uncertain_stress | 2020-04-27 | uncertain_stress | 6 | 20.6865 | 47.6865 | 27 |
| 2020-04-22 | uncertain_stress | 2020-04-28 | uncertain_stress | 6 | -0.0715 | 14.9285 | 15 |
| 2020-04-24 | uncertain_stress | 2020-05-05 | uncertain_stress | 11 | -9.0775 | 5.1725 | 14.25 |
| 2020-04-26 | uncertain_stress | 2020-05-09 | negative_price_heavy | 13 | 0.7875 | 8.2875 | 7.5 |
| 2020-05-03 | uncertain_stress | 2020-05-13 | negative_price_heavy | 10 | 12.098 | 39.848 | 27.75 |
| 2020-05-06 | uncertain_stress | 2020-05-18 | negative_price_heavy | 12 | -2.292 | -1.542 | 0.75 |
| 2020-05-07 | uncertain_stress | 2020-05-20 | negative_price_heavy | 13 | 31.053 | 52.053 | 21 |
| 2020-05-11 | negative_price_heavy | 2020-05-21 | negative_price_heavy | 10 | 3.3295 | 16.8295 | 13.5 |
| 2020-05-17 | negative_price_heavy | 2020-05-26 | uncertain_stress | 9 | 45.1225 | 72.8725 | 27.75 |
| 2020-05-19 | negative_price_heavy | 2020-05-29 | uncertain_stress | 10 | 16.032 | 29.532 | 13.5 |
| 2020-05-24 | negative_price_heavy | 2020-06-02 | negative_price_heavy | 9 | 64.4705 | 92.9705 | 28.5 |
| 2020-05-28 | uncertain_stress | 2020-06-05 | uncertain_stress | 8 | -0.218 | 14.032 | 14.25 |
| 2020-05-31 | uncertain_stress | 2020-06-08 | uncertain_stress | 8 | 15.5625 | 22.3125 | 6.75 |
| 2020-06-01 | negative_price_heavy | 2020-06-09 | uncertain_stress | 8 | 16.0595 | 30.3095 | 14.25 |
| 2020-06-06 | uncertain_stress | 2020-06-15 | negative_price_heavy | 9 | 3.886 | 4.636 | 0.75 |
| 2020-06-14 | negative_price_heavy | 2020-06-17 | negative_price_heavy | 3 | 36.138 | 50.388 | 14.25 |
| 2020-06-16 | negative_price_heavy | 2020-06-23 | negative_price_heavy | 7 | 10.591 | 17.341 | 6.75 |
| 2020-06-21 | negative_price_heavy | 2020-06-24 | negative_price_heavy | 3 | 19.13 | 33.38 | 14.25 |
| 2020-06-28 | negative_price_heavy | 2020-06-29 | negative_price_heavy | 1 | 20.75 | 35 | 14.25 |

## 关键亏损日复盘
- 2020-01-19 (negative_price_heavy)：delta=-14.402，方向=idle，charge=无，discharge=无，daily gross=0，daily degradation=0，fallback=是。未能在后续交易日中识别到清晰的平仓腿。
- 2020-01-06 (negative_price_heavy)：delta=-11.664，方向=charge_only，charge=00@29.16，discharge=无，daily gross=-13.122，daily degradation=0，fallback=是。后续在 2020-01-07 平仓，episode net=15.696，gross=29.196，degradation=13.5，持有 1 天。
- 2020-01-28 (negative_price_heavy)：delta=-10.809，方向=idle，charge=无，discharge=无，daily gross=0，daily degradation=0，fallback=是。未能在后续交易日中识别到清晰的平仓腿。
- 2020-01-24 (negative_price_heavy)：delta=-7.6275，方向=charge_only，charge=00@16.71, 01@16.95，discharge=无，daily gross=-15.147，daily degradation=0，fallback=是。后续在 2020-02-04 平仓，episode net=1.665，gross=15.165，degradation=13.5，持有 11 天。
- 2020-05-09 (negative_price_heavy)：delta=-6.107，方向=discharge_only，charge=无，discharge=20@33.99，daily gross=16.995，daily degradation=7.5，fallback=是。未能在后续交易日中识别到清晰的平仓腿。
- 2020-03-27 (uncertain_stress)：delta=-5.6595，方向=discharge_only，charge=无，discharge=07@26.95，daily gross=12.1275，daily degradation=6.75，fallback=是。未能在后续交易日中识别到清晰的平仓腿。
- 2020-02-18 (negative_price_heavy)：delta=-3.861，方向=mixed，charge=03@8.58, 23@10.94，discharge=19@24.59，daily gross=2.2815，daily degradation=6.75，fallback=是。后续在 2020-02-27 平仓，episode net=32.4755，gross=53.4755，degradation=21，持有 9 天。
- 2020-01-31 (negative_price_heavy)：delta=-1.9915，方向=mixed，charge=02@-0.02, 04@0.01，discharge=07@19.74，daily gross=9.878，daily degradation=7.5，fallback=是。未能在后续交易日中识别到清晰的平仓腿。
- 2020-02-17 (negative_price_heavy)：delta=-1.5125，方向=mixed，charge=04@-0.35，discharge=07@11.6，daily gross=5.3775，daily degradation=6.75，fallback=是。未能在后续交易日中识别到清晰的平仓腿。
- 2020-04-16 (uncertain_stress)：delta=-1.415，方向=mixed，charge=02@3.14, 03@3.16, 04@3.33, 13@4.89，discharge=09@22.15，daily gross=4.5395，daily degradation=6.75，fallback=是。后续在 2020-04-23 平仓，episode net=29.269，gross=63.769，degradation=34.5，持有 7 天。
- 2020-06-30 (negative_price_heavy)：delta=-1.3725，方向=mixed，charge=03@3.34, 04@4.47, 11@0.39, 14@0.06，discharge=07@30.33, 08@26.14, 18@18.3，daily gross=29.946，daily degradation=20.25，fallback=是。未能在后续交易日中识别到清晰的平仓腿。
- 2020-01-07 (negative_price_heavy)：delta=-1.3515，方向=discharge_only，charge=无，discharge=10@47.06, 11@46.98，daily gross=42.318，daily degradation=13.5，fallback=是。未能在后续交易日中识别到清晰的平仓腿。
- 2020-01-10 (negative_price_heavy)：delta=-1.2815，方向=discharge_only，charge=无，discharge=08@47.4，daily gross=21.33，daily degradation=6.75，fallback=是。未能在后续交易日中识别到清晰的平仓腿。
- 2020-06-16 (negative_price_heavy)：delta=-1.2395，方向=charge_only，charge=03@24.79，discharge=无，daily gross=-1.2395，daily degradation=0，fallback=是。后续在 2020-06-23 平仓，episode net=10.591，gross=17.341，degradation=6.75，持有 7 天。
- 2020-05-19 (negative_price_heavy)：delta=-0.808，方向=charge_only，charge=02@16.16，discharge=无，daily gross=-0.808，daily degradation=0，fallback=是。后续在 2020-05-29 平仓，episode net=16.032，gross=29.532，degradation=13.5，持有 10 天。
- 2020-01-25 (negative_price_heavy)：delta=-0.5715，方向=mixed，charge=00@19.31，discharge=10@44.93, 11@22.88，daily gross=30.693，daily degradation=14.25，fallback=是。未能在后续交易日中识别到清晰的平仓腿。
- 2020-02-14 (negative_price_heavy)：delta=-0.3675，方向=mixed，charge=01@26.44, 03@24.43, 04@25.58，discharge=07@44.86, 09@49.39，daily gross=20.812，daily degradation=14.25，fallback=是。未能在后续交易日中识别到清晰的平仓腿。
- 2020-05-29 (uncertain_stress)：delta=-0.314，方向=discharge_only，charge=无，discharge=07@37.2, 08@30.92，daily gross=30.34，daily degradation=13.5，fallback=是。未能在后续交易日中识别到清晰的平仓腿。
- 2020-02-08 (uncertain_stress)：delta=-0.207，方向=idle，charge=无，discharge=无，daily gross=0，daily degradation=0，fallback=是。未能在后续交易日中识别到清晰的平仓腿。
- 2020-04-03 (negative_price_heavy)：delta=-0.166，方向=charge_only，charge=00@3.41, 02@3.32, 03@3.36，discharge=无，daily gross=-3.3785，daily degradation=0，fallback=是。后续在 2020-04-08 平仓，episode net=15.257，gross=28.757，degradation=13.5，持有 5 天。
- 2020-06-01 (negative_price_heavy)：delta=-0.152，方向=charge_only，charge=12@3.04，discharge=无，daily gross=-0.152，daily degradation=0，fallback=是。后续在 2020-06-09 平仓，episode net=16.0595，gross=30.3095，degradation=14.25，持有 8 天。
- 2020-05-11 (negative_price_heavy)：delta=-0.0065，方向=mixed，charge=02@0.13, 04@0.02，discharge=09@22.5，daily gross=8.9315，daily degradation=6，fallback=是。后续在 2020-05-21 平仓，episode net=3.3295，gross=16.8295，degradation=13.5，持有 10 天。
- 2020-02-12 (negative_price_heavy)：delta=-0.0035，方向=charge_only，charge=00@3.12, 02@0.07, 03@0.08，discharge=无，daily gross=-1.443，daily degradation=0，fallback=是。后续在 2020-02-20 平仓，episode net=9.1635，gross=23.4135，degradation=14.25，持有 8 天。

## 下一轮可执行方向
- 若继续保留 regime switching，下一轮应提高 uncertain_stress 的 override 幅度，而不是只改一个 charge gate。
- 若继续开发，可提高进入门槛或压缩 throughput，让 gross spread 明显高于 degradation 再允许出手。
