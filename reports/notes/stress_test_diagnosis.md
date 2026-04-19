# Stress Test 脆弱性诊断

## 核心结论
- 当前 validation-selected deployable 仍是 `spread_threshold`，正式参数为 `spread_threshold=5, charge_gate=0, sell_gate=0, price_band_margin=0, dispatch_power_scale=1`。
- 当前 edge 判断：当前 selected deployable 与 spread_threshold 在 stress_test 上没有增量 profit delta，因此不存在额外 edge 集中度可评估。
- stress_test 主要失效区间：当前 selected deployable 与 spread_threshold 一致，因此不存在额外的 stress_test regime 失效归因。
- regime-specific 参数判断：没有实际启用 regime-specific 参数。
- 主导原因判断：当前证据不足以把主因稳定归到单一方向。

## 一致性核对
- test: selected strategy=spread_threshold，profit / traded_days / fallback_days 一致。
- stress_test: selected strategy=spread_threshold，profit / traded_days / fallback_days 一致。
- profit_delta_by_regime.csv 与 stress_test 日级 delta 可回收一致。
- trade_concentration_summary.csv 的 top-k share 可由正向 delta 日复算。
- deployable_regime_parameter_summary.csv 与 selected 日级 active 参数 一致。

## 官方证据表摘要
### Profit Delta By Regime
| split | benchmark_strategy_id | regime_bucket | day_count | nonzero_day_count | total_profit_delta | positive_days | negative_days |
| --- | --- | --- | --- | --- | --- | --- | --- |
| stress_test | point_forecast | negative_price_heavy | 92 | 0 | 0 | 0 | 0 |
| stress_test | point_forecast | uncertain_stress | 85 | 2 | 15.8235 | 2 | 0 |
| stress_test | spread_threshold | negative_price_heavy | 92 | 0 | 0 | 0 | 0 |
| stress_test | spread_threshold | uncertain_stress | 85 | 0 | 0 | 0 | 0 |
| test | point_forecast | negative_price_heavy | 152 | 0 | 0 | 0 | 0 |
| test | point_forecast | uncertain_stress | 30 | 4 | -17.766 | 2 | 2 |
| test | spread_threshold | negative_price_heavy | 152 | 0 | 0 | 0 | 0 |
| test | spread_threshold | uncertain_stress | 30 | 0 | 0 | 0 | 0 |

### Trade Concentration
| split | benchmark_strategy_id | nonzero_day_count | top_1_day_profit_share | top_3_day_profit_share | top_5_day_profit_share | positive_profit_day_count | negative_profit_day_count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| stress_test | point_forecast | 2 | 0.9208455778 | 1 | 1 | 2 | 0 |
| stress_test | spread_threshold | 0 | 0 | 0 | 0 | 0 | 0 |
| test | point_forecast | 4 | 0.7694174757 | 1 | 1 | 2 | 2 |
| test | spread_threshold | 0 | 0 | 0 | 0 | 0 | 0 |

### Deployable Regime Parameters
| regime_bucket | regime_parameter_source | charge_opportunity_score_gate | sell_opportunity_score_gate | price_band_margin_eur_per_mwh | dispatch_power_scale | validation_day_count |
| --- | --- | --- | --- | --- | --- | --- |
| global | global | 0 | 0 | 0 | 1 |  |

## Selected Deployable 的 split / regime 行为
| split | regime_bucket | day_count | traded_day_count | positive_profit_day_count | negative_profit_day_count | fallback_day_count | regime_specific_day_count | total_profit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stress_test | negative_price_heavy | 92 | 1 | 1 | 0 | 0 | 0 | 9.5805 |
| stress_test | uncertain_stress | 85 | 0 | 0 | 0 | 0 | 0 | 0 |
| test | negative_price_heavy | 152 | 2 | 2 | 0 | 0 | 0 | 18.554 |
| test | uncertain_stress | 30 | 0 | 0 | 0 | 0 | 0 | 0 |

## Stress Test 非零 delta 日
### 相对 spread_threshold
_No rows_

### 相对 point_forecast
| date | regime_bucket | selected_profit | benchmark_profit | delta | selected_traded_hours | benchmark_traded_hours | selected_fallback_triggered |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2020-02-29 | uncertain_stress | 0 | -14.571 | 14.571 | 0 | 1 | 0 |
| 2020-03-15 | uncertain_stress | 0 | -1.2525 | 1.2525 | 0 | 1 | 0 |

## 跨日库存 Episode
_No rows_

## 关键亏损日复盘
- stress_test 相对 spread_threshold 没有负 delta 日。

## 下一轮可执行方向
- 下一轮先沿着最大负 delta regime 做定点规则调整，再看是否需要更深层的策略重构。
