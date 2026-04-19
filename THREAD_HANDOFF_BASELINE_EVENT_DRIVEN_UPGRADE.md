# Thread Handoff: Baseline Event-Driven Deployable Upgrade

更新日期: 2026-04-13
项目: `DK_1` baseline
主线约束: 不扩窗、不换市场、不引入外部数据、不上深度学习

## 1. 本轮已经完成什么

本轮已经完成一轮 `Baseline Event-Driven Deployable Upgrade` 的实现，并在正式 `DK_1` baseline 上重跑到：

- `build-features`
- `train-forecast`
- `run-backtest`
- `make-report-assets`

`run-robustness` 的代码和测试已经适配新逻辑，但正式窗口还没有重跑。原因不是代码坏掉，而是这台 CPU 机器下单次 `run-backtest` 已约 61 分钟，rolling robustness 会非常慢。

## 2. 本轮核心代码改动

### Forecast / side models

- 新增配置：
  - `profitable_label_horizon_hours = 48`
  - `profitable_label_margin_eur_per_mwh = 5.0`
  - `profitable_side_threshold_objective = "f0_5"`
- `side_profitable_cycle_score` 与 `side_profitable_sell_score` 现在正式用 `48h` horizon 打标签。
- profitable label 的 `effective_cycle_margin` 统一定义为：

```text
round_trip_efficiency * sell_price
- buy_price
- degradation_cost * (1 + round_trip_efficiency)
- profitable_label_margin_eur_per_mwh
```

- profitable side threshold 选择从偏召回改成偏精度：
  - objective = `F0.5`
  - tie-break = 更高 precision，再更低 threshold
- profitable side metrics 已补齐：
  - `precision`
  - `recall`
  - `f1`
  - `pr_auc`
  - `brier_score`

### Backtest / deployable strategy

- 升级了现有 `opportunity_gated_band_dispatch`，没有新增新的 deployable 策略族。
- 充电端信号固定为：

```text
max(
  norm(side_profitable_cycle_score),
  norm(side_low_price_score),
  side_bottom3_score,
  side_negative_spike_score
)
```

- 卖出端信号固定为：

```text
max(
  norm(side_profitable_sell_score),
  side_top3_score,
  side_positive_spike_score
)
```

- 不再用单一 gate 控买卖两端，而是拆成：
  - `charge_opportunity_score_gate`
  - `sell_opportunity_score_gate`
- 新增 `dispatch_power_scale`，只缩放有效 `power_capacity_mw`，不改 SOC 状态维度。
- 保留 `opportunity_score_gate` 一轮作为兼容字段，其值等于 charge gate。
- fallback 仍保留：
  - `opportunity_fallback_triggered = true` 时，直接回退到 `spread_threshold` 逻辑。

### Rule-based regime switching

- 新增 deterministic regime switching，不训练 regime classifier。
- regime features 使用 trailing 历史信息：
  - `7d realized volatility`
  - `30d realized volatility`
  - `7d negative-price share`
  - `7d average daily spread`
  - `7d spike-day share`
  - `7d average forecast interval width`
- regime priority 固定为：
  1. `uncertain_stress`
  2. `negative_price_heavy`
  3. `spread_rich`
  4. `normal`
- 阈值全部由 train 子样本分位数推导。
- validation 上先选全局参数，再对样本足够的 regime 单独重选：
  - `charge_gate`
  - `sell_gate`
  - `price_band_margin`
  - `dispatch_power_scale`

### Reporting / evidence

- 新增三张正式证据表：
  - `profit_delta_by_regime.csv`
  - `trade_concentration_summary.csv`
  - `deployable_regime_parameter_summary.csv`
- 输出字段已经贯通到 hourly / daily / summary：
  - `charge_opportunity_score_gate`
  - `sell_opportunity_score_gate`
  - `dispatch_power_scale`
  - `regime_parameter_source`

## 3. 测试状态

单测已通过：

- `tests.test_config`
- `tests.test_forecast_pipeline`
- `tests.test_backtest_pipeline`
- `tests.test_robustness_pipeline`
- `tests.test_report_assets`

结果: `11/11 OK`

## 4. 当前正式结果

### Forecast

当前正式 forecast 结果来自：

- `data/processed/forecast/train_forecast_summary.json`
- `data/processed/forecast/lightgbm_quantile/metrics.json`
- `data/processed/forecast/lightgbm_point/metrics.json`
- `data/processed/forecast/linear_baseline/metrics.json`

关键结果：

- `test` 最优模型仍是 `lightgbm_quantile`
  - `MAE = 2.041`
  - `RMSE = 3.329`
  - `sMAPE = 0.081`
  - `daily_rank_corr_mean = 0.910`
- `stress_test` 按误差最优是 `linear_baseline`
  - `MAE = 2.485`
  - `RMSE = 3.859`
  - `sMAPE = 0.239`

### Backtest

当前正式 backtest 结果来自：

- `data/processed/backtest/backtest_summary.json`
- `data/processed/backtest/strategy_summary.csv`
- `data/processed/backtest/daily_strategy_results.csv`

validation 选中的正式 deployable 现在是：

- `strategy_id = opportunity_gated_band_dispatch`
- `charge_gate = 0.6`
- `sell_gate = 0.4`
- `spread_threshold = 5`
- `price_band_margin = 0`
- `dispatch_power_scale = 1`

并且它学到了两个 regime-specific 参数块：

- `uncertain_stress`
- `negative_price_heavy`

正式表现：

- `test`
  - `oracle = 70.066`
  - `point_forecast = 36.320`
  - `spread_threshold = 18.554`
  - `selected deployable = opportunity_gated_band_dispatch = 37.039`
- `stress_test`
  - `oracle = 66.692`
  - `point_forecast = -6.243`
  - `spread_threshold = 9.5805`
  - `selected deployable = opportunity_gated_band_dispatch = 0.3195`

注意：

- `stress_test` 里 validation-selected deployable 只有 `0.3195`，接近 break-even。
- `stress_test` 里该 split 内真正最好的 deployable 仍然是 `spread_threshold = 9.5805`。
- 所以这轮优化对 `test` 有明显帮助，但对 `stress_test` 还不能说已经稳定。

## 5. 和上一版结果的可比对比

这里对比的是你上一版 rolling `48h/24h` 主线结果。

### Deployable comparison

- `test` best deployable:
  - 之前: `18.6145`
  - 现在: `37.0390`
  - 变化: `+18.4245`
- `stress_test` best/selected deployable:
  - 之前: `-1.9730`
  - 现在: `0.3195`
  - 变化: `+2.2925`

### Oracle gap comparison

- `test` oracle gap:
  - 之前: `70.066 - 18.6145 = 51.4515`
  - 现在: `70.066 - 37.039 = 33.027`
- gap 缩小约 `35.8%`

### Forecast comparison against older report baseline

你更早 report1 里的旧值：

- `test` 最优模型:
  - 之前: `MAE=4.453, RMSE=6.476, sMAPE=0.147`
  - 现在: `MAE=2.041, RMSE=3.329, sMAPE=0.081`
- `stress_test` 最优模型:
  - 之前: `MAE=5.525, RMSE=7.148`
  - 现在: `MAE=2.485, RMSE=3.859`

## 6. 当前最重要的判断

- 当前瓶颈已经不是纯 `MAE`。
- 这轮已经把 “event-driven side signals + dual-gated deployable + rule-based regime switching + evidence tables” 做完。
- `test` 上 deployable edge 明显增强。
- `stress_test` 上只是从失效推进到接近不亏，还没有形成稳定、跨 regime 都强的 deployable edge。
- 下一步最值得做的不是继续压 forecast 误差，而是用新增证据表判断：
  - edge 是否仍然集中在少数高价值日
  - stress 下失效到底来自 regime miss、sell gating 不足，还是 degradation 吞噬利润

## 7. 下一线程优先读取哪些文件

### 核心结果

- `data/processed/backtest/backtest_summary.json`
- `data/processed/backtest/strategy_summary.csv`
- `data/processed/backtest/daily_strategy_results.csv`
- `data/processed/forecast/train_forecast_summary.json`

### 新增证据表

- `reports/tables/profit_delta_by_regime.csv`
- `reports/tables/trade_concentration_summary.csv`
- `reports/tables/deployable_regime_parameter_summary.csv`
- `reports/report_assets_summary.json`

## 8. 下一线程建议的直接任务

不要先继续调新模型。先做结果分析：

1. 读取 `profit_delta_by_regime.csv`
   - 看当前 deployable 相对 `spread_threshold` / `point_forecast` 的增益主要来自哪个 regime
2. 读取 `trade_concentration_summary.csv`
   - 判断利润是否仍然集中在 top 1 / top 3 / top 5 的少数日
3. 读取 `deployable_regime_parameter_summary.csv`
   - 判断 regime-specific 参数到底有没有实质变化，还是形式上启用但行为接近全局参数
4. 如果要继续开发
   - 优先分析 stress regime 下为什么 `spread_threshold` 仍优于 selected deployable
   - 不要回到单纯压 `MAE`

## 9. 运行状态备注

- 本轮正式已跑完：
  - `build-features`
  - `train-forecast`
  - `run-backtest`
  - `make-report-assets`
- 本轮未正式跑完：
  - `run-robustness`
- 原因：
  - 本机 CPU 下耗时过长，不是实现失败
