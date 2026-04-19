# Thread Prompt

先读取以下文件后再继续：

1. `THREAD_HANDOFF_BASELINE_EVENT_DRIVEN_UPGRADE.md`
2. `data/processed/backtest/backtest_summary.json`
3. `reports/tables/profit_delta_by_regime.csv`
4. `reports/tables/trade_concentration_summary.csv`
5. `reports/tables/deployable_regime_parameter_summary.csv`

当前状态：

- 已完成正式链路：`build-features -> train-forecast -> run-backtest -> make-report-assets`
- `run-robustness` 代码已适配但正式窗口未重跑
- 当前 validation 选中的 deployable 是 `opportunity_gated_band_dispatch`
- 当前 `test` deployable profit = `37.039`
- 当前 `stress_test` selected deployable profit = `0.3195`
- 当前 `stress_test` 内最优 deployable 仍是 `spread_threshold = 9.5805`

你当前的首要任务不是继续压 `MAE`，而是回答：

1. 当前 edge 是否仍然集中在少数高价值日？
2. 当前 deployable 在 `stress_test` 下为什么仍然脆弱？
3. 问题更像是 regime miss、sell gating 不足，还是 degradation 吞噬利润？

如果继续开发，优先做结果诊断和下一轮可执行方案，不要先引入新模型族或扩数据窗。
