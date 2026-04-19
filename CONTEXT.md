# 当前上下文

## 当前在做什么
baseline 优化开发已完成第一轮代码实现，当前进入“验证结果、整理文献定位、服务第一版 report”的阶段，而不是立刻展开 `2016-2024` 扩展实验。

## 上次停在哪
已经完成 baseline 主链与第一轮 baseline 优化实现：

- `prepare-data`
- `build-features`
- `train-forecast`
- `run-backtest`
- `make-report-assets`

并已通过测试收口当前正式口径。

## 近期关键决定
1. 正式市场固定为 `DK_1`，表述统一为丹麦西部。
2. 当前正式主数据集固定为 `data/processed/source_data/dk1_master_dataset.csv`。
3. baseline 时间窗固定为 `2015-01-01` 到 `2020-06-30`。
4. 正式评估切分固定为：
   - 训练集：`2015-01-01` 至 `2018-12-31`
   - 验证集：`2019-01-01` 至 `2019-06-30`
   - 常态测试集：`2019-07-01` 至 `2019-12-31`
   - 压力测试集：`2020-01-01` 至 `2020-06-30`
5. 正式 forecast-safe 外生特征固定为：
   - `DK_1_load_forecast_entsoe_transparency`
   - `DK_1_solar_generation_forecast_entsoe`
   - `DK_1_wind_generation_forecast_entsoe`
6. 回测目标函数已加入电池衰减成本：`25 EUR/MWh`。
7. 当前主结论是：预测层已明显优于 naive baseline，但套利层尚未稳定转化为可部署利润。
8. baseline 优化开发第一轮已实现：
   - 特征工程 V2
   - validation 驱动的 LightGBM 小网格选参与 early stopping
   - 交易相关预测指标
   - `spread_threshold` 策略
   - validation 驱动的 deployable 策略选参
   - deployable 策略汇总表与更新后的 notes

## 当前确认的状态
- 常态测试最优预测模型：`lightgbm_quantile`
  - `MAE=4.453`
  - `RMSE=6.476`
  - `sMAPE=0.147`
- 压力测试最优预测模型：`linear_baseline`
  - `MAE=5.525`
  - `RMSE=7.148`
- 常态测试套利：
  - `oracle total_profit = 51.3315`
  - `point_forecast total_profit = -18.017`
  - `quantile_conservative total_profit = 0`
- 压力测试套利：
  - `oracle total_profit = 18.84`
  - `point_forecast total_profit = 0`
  - `quantile_conservative total_profit = 0`

## 当前仍需继续推进的点
1. 基于新代码结果重跑 baseline 全链并更新正式表格。
2. 对当前预测结果做文献和竞赛基准定位。
3. 明确写法：如何表述“预测提升未自动转化为套利收益”。
4. 继续服务第一版 report / progress report。
5. 之后再考虑 `2016-2024` 扩展实验。

## 本轮新增状态
- 已把 `stress_test` 脆弱性诊断正式接入 `make-report-assets`，新增 note：`reports/notes/stress_test_diagnosis.md`。
- 当前正式诊断结论是：
  - edge 仍明显集中在极少数高价值日；
  - `stress_test` 的主要失效区间落在 `uncertain_stress`；
  - regime-specific 参数虽已启用，但 override 幅度偏小；
  - 主导问题更像 `sell gating` / exit 不足，`regime miss` 次之，`degradation` 更像放大器而不是唯一根因。
- 当前该诊断 note 已覆盖：
  - split / regime 级归因；
  - selected deployable 相对 `spread_threshold` 与 `point_forecast` 的非零 delta 日；
  - 关键亏损日的小时级复盘；
  - 跨日库存 episode 的 gross / degradation / net 拆解；
  - 面向下一轮开发的可执行方向。
- 已修正 deployable 选择的一处关键口径错误：
  - `opportunity_gated_band_dispatch` 在挂上 regime-specific 参数后，过去没有重新计算整体验证期 profit；
  - 这会让 validation 选择错误地沿用过时、偏乐观的分数；
  - 当前已改为在 attach regime-specific 参数后重算验证期 summary，再参与 deployable selection。
- 基于修正后的正式回测，当前 validation-selected deployable 已切换为 `spread_threshold=5`，而不是 `opportunity_gated_band_dispatch`。
- 当前正式 deployable 口径下：
  - `test` deployable profit = `18.554`
  - `stress_test` deployable profit = `9.5805`
  - 当前 deployable 已不再表现出原先那种 validation 选中后在 `stress_test` 接近失效的脆弱性。
- 当前仍保留两项策略层保护，用于继续限制 `opportunity_gated_band_dispatch` 的脆弱行为：
  - `uncertain_stress` 下的 regime override 不允许比全局参数更松；
  - `uncertain_stress` 下新增“未来可退出性”过滤，避免看不到足够卖出空间时仍去 charge。
- 又尝试了一轮更细的开仓信号优化：
  - 收紧了 `bottom3` 对 `charge_opportunity_scores` 的单独放行作用，避免“只是日内相对低位、但绝对价格并不便宜”的时点被当成 charge 机会；
  - 单测通过，但正式回测没有把 `opportunity_gated_band_dispatch` 拉回 deployable 区间。
- 当前最新正式状态仍是：
  - validation-selected deployable = `spread_threshold=5`
  - `test` deployable profit = `18.554`
  - `stress_test` deployable profit = `9.5805`
- 当前判断是：局部门槛和 score 细调已经触到边际收益递减，若要继续优化 deployable，上一个量级更可能来自结构性交易逻辑修改，而不是继续叠加轻量 gate 规则。

## 已记录的后续改进计划
- 当前回测仍是“单日 24 小时优化 + 终端 SOC 回到初始值”，不能跨天持仓。
- 这会压缩可利用的套利窗口，尤其不利于压力测试阶段那些跨午夜出现的低买高卖机会。
- 后续最优先的交易层改进方向是：
  - 先做 `48h/72h rolling horizon` 或 `MPC` 式调度：优化看未来两三天，但只执行前 24 小时，并把日末 `SOC` 传给下一天。
  - 如果不先改成 rolling horizon，也可以先做“终端 SOC 价值”版本，不再强制每日回到初始 `SOC`，而是给剩余电量一个次日价值估计。
  - 更完整但更复杂的版本是连续多日 `SOC` 回测，把整个 split 串成一个连续状态过程。
- 这一组改进当前只记录为后续方向，不纳入本轮 baseline report 口径。

## 扩展实验状态
- 已完成 ENTSO-E `2015-2025` coverage audit。
- 审计结果在 `data/processed/audit/`。
- 结论是 ENTSO-E 不足以单独支撑完整 `2015-2025` 主窗口，但存在 `2016-2024` 的长可用子窗口。
- 当前不优先启动该扩展。

## 2026-04-15 Degradation Refactor
- 新增统一 degradation helper：`src/power_trading_research/degradation.py`
- 回测与 forecast proxy 已统一使用同一 degradation accounting 逻辑，支持：
  - `discharge_only`
  - `both_side_throughput`
- 配置新增：
  - `degradation_accounting_mode`
  - `degradation_cost_source`
  - `degradation_capex_eur_per_kwh`
  - `degradation_cycle_life_efc`
  - `degradation_eol_soh`
  - `degradation_replacement_fraction`
- 默认主情景已改为：
  - `degradation_accounting_mode = discharge_only`
  - `degradation_cost_source = manual`
  - `degradation_cost_eur_per_mwh = 15`
- 保守情景保留：
  - `both_side_throughput + 25 EUR/MWh`
- 新增 CLI：
  - `run-degradation-sensitivity`
- 当前实现状态：
  - 相关单测 `19/19` 已通过
  - 正式全量 `run-backtest` / `run-degradation-sensitivity` 在当前桌面环境下长时间超时，尚未拿到新的正式全量结果
## 2026-04-15 Thesis Core Eval
- 已新增轻量 thesis 评估命令：`run-thesis-core-eval`
- 该 harness 固定比较三种情景：
  - `discharge_only + 15 EUR/MWh`
  - `both_side_throughput + 25 EUR/MWh`
  - `discharge_only + 0 EUR/MWh`
- 当前轻量评估已正式跑通，输出：
  - `reports/tables/thesis_core_eval_summary.csv`
  - `reports/thesis_core_eval_summary.json`
  - `reports/notes/thesis_core_eval_note.md`
- 当前核心结果：
  - base case: `discharge_only + 15 EUR/MWh`
    - selected deployable = `spread_threshold=5`
    - validation profit = `1387.0555`
    - test profit = `1323.844`
    - stress_test profit = `1098.7125`
  - conservative case: `both_side_throughput + 25 EUR/MWh`
    - selected deployable = `opportunity_gated_band_dispatch`
    - validation profit = `94.0395`
    - test profit = `40.9915`
    - stress_test profit = `7.8075`
  - upper bound: `discharge_only + 0 EUR/MWh`
    - selected deployable = `spread_threshold=5`
    - validation profit = `4275.449`
    - test profit = `4476.7925`
    - stress_test profit = `3928.2015`
- 当前 thesis 结论：
  - `discharge_only + 15 EUR/MWh` 已在轻量评估中明显优于 `both_side_throughput + 25 EUR/MWh`
  - 后续论文主情景可先沿用 `discharge_only + 15 EUR/MWh`
  - 全量正式 backtest 结果仍建议后续补跑，但当前不应再把 `25 both-side` 作为唯一主口径
## 2026-04-16 Thesis Profit Positioning
- 已新增 thesis-ready 对比表：
  - `reports/tables/thesis_profit_positioning_table.csv`
  - `reports/notes/thesis_profit_positioning.md`
- 当前更论文化的定位是：
  - `base_case = discharge_only + 15 EUR/MWh` 属于 “literature-aligned and defensible”
  - `conservative_case = both_side_throughput + 25 EUR/MWh` 属于 “moderately to strongly conservative”
  - `upper_bound = discharge_only + 0 EUR/MWh` 仅作为技术上界，不作为可部署主结论
- 当前 thesis 叙事建议：
  - 主结果用 `base_case`
  - `conservative_case` 作为稳健性/保守情景
  - 下一步优先优化 `base_case -> upper_bound` 的机会捕获差距，而不是继续争论 degradation 口径
## 2026-04-16 Upper-Bound Gap Work
- 已新增轻量 gap harness：
  - `run-thesis-gap-diagnosis`
  - `reports/tables/thesis_gap_scenario_summary.csv`
  - `reports/tables/thesis_gap_split_comparison.csv`
  - `reports/notes/thesis_gap_diagnosis.md`
- 当前 gap 诊断结论：
  - `base_case -> upper_bound` 的主导短板更像 `insufficient_trading_frequency`
  - `test` 下 base capture 约 `0.3024`
  - `stress_test` 下 base capture 约 `0.2915`
  - 两个 out-of-sample split 都存在明显 throughput gap 和 traded-day gap
- 已把 `spread_threshold_grid_eur_per_mwh` 向低值扩开为：
  - `[0.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0]`
- 最新轻量 thesis core eval 结果：
  - base_case:
    - validation `1403.8645`
    - test `1374.478`
    - stress_test `1153.872`
  - upper_bound:
    - validation `4356.306`
    - test `4545.4215`
    - stress_test `3957.7935`
- 当前判断：
  - 细化低阈值网格带来了利润改善，但 validation-selected deployable 仍是 `spread_threshold=5`
  - 仅靠更细阈值网格还不足以显著追平 upper bound
  - 下一轮更可能需要结构性提高 qualified trading frequency，而不是继续只调单一阈值
