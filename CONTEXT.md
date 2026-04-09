# 当前上下文

## 当前在做什么
围绕毕业论文题目 `Day-Ahead Electricity Price Forecasting and Risk-Constrained Battery Arbitrage`，将项目推进到论文终稿和答辩可用版本。
当前代码已切到实验分支 `codex/entsoe-2016-2024`，但最近一次汇报和当前写作重点仍然是现有 baseline 数据集与结果。

## 上次停在哪
已经完成双源数据接入、双轨评估切分、回测衰减成本、真实 LightGBM 接入、ENTSO-E 2015-2025 覆盖审计与文档收口。

## 近期关键决定
1. 最终主数据集采用 `OPSD 基线 + ENTSO-E 增强` 的字段级合并方案。
2. 正式 forecast-safe 外生特征收敛为：
   - `DK_1_load_forecast_entsoe_transparency`
   - `DK_1_solar_generation_forecast_entsoe`
   - `DK_1_wind_generation_forecast_entsoe`
3. 正式评估切分改为：
   - 训练集：2015-01-01 至 2018-12-31
   - 验证集：2019-01-01 至 2019-06-30
   - 常态测试集：2019-07-01 至 2019-12-31
   - 压力测试集：2020-01-01 至 2020-06-30
4. 回测目标函数已加入电池衰减成本：`25 EUR/MWh`。
5. `lightgbm_point` 与 `lightgbm_quantile` 已接入真实 LightGBM，并在本地 `.venv` 中安装完成。
6. `DK_1` 的市场表述统一为丹麦西部。
7. 已建立 Git 实验分支 `codex/entsoe-2016-2024`，用于后续扩展窗口实验，不影响当前 baseline 主线。
8. ENTSO-E 2015-2025 覆盖审计结论是：不建议直接替换当前主线，但可将 `2016-2024` 作为后续扩展实验候选窗口。

## 当前确认的状态
- `build-master-data` 已能用真实 ENTSO-E token 成功拉取 `DK1` 数据并生成：
  - `opsd_dk1_baseline.csv`
  - `entsoe_dk1_standardized.csv`
  - `dk1_master_dataset.csv`
  - `source_comparison.json`
- 新主数据集已能直接进入：
  - `prepare-data`
  - `build-features`
  - `train-forecast`
  - `run-backtest`
  - `make-report-assets`
- `audit-entsoe-coverage` 已能独立生成：
  - `data/processed/audit/entsoe_coverage_audit_2015_2025.csv`
  - `data/processed/audit/entsoe_coverage_report.json`
  - `data/processed/audit/entsoe_coverage_summary.md`
- 当前测试状态：`16` 个单元测试全部通过。

## 当前优先级
1. 明天要交第一版 report，当前写作与汇报口径仍以现有 baseline 数据集和已有结果为主。
2. `codex/entsoe-2016-2024` 分支先作为后续实验准备，不在本轮 report 中抢主线。
3. 如果后面继续扩展实验，优先从 ENTSO-E 审计结论支持的 `2016-2024` 窗口开始。

## 当前仍需继续推进的点
1. 进一步收口报告资产生成文案，使自动生成笔记完全对齐“丹麦西部 + 双轨评估”口径。
2. 在论文正文中系统解释 ENTSO-E 增强数据、常态/压力双轨评估和衰减成本设计。
3. 继续补正式图表而不是只保留占位文件名。
