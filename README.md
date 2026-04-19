# 电力交易研究框架

本仓库围绕毕业论文主线组织：`日前电价预测 -> 风险约束储能套利 -> 常态/压力双轨回测 -> 论文/答辩素材`。
当前正式研究对象固定为丹麦西部价格区 `DK_1`，目标是验证日前电价预测改进能否在真实储能套利中转化为更高收益，并在极端市场环境下保持稳健。

## 当前研究定位
- 市场：`DK_1`（丹麦西部）
- 主数据源：`OPSD 基线 + ENTSO-E 增强主数据集`
- 目标列：`DK_1_price_day_ahead`
- 预测目标：输出下一交易日逐小时价格信号
- 交易目标：基于预测价格为电池储能制定逐小时充放电策略
- 风险控制：使用分位数预测与电池衰减成本约束策略激进度

## 目录结构
```text
configs/   项目配置
data/      原始数据、双源标准化结果与处理中间产物
reports/   表格、图表占位、论文笔记
src/       研究框架源码
tests/     基础测试
```

## 当前主数据链
1. `build-master-data`
   - 读取 OPSD 基线源文件
   - 调用 ENTSO-E API 拉取 `DK1` 的日前电价、日前负荷预测、日前风光预测、实际负荷与实际风光发电
   - 生成：
     - `data/processed/source_data/opsd_dk1_baseline.csv`
     - `data/processed/source_data/entsoe_dk1_standardized.csv`
     - `data/processed/source_data/dk1_master_dataset.csv`
     - `data/processed/source_data/source_comparison.json`

3. `prepare-data`
   - 校验最终主数据集字段契约
   - 生成建模表和时间切分文件

4. `build-features`
   - 构建泄漏安全特征
   - 当前正式 forecast-safe 外生特征：
     - `DK_1_load_forecast_entsoe_transparency`
     - `DK_1_solar_generation_forecast_entsoe`
     - `DK_1_wind_generation_forecast_entsoe`
   - 当前正式特征族还包括：
     - 多阶价格 lag
     - 多窗口 rolling mean/std/min/max
     - 价格与外生 forecast ramp
     - 前一日价格形状特征
     - 周期编码特征

5. `train-forecast`
   - 训练固定模型集合：
     - `naive_24h`
     - `naive_168h`
     - `linear_baseline`
     - `lightgbm_point`
     - `lightgbm_quantile`
   - 当前已接回真实 `LightGBM`
   - 当前会用 `validation` 做固定小网格选参与 early stopping
   - 若依赖不可用，代码仍保留 fallback 后端兜底
   - 当前额外输出交易相关预测指标：
     - `daily_top3_hit_rate`
     - `daily_bottom3_hit_rate`
     - `daily_spread_mae`
     - `daily_rank_corr_mean`

6. `run-backtest`
   - 基于预测结果生成电池充放电决策
   - 当前策略：
     - `oracle`
     - `point_forecast`
     - `quantile_conservative`
     - `spread_threshold`
   - 当前已加入可切换的电池衰减成本口径：
     - 主情景：`discharge_only + 15 EUR/MWh`
     - 保守情景：`both_side_throughput + 25 EUR/MWh`
   - 当前会先用 `validation` 选择 deployable 策略参数，再固定到 `test / stress_test`

7. `run-degradation-sensitivity`
   - 运行 degradation 口径敏感性比较
   - 固定输出：
     - `reports/tables/degradation_sensitivity_summary.csv`
     - `reports/notes/degradation_sensitivity_note.md`

8. `run-thesis-core-eval`
   - 运行 thesis 阶段轻量核心评估
   - 固定比较：
     - `discharge_only + 15 EUR/MWh`
     - `both_side_throughput + 25 EUR/MWh`
     - `discharge_only + 0 EUR/MWh`
   - 固定输出：
     - `reports/tables/thesis_core_eval_summary.csv`
     - `reports/notes/thesis_core_eval_note.md`

9. `run-thesis-gap-diagnosis`
   - 诊断 `base_case -> upper_bound` 的剩余差距
   - 固定输出：
     - `reports/tables/thesis_gap_scenario_summary.csv`
     - `reports/tables/thesis_gap_split_comparison.csv`
     - `reports/notes/thesis_gap_diagnosis.md`

10. `make-report-assets`
   - 生成预测汇总表、回测汇总表、deployable 策略表、敏感性分析表与论文笔记
   - 当前还会额外输出 `stress_test_diagnosis.md`，把 selected deployable 在压力测试下的脆弱性证据链单独收口

## 固定实验口径
- 训练集：`2015-01-01` 到 `2018-12-31`
- 验证集：`2019-01-01` 到 `2019-06-30`
- 常态测试集：`2019-07-01` 到 `2019-12-31`
- 压力测试集：`2020-01-01` 到 `2020-06-30`

这一口径用于将常态盈利能力与疫情期间的极端压力表现分开评估。

## 运行顺序
```powershell
$env:ENTSOE_API_TOKEN="你的 token"
.\.venv\Scripts\python.exe -m power_trading_research build-master-data --config configs/project.toml
.\.venv\Scripts\python.exe -m power_trading_research prepare-data --config configs/project.toml
.\.venv\Scripts\python.exe -m power_trading_research build-features --config configs/project.toml
.\.venv\Scripts\python.exe -m power_trading_research train-forecast --config configs/project.toml
.\.venv\Scripts\python.exe -m power_trading_research run-backtest --config configs/project.toml
.\\.venv\Scripts\python.exe -m power_trading_research run-degradation-sensitivity --config configs/project.toml
.\\.venv\Scripts\python.exe -m power_trading_research run-thesis-core-eval --config configs/project.toml
.\\.venv\Scripts\python.exe -m power_trading_research run-thesis-gap-diagnosis --config configs/project.toml
.\.venv\Scripts\python.exe -m power_trading_research make-report-assets --config configs/project.toml
```

也可以先执行：
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

## 当前已实现的关键改动
- 双源数据：同时保留 OPSD 基线版和 ENTSO-E 增强版，并按字段可用性合并为最终主数据集
- 特征升级：将日前风光 forecast 正式纳入预测输入，不再只依赖负荷预测和历史价格
- 特征升级 V2：加入多阶 lag、rolling min/max、ramp、前一日价格形状和周期编码
- 评估升级：切分为验证集、常态测试集、压力测试集
- 回测升级：加入电池衰减成本，避免虚高套利
- 回测升级：电池衰减成本已重构为可切换口径，默认主情景改为 `discharge_only + 15 EUR/MWh`
- 模型升级：`lightgbm_point` 与 `lightgbm_quantile` 已接入真实 LightGBM 后端，并改为 validation 驱动的小网格选参
- 策略升级：新增 `spread_threshold`，并将 deployable 策略选择固定为 validation 选参后再评估
- 报告升级：预测汇总表和策略汇总表已加入交易相关指标与 deployable 策略对比
- 报告升级：新增 `stress_test_diagnosis.md`，集中回答 edge 集中度、regime 失效位置、regime override 幅度和 degradation 作用
- 研究升级：新增 `run-degradation-sensitivity`，用于比较 thesis base case、conservative case 和无衰减上界
- 研究升级：新增 `run-thesis-core-eval`，用于在 full backtest 太慢时快速确认 thesis 主情景是否值得保留
- 研究升级：新增 `run-thesis-gap-diagnosis`，用于定位 `base_case -> upper_bound` 的主要机会损失来源
- 常识修正：统一使用 `DK_1 = 丹麦西部` 的市场表述

## 当前 thesis 结论
- 2026-04-15 已跑通轻量 `run-thesis-core-eval`
- 当前 thesis base case 为 `discharge_only + 15 EUR/MWh`
- 当前 conservative case 为 `both_side_throughput + 25 EUR/MWh`
- 轻量评估结果显示，base case 在 `validation / test / stress_test` 三段利润都显著高于 conservative case
- 在细化 `spread_threshold` 低档位网格后，最新轻量结果为：
  - validation `1403.8645`
  - test `1374.478`
  - stress_test `1153.872`
- 当前 thesis 主线可先按 `discharge_only + 15 EUR/MWh` 继续推进；full backtest 仍建议后续补跑正式资产

## 测试
当前基础测试覆盖：
- 配置加载
- 双源主数据构建
- 数据契约校验
- 数据准备
- 特征工程
- 预测流程
- 回测流程
- CLI 冒烟测试
- 报告资产生成

运行：
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 当前注意点
- ENTSO-E token 只通过环境变量读取，不写入仓库
- 当前报告资产生成已能跑通，但论文终稿口径仍应以 `THESIS_TASK_SUMMARY.md`、`THESIS_REPAIR_PLAN.md` 和 `CONTEXT.md` 为准
- 图表仍是预留文件名，正式绘图样式后续再补
